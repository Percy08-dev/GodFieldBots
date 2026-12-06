"""Native HPO storage observations over real directories and faulted system calls."""
from __future__ import annotations

import asyncio
import errno
import os
import stat
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from gf_common.domain import ContractError
from gf_training import ppo_run

pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='Linux directory descriptor probe')


def _measure(root, deadline=float('inf'), *, external_roots=(), reference=ppo_run.owned_bytes):
    from gf_training.hpo_storage_usage import native_hpo_owned_bytes

    return native_hpo_owned_bytes(root, deadline, external_roots=external_roots, reference=reference)


def test_fresh_regular_files_are_counted_once_across_roots_and_sidecars(tmp_path, monkeypatch):
    parent = tmp_path / 'parent'
    nested = parent / 'nested'
    nested.mkdir(parents=True)
    (nested / 'weights').write_bytes(b'12345')
    (parent / 'control').write_bytes(b'123')
    catalog = tmp_path / 'catalog.sqlite3'
    os.link(nested / 'weights', catalog)
    wal = catalog.with_name('catalog.sqlite3-wal')
    wal.write_bytes(b'12')
    roots = (nested, catalog, wal, catalog.with_name('catalog.sqlite3-shm'),
             tmp_path / 'missing' / 'catalog.sqlite3', nested)
    monkeypatch.chdir(tmp_path)
    assert _measure(Path('parent'), external_roots=roots) == 10
    wal.write_bytes(b'123456')
    (parent / 'control').unlink()
    assert _measure(Path('parent'), external_roots=roots) == 11


def test_each_regular_entry_uses_one_nofollow_stat(tmp_path, monkeypatch):
    root = tmp_path / 'root'
    root.mkdir()
    (root / 'member').write_bytes(b'123')
    wal = tmp_path / 'catalog.sqlite3-wal'
    wal.write_bytes(b'1234')
    actual_stat = os.stat
    observations = []

    def observe(path, *, dir_fd=None, follow_symlinks=True):
        if os.fspath(path) in ('member', wal.name, str(root / 'member'), str(wal)):
            observations.append((path, dir_fd, follow_symlinks))
        return actual_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(os, 'stat', observe)
    assert _measure(root, external_roots=(wal,)) == 7
    assert [name for name, _, _ in observations] == [wal.name, 'member']
    assert all(type(fd) is int and not follow for _, fd, follow in observations)


def test_missing_unadmitted_child_is_skipped(tmp_path, monkeypatch):
    disappearing = tmp_path / 'disappearing'
    disappearing.write_bytes(b'123')
    (tmp_path / 'stable').write_bytes(b'12345')
    actual_scan = os.scandir

    @contextmanager
    def scan(fd):
        with actual_scan(fd) as entries:
            listed = list(entries)
        disappearing.unlink()
        yield listed

    monkeypatch.setattr(os, 'scandir', scan)
    assert _measure(tmp_path) == 5


@pytest.mark.parametrize('location', ['ancestor', 'root', 'child'])
def test_symlink_is_rejected_without_fallback(tmp_path, location):
    directory = tmp_path / 'owned'
    directory.mkdir()
    file = directory / 'actual'
    file.write_bytes(b'123')
    symlink = tmp_path / 'link' if location != 'child' else directory / 'link'
    symlink.symlink_to(directory if location == 'ancestor' else file)
    root = {'ancestor': symlink / 'missing', 'root': symlink, 'child': directory}[location]

    def forbidden(*args, **kwargs):
        pytest.fail('symlink failure fell back to the path walk')

    with pytest.raises(ContractError, match='symlink'):
        _measure(root, reference=forbidden)


def test_lexical_parent_uses_the_unchanged_reference(tmp_path, monkeypatch):
    (tmp_path / 'nested').mkdir()
    (tmp_path / 'leaf').write_bytes(b'12345')
    deadline = time.monotonic() + 30
    root = tmp_path / 'nested' / '..' / 'leaf'
    actual_calls = []

    def record(path, used_deadline, *, external_roots):
        actual_calls.append((path, used_deadline, external_roots))
        return ppo_run.owned_bytes(path, used_deadline, external_roots=external_roots)

    def forbidden(*args, **kwargs):
        pytest.fail('lexical parent was normalized into the descriptor walk')

    monkeypatch.setattr(os, 'open', forbidden)
    assert _measure(root, deadline, reference=record) == 5
    assert actual_calls == [(root, deadline, ())]


def test_search_only_root_ancestor_can_be_used(tmp_path):
    if os.geteuid() == 0:
        pytest.skip('root can read a search-only directory')
    ancestor = tmp_path / 'search'
    root = ancestor / 'root'
    root.mkdir(parents=True)
    (root / 'member').write_bytes(b'123')
    ancestor.chmod(stat.S_IXUSR)
    try:
        with pytest.raises(PermissionError):
            next(ancestor.iterdir())
        assert _measure(root) == 3
    finally:
        ancestor.chmod(stat.S_IRWXU)


def test_nonregular_entry_is_rejected(tmp_path):
    os.mkfifo(tmp_path / 'fifo')
    with pytest.raises(ContractError, match='nonregular'):
        _measure(tmp_path)


@pytest.fixture
def directory_fds(monkeypatch):
    opened = set()
    actual_open = os.open
    actual_close = os.close

    def track_open(*args, **kwargs):
        fd = actual_open(*args, **kwargs)
        opened.add(fd)
        return fd

    def track_close(fd):
        actual_close(fd)
        opened.discard(fd)

    monkeypatch.setattr(os, 'open', track_open)
    monkeypatch.setattr(os, 'close', track_close)
    return opened


@pytest.mark.parametrize('replaced', ['root', 'ancestor', 'child'])
def test_directory_replacement_after_scandir_fails_closed(tmp_path, monkeypatch, directory_fds, replaced):
    ancestor = tmp_path / 'ancestor'
    root = ancestor / 'root'
    child = root / 'child'
    child.mkdir(parents=True)
    (child / 'file').write_bytes(b'123')
    changed = {'ancestor': ancestor, 'root': root, 'child': child}[replaced]
    actual_scan = os.scandir

    @contextmanager
    def scan(fd):
        with actual_scan(fd) as entries:
            yield entries
        if os.readlink(f'/proc/self/fd/{fd}') == str(child):
            changed.rename(changed.with_name('old'))
            changed.mkdir()

    monkeypatch.setattr(os, 'scandir', scan)

    def forbidden(*args, **kwargs):
        pytest.fail('directory identity failure fell back to the path walk')

    with pytest.raises(ContractError, match='directory.*changed'):
        _measure(root, reference=forbidden)
    assert directory_fds == set()


def test_deadline_after_enumeration_releases_descriptors(tmp_path, monkeypatch, directory_fds):
    from gf_training import hpo_storage_usage as usage

    actual_scan = os.scandir
    observed = 0.0

    @contextmanager
    def scan(fd):
        nonlocal observed
        with actual_scan(fd) as entries:
            yield entries
        observed = 1.0

    monkeypatch.setattr(os, 'scandir', scan)
    monkeypatch.setattr(usage, 'monotonic', lambda: observed)
    with pytest.raises(TimeoutError, match='owned storage measurement deadline'):
        _measure(tmp_path, 1.0)
    assert directory_fds == set()


@pytest.mark.parametrize('number', [errno.EMFILE, errno.ENFILE])
def test_fd_exhaustion_restarts_reference_with_same_deadline_and_released_fds(
        tmp_path, monkeypatch, directory_fds, number):
    parent = tmp_path / 'parent'
    parent.mkdir()
    nested = parent / 'nested'
    nested.mkdir()
    (nested / 'member').write_bytes(b'123')
    external = tmp_path / 'external'
    external.write_bytes(b'12345')
    actual_scan = os.scandir
    exhausted = False

    def scan(path):
        nonlocal exhausted
        if isinstance(path, int) and os.readlink(f'/proc/self/fd/{path}') == str(nested):
            exhausted = True
            raise OSError(number, os.strerror(number))
        return actual_scan(path)

    def reference(path, deadline, *, external_roots):
        assert exhausted and directory_fds == set()
        assert deadline == original_deadline and external_roots == (external,)
        external.write_bytes(b'1')
        return ppo_run.owned_bytes(path, deadline, external_roots=external_roots)

    monkeypatch.setattr(os, 'scandir', scan)
    original_deadline = time.monotonic() + 30
    assert _measure(parent, original_deadline, external_roots=(external,), reference=reference) == 4
    assert directory_fds == set()


@pytest.fixture
def native_coordinator(tmp_path, monkeypatch):
    from gf_training.rust_player_learning import RustHpoOperations

    @dataclass
    class Configured:
        pass

    parent = tmp_path / 'parent'
    original_root = tmp_path / 'originals'
    original_root.mkdir()
    wal = original_root / 'catalog.sqlite3-wal'
    wal.write_bytes(b'original')
    anchor = time.monotonic()
    training = SimpleNamespace(seeds=(1,), device='cpu', max_owned_bytes=15)
    config = SimpleNamespace(actions=Configured(), training=training,
        run=SimpleNamespace(wall_seconds=60, execution_seconds=50, admission_seconds=40),
        server=SimpleNamespace(external_url=None), storage=SimpleNamespace(db_root=original_root),
        hpo_spec={'schema_version': 6, 'operating': {}, 'decision_budget': 1})
    loaded = SimpleNamespace(config=config, inputs=(), sha256='fixture', effective={})

    @contextmanager
    def run_scope(directory, *, mode):
        assert mode == 'fresh'
        directory.mkdir()
        (directory / 'control').write_bytes(b'123')
        yield object()

    async def close_local(*args, **kwargs):
        pass

    def forbidden(*args, **kwargs):
        pytest.fail('normal Native HPO observation used the reference path walk')

    def noop(*args, **kwargs):
        pass

    # The concrete operation type and its root selector remain real. Isolate the
    # unrelated admitted learner, simulator, and persistence owners.
    ops = object.__new__(RustHpoOperations)
    vars(ops).update(config=config, host_health={}, live_checkpoint=None, stop_reason='decision_budget',
        control=SimpleNamespace(operation={'execution_request': {'mode': 'fresh', 'pause_after_update': None},
            'run_id': 'run'}),
        validate_config=lambda _: Configured(), deadlines=lambda: {
            'term_bits': anchor + 60, 'execution_bits': anchor + 50, 'admission_bits': anchor + 40},
        preprocessing_identity=lambda *args, **kwargs: {}, integration_identity=lambda *_: {},
        preflight=noop, run_scope=run_scope, decorate_identity=noop,
        initialize_state=lambda state, _: state.update(used_decisions=1, collected_decisions=1),
        initial_registry=lambda _: {}, persist_control=noop, enter_invocation=noop, bind_run=noop,
        make_child=lambda *args, **kwargs: (object(), None),
        initialize_local=lambda *args, **kwargs: {'hardware': {}}, commit=noop, controls=noop,
        phase=noop, close_local=close_local, close_batch=noop, finish_invocation=noop,
        freeze_state=noop)
    monkeypatch.setattr(ppo_run, 'source_identity', lambda _: {})
    monkeypatch.setattr(ppo_run, 'owned_bytes', forbidden)

    def run(collector=forbidden):
        return asyncio.run(ppo_run._run_ppo(loaded, collector, parent, _game_ops=ops))

    return run, ops, parent, wal


def test_common_native_hpo_loop_uses_fresh_descriptor_observations(native_coordinator):
    run, ops, _, wal = native_coordinator

    def persist(path, value, *args, **kwargs):
        if value.get('status') == 'complete':
            assert value['artifact_bytes'] == 12
            path.write_bytes(b'1234')

    def stop(state, _config, usage, *_):
        assert usage == 11
        wal.write_bytes(b'rewritten')
        return True

    ops.persist_control, ops.stop = persist, stop
    with pytest.raises(RuntimeError, match='PPO run failed original limits'):
        run()


@pytest.mark.parametrize('cap,reservation', [(10, 0), (15, 5)])
def test_native_hpo_admission_flushes_and_remeasures_actual_storage(native_coordinator, cap, reservation):
    run, ops, _, wal = native_coordinator
    ops.config.training.max_owned_bytes = cap
    ops.config.training.admission_reservation_bytes = reservation
    ops.config.hpo_spec['operating']['prejoin_retirement_workspace_bytes'] = 8

    def retire(generation, *, deadline):
        assert generation == 0 and deadline > time.monotonic()
        # Simulate the retirement receipt using real owned storage. The
        # result differs from subtracting the removed inode's size.
        wal.write_bytes(b'new')
        ops.registry.pending_artifact_retirement = None

    def stop(state, _config, usage, *_):
        assert usage == 6 and ops.registry.pending_artifact_retirement is None
        return True

    ops.registry = SimpleNamespace(pending_artifact_retirement=0, finish_artifact_retirement=retire)
    ops.stop = stop
    assert run()['status'] == 'complete'


@pytest.mark.parametrize('after_retirement', [b'new', b'durable receipts still exceed cap'])
def test_native_hpo_postcommit_hard_cutoff_uses_post_retirement_storage(native_coordinator, after_retirement):
    from gf_common.domain import EpisodeGroup, EpisodeSpec, RuntimePolicyBinding
    from gf_common.schedule import serialize_schedule

    run, ops, _, wal = native_coordinator
    config = ops.config
    config.hpo_spec['decision_budget'] = 2
    config.hpo_spec['operating'].update(prejoin_retirement_workspace_bytes=8, pool_every_decisions=10)
    config.training.admission_reservation_bytes = 0
    binding = RuntimePolicyBinding('mlp')
    groups = (EpisodeGroup('seed', (EpisodeSpec('game', ('policy', 'policy'), (1, 2), 'pair', 1),)),)
    stops = []

    async def collect(plan, _ledger):
        manifest = {'schedule': serialize_schedule(plan.groups, 4),
            'policy_bindings': {tag: asdict(value) for tag, value in plan.bindings.items()}}
        return SimpleNamespace(directory=plan.output, comparison_valid=True, schedule_and_bindings=lambda: manifest)

    @contextmanager
    def project(*args):
        yield 1, {'selection': {'collected_decisions': 1}, 'manifest_sha256': 'manifest', 'games': 1}, {
            'rollout.json': 'numeric'}, object()

    def commit(_directory, state, _config, *, generation, **kwargs):
        state['updates'] = generation
        if generation == 1:
            wal.write_bytes(b'commit exceeded the hard cap')

    def retain(_directory, generation, *_args, **_kwargs):
        ops.registry.pending_artifact_retirement = generation

    def retire(generation, *, deadline):
        assert generation == 1 and deadline > time.monotonic()
        wal.write_bytes(after_retirement)
        ops.registry.pending_artifact_retirement = None

    def stop(state, _config, usage, *_args):
        stops.append((state['updates'], usage))
        return state['updates'] == 1

    vars(ops).update(initialize_state=lambda state, _: state.update(used_decisions=0, collected_decisions=0),
        make_child=lambda *_args, **_kwargs: (object(), object()), binding=lambda *_: ('policy', binding),
        groups=lambda *_: groups, linkage=lambda *_: {'learner_seats': {'game': 1}},
        validate_owned_collection=lambda *_args, **_kwargs: None, accept_collection=lambda *_: None,
        project=project, update_local=lambda *_args, **_kwargs: {'metrics': {'optimizer_steps': 1}, 'timings': {}},
        update_record=lambda *_: None, commit=commit, retain=retain, stop=stop,
        registry=SimpleNamespace(pending_artifact_retirement=None, finish_artifact_retirement=retire))
    if len(after_retirement) + 3 <= config.training.max_owned_bytes:
        assert run(collect)['status'] == 'incomplete'
        assert stops == [(0, 11), (1, 6)]
    else:
        with pytest.raises(RuntimeError, match='PPO commit/retention execution/storage overrun'):
            run(collect)
        assert stops == [(0, 11)]
    assert wal.read_bytes() == after_retirement


@pytest.mark.parametrize('learning_failed', [False, True])
@pytest.mark.parametrize('after_persist', [False, True])
def test_final_storage_race_is_persisted_without_masking_learning_failure(
        native_coordinator, monkeypatch, learning_failed, after_persist):
    from gf_training.rust_player_learning import _clean_application_error

    run, ops, parent, _ = native_coordinator
    live = parent / 'collections'
    primary = RuntimeError('original learning error') if learning_failed else None
    records = []
    replace = False
    actual_scan = os.scandir

    def stop(*args):
        nonlocal replace
        replace = not after_persist
        if primary is not None:
            raise primary
        return True

    def persist(path, value, *args, **kwargs):
        nonlocal replace
        if path.name == 'run.json':
            if after_persist and value['status'] in ('complete', 'failed'):
                replace = True
            records.append(dict(value))

    @contextmanager
    def scan(fd):
        nonlocal replace
        with actual_scan(fd) as entries:
            yield entries
        if replace and os.readlink(f'/proc/self/fd/{fd}') == str(live):
            replace = False
            live.rename(live.with_name('former-collections'))
            live.mkdir()

    ops.stop, ops.persist_control = stop, persist
    monkeypatch.setattr(os, 'scandir', scan)
    error_type = type(primary) if primary is not None else ContractError
    with pytest.raises(error_type) as result:
        run()
    if primary is not None:
        assert result.value is primary
        assert any('final storage observation' in note and 'directory changed' in note
                   for note in primary.__notes__)
        health = dict.fromkeys(('actors_joined', 'service_joined', 'writers_joined', 'servers_joined',
            'buffers_released', 'gpu_fenced'), True)
        writer = SimpleNamespace(failed=False, _uncertain_closes=[])
        assert not _clean_application_error(primary, writer, health)
    final = records[-1]
    assert final['status'] == 'failed' and final['quarantine'] is True
    assert final['artifact_bytes'] == (11 if after_persist else None)
    assert final['failure'] == error_type.__name__
