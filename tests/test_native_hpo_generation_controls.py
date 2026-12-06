"""Native HPO generation durability under the same run and Source owner."""

import hashlib
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from gf_common.artifacts import json_bound
from gf_common.domain import ContractError, canonical
from gf_training.hpo_owned_lineage import OwnedControlWriter
from gf_training.lineage import run_lock
from tests.test_hpo_owned_numeric import budget

CONTROLS = ('artifact-registry.json', 'latest.json', 'run.json')


def test_mutable_controls_match_individual_writes_with_one_encoding_allowance(tmp_path):
    entries = list(zip(CONTROLS, ({'試合': '終了🌱' * 50}, {'generation': 2}, {'steps': 9}),
                       strict=True))
    limit = max(OwnedControlWriter.encoding_bytes(json_bound(value)) for _, value in entries)
    individual, grouped = tmp_path / 'individual', tmp_path / 'grouped'
    individual.mkdir()
    grouped.mkdir()
    account = budget()
    account.limit = limit
    deadline = time.monotonic() + 30
    with run_lock(tmp_path) as owner:
        individual_writer = OwnedControlWriter(owner, budget=budget(), limit=limit)
        baseline = [individual_writer.write(individual / name, value, deadline=deadline)
                    for name, value in entries]
        writer = OwnedControlWriter(owner, budget=account, limit=limit)
        assert writer.write_mutable_controls([(grouped / name, value) for name, value in entries],
                                             deadline=deadline) == baseline
        for (name, _), checksum in zip(entries, baseline, strict=True):
            path = grouped / name
            contents = path.read_bytes()
            assert contents == (individual / name).read_bytes()
            assert checksum == hashlib.sha256(contents).hexdigest()
            writer._completed[path].require(writer, path, checksum)
        assert writer.parent_budget.peak == account.peak == limit
        assert writer.parent_budget.used == account.used == 0


@pytest.mark.parametrize('denied_by', ['parent', 'source'])
def test_mutable_controls_preflight_each_encoding_before_replacing_files(tmp_path, denied_by):
    entries = [(tmp_path / CONTROLS[0], {'generation': 2}),
               (tmp_path / CONTROLS[1], {'buffer': 'x' * 100})]
    limit = OwnedControlWriter.encoding_bytes(json_bound(entries[1][1]))
    account = budget()
    account.limit = limit - int(denied_by == 'source')
    deadline = time.monotonic() + 30
    with run_lock(tmp_path) as owner:
        writer = OwnedControlWriter(owner, budget=account, limit=limit - int(denied_by == 'parent'))
        if denied_by == 'parent':
            expected_type, expected_message = ContractError, 'envelope exceeded'
        else:
            expected_type, expected_message = ValueError, 'reservation exceeds capacity'
        with pytest.raises(expected_type, match=expected_message):
            writer.write_mutable_controls(entries, deadline=deadline)
        assert all(not path.exists() for path, _ in entries)
        assert not writer.files and not writer._completed
        assert writer.parent_budget.used == account.used == 0


@pytest.mark.parametrize('write_kind', ['immutable', 'replaced-mutable'])
def test_generation_controls_refuse_existing_immutable_or_replaced_mutable_file(tmp_path, write_kind):
    path = tmp_path / CONTROLS[0]
    account = budget()
    deadline = time.monotonic() + 30
    with run_lock(tmp_path) as owner:
        writer = OwnedControlWriter(owner, budget=account, limit=1024**2)
        writer.write(path, {'first': True}, deadline=deadline, immutable=write_kind == 'immutable')
        receipt = writer._completed[path]
        if write_kind == 'replaced-mutable':
            replacement = tmp_path / 'replacement'
            replacement.write_bytes(b'foreign replacement')
            replacement.replace(path)
        before = path.read_bytes()
        with pytest.raises(ContractError, match='foreign or replaced'):
            if write_kind == 'immutable':
                writer.write(path, {}, deadline=deadline, immutable=True)
            else:
                writer.write_mutable_controls([(path, {}), (tmp_path / CONTROLS[1], {})], deadline=deadline)
        assert writer.failed and writer._completed[path] is receipt
        assert path.read_bytes() == before and not (tmp_path / CONTROLS[1]).exists()
        assert writer.parent_budget.used == account.used == 0


@pytest.mark.parametrize('native,failure', [
    (True, None), (True, 'latest.json'), (True, 'run.json'), (True, 'sync'), (True, 'close'),
    (False, None),
])
def test_hpo_commit_publishes_after_its_generation_controls(tmp_path, monkeypatch, native, failure):
    from gf_common.hpo_update_bytes import encode_update
    from gf_common.rust_ppo_source import PACK_AUDIT, TRAINING_DATA
    from gf_training.rust_player_learning import LocalHpoLearner, RustHpoOperations
    from gf_training.rust_player_lineage import record_fields
    from gf_training.rust_player_registry import RustRunRegistry
    from gf_training.rust_player_source import RustPlayerSource
    from tests.test_card_instance_learning import ACTIONS, RESUME, RULES
    from tests.test_hpo_numeric import learner_for

    model = learner_for()
    account = budget()
    local = LocalHpoLearner(model.model, model.training, 17, model.binding, RESUME,
                            actions=ACTIONS, rules=RULES, budget=account)
    config = SimpleNamespace(actions=ACTIONS, model=SimpleNamespace(inference=model.binding),
                             training=SimpleNamespace(device='cpu'))
    admission = SimpleNamespace(require=lambda: None,
        observation={'operation_id': 'test', 'budget': {'managed_cuda_bytes': 0}})
    run = {'ppo_source': {'training_data': TRAINING_DATA, 'audit': PACK_AUDIT}} if native else {}
    state = {'run_id': 'component', 'updates': 0, 'generation_sha256': None,
             'model_id': 'mlp', 'optimizer_steps': 0, 'accepted_decisions': 0,
             'used_decisions': 0, 'collected_decisions': 0, 'runtime_binding_sha256': 'a' * 64,
             'effective_config': {'run': run,
                 'hpo_spec': {'storage': {'hpo_diagnostics': {'http_log_ram_root': '/ram',
                     'http_log_archive_root': '/archive', 'http_log_retention': 'errors',
                     'http_log_compression': 'zstd', 'update_compression': 'zstd'}}}}}
    for name in ('generations', 'updates'):
        (tmp_path / name).mkdir()
    deadline = time.monotonic() + 30
    with run_lock(tmp_path) as owner:
        writer = OwnedControlWriter(owner, budget=account, limit=32 * 1024**2)
        # Component fixture at the numerical-save boundary. Lock, saved policies,
        # immutable and mutable writes, generation commit and Source settlement are real.
        registry = RustRunRegistry.__new__(RustRunRegistry)
        registry.ownership, registry.directory, registry.state = owner, tmp_path, state
        registry.config, registry.admission, registry.budget, registry.local = config, admission, account, local
        registry.writer, registry.hpo, registry.curriculum = writer, True, None
        registry.registry, registry.records, registry.policies = {'generations': {}}, {}, {}
        registry.pending_artifact_retirement = registry.current = registry.pending = None
        registry.failed = registry.closed = False
        try:
            pair = local.save(tmp_path / 'artifacts' / '000000')
            registry.commit(pair, controls={}, update=None, deadline=deadline)
            parent, initial_state = registry.current, state.copy()
            receipts = {name: writer._completed[tmp_path / name] for name in CONTROLS}
            local.learner._owned_generation, local.learner._owned_snapshot = 1, None
            pair = local.save(tmp_path / 'artifacts' / '000001')
            source = RustPlayerSource.__new__(RustPlayerSource)
            source.state, source.result_pair = 'SAVED', pair
            source.require_saved_result = lambda *_: None
            registry.pending = source
            update = dict.fromkeys(record_fields('update', hpo=True))
            update.update(schema_version=8, model_id='mlp', collection_manifest_sha256='b' * 64)

            operations = RustHpoOperations.__new__(RustHpoOperations)
            operations.registry, operations._progress = registry, None
            operations.sample_cuda = lambda _: None
            published = []

            def publish(generation, *, deadline):
                assert registry.state is state and state['updates'] == generation
                assert source.state == 'COMMITTED'
                registry.current.require()
                for name in CONTROLS:
                    path = tmp_path / name
                    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
                    writer._completed[path].require(writer, path, checksum)
                published.append(generation)

            monkeypatch.setattr(registry, 'publish', publish)
            replaced, syncs = [], []
            replace, fsync, close = os.replace, os.fsync, os.close
            info = tmp_path.stat()
            run_directory = info.st_dev, info.st_ino
            error = OSError('injected generation control fault')

            def is_run_directory(fd):
                info = os.fstat(fd)
                return (info.st_dev, info.st_ino) == run_directory

            def replace_control(old, new, **kwargs):
                name = Path(new).name
                if name == failure:
                    raise error
                replace(old, new, **kwargs)
                if name in CONTROLS:
                    replaced.append((name, kwargs.get('dst_dir_fd')))
                    if native:
                        assert registry.state is state and state == initial_state

            def sync_control(fd):
                if is_run_directory(fd):
                    syncs.append(len(replaced))
                    if failure == 'sync' and len(replaced) == 3:
                        raise error
                fsync(fd)

            def close_control(fd):
                fault = failure == 'close' and len(replaced) == 3 and is_run_directory(fd)
                close(fd)
                if fault:
                    raise error

            def commit():
                return operations.commit(tmp_path, state, config, generation=1, update=update,
                    controls={}, acknowledgement={'pair': pair}, deadline=deadline)

            with monkeypatch.context() as patch:
                patch.setattr(os, 'replace', replace_control)
                patch.setattr(os, 'fsync', sync_control)
                patch.setattr(os, 'close', close_control)
                if failure is None:
                    row = commit()
                else:
                    with pytest.raises(OSError) as raised:
                        commit()
                    assert raised.value is error

            immutable = tmp_path / 'generations' / '000001.json'
            update_path = tmp_path / 'updates' / '000001.json.zst'
            assert update_path.read_bytes() == encode_update(update, compressed=True)
            assert immutable.is_file() and immutable in writer._completed
            assert update_path in writer._completed
            if failure is None:
                assert published == [1] and registry.pending is None
                assert immutable.read_bytes() == (canonical(row) + '\n').encode()
                assert row['update_sha256'] == hashlib.sha256(update_path.read_bytes()).hexdigest()
                latest = {'generation': 1, 'sha256': hashlib.sha256(immutable.read_bytes()).hexdigest()}
                for name, value in zip(CONTROLS, (registry.registry, latest, state), strict=True):
                    assert (tmp_path / name).read_bytes() == (canonical(value) + '\n').encode()
                assert tuple(name for name, _ in replaced) == CONTROLS
                if native:
                    assert len({fd for _, fd in replaced}) == 1 and replaced[0][1] is not None
                    assert syncs == [0, 0, 0, 0, 0, 3]
                else:
                    assert all(fd is None for _, fd in replaced)
                    assert syncs == [0, 0, 0, 0, 0, 1, 1, 2, 2, 3]
            else:
                assert registry.failed and writer.failed and error._owned_storage_writer is writer
                assert Path(error._hpo_storage_uncertain).name == (failure if failure in CONTROLS else 'run.json')
                assert bool(writer._uncertain_closes) == (failure == 'close')
                assert registry.state is state and state == initial_state
                assert registry.current is parent and 1 not in registry.records
                assert registry.pending is source and source.state == 'SAVED'
                assert not published
                expected_replacements = CONTROLS.index(failure) if failure in CONTROLS else 3
                assert tuple(name for name, _ in replaced) == CONTROLS[:expected_replacements]
                with pytest.raises(ContractError, match='original committed inference policy'):
                    registry.policies[1].require()
                for name, receipt in receipts.items():
                    assert writer._completed[tmp_path / name] is receipt
        finally:
            for policy in registry.policies.values():
                policy.close()
        assert writer.parent_budget.used == account.used == 0
