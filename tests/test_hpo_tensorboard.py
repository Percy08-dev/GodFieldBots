import asyncio
import io
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from gf_common.domain import canonical, digest
from gf_common.hpo_update_bytes import encode_update
from gf_training.hpo_update_storage import update_name


class HistoryFiles:
    def __init__(self, root, *, compressed, campaign_sha=None, budget=500):
        self.root = root
        self.compressed = compressed
        for directory in ('.rust-player', 'generations', 'updates'):
            (root / directory).mkdir(parents=True)
        effective = {
            'training': {'max_updates': 1000},
            'hpo_spec': {'schema_version': 6, 'decision_budget': budget,
                'storage': {'hpo_diagnostics': {
                    'update_compression': 'zstd' if compressed else 'none',
                    'http_log_ram_root': '/tmp/ram', 'http_log_archive_root': '/tmp/archive',
                    'http_log_retention': 'errors', 'http_log_compression': 'zstd'}}},
        }
        effective['model'] = {'model_id': 'mlp', 'version': '5', 'temporal': {'kind': 'parallel-window-mlp'}}
        effective['hpo_spec'].update(encoder='canonical-rust',
            runtime={'inference_recipe': 'batched-torch-parallel-window-v1'},
            campaign_config_sha256=campaign_sha, effective_settings_sha256='f' * 64)
        self.state = {
            'schema_version': 5, 'run_variant': 'hpo-ppo-owned-rust-player-v1',
            'run_id': root.name, 'model_id': 'mlp', 'model_version': '5', 'seed': 17, 'status': 'running',
            'runtime_binding_sha256': 'a' * 64,
            'updates': 0, 'generation_sha256': None, 'effective_config': effective,
            'config_sha256': digest(effective),
        }
        self.write('.rust-player/operation-fresh.json', {
            'schema_version': 2, 'operation_type': 'hpo-train', 'run_id': root.name,
            'config_sha256': self.state['config_sha256'],
        })
        self.write('run.json', self.state)
        self.hashes = {0: self.generation(0, None)}

    def write(self, path, data):
        data = canonical(data).encode()
        (self.root / path).write_bytes(data)
        return sha256(data).hexdigest()

    def generation(self, n, parent_sha, *, update_parent=None, learning_diagnostics=None, game_actions=None):
        update_sha = None
        if n:
            metrics = {'total_loss': n / 10, 'policy_loss': -.03, 'value_mse': .4,
                'entropy': .8, 'approx_kl': .01, 'unknown': 999}
            if n == 1:
                metrics['diagnostics'] = {'schema_version': 1, 'clip_fraction': .3,
                    'explained_variance': None, 'pre_clip_grad_norm_mean': True,
                    'pre_clip_grad_norm_max': 17, 'learning_rate': .001}
            if learning_diagnostics is not None:
                metrics['learning_diagnostics'] = learning_diagnostics
            update = {
                'schema_version': 8, 'status': 'complete', 'run_id': self.root.name, 'model_id': 'mlp',
                'generation': n, 'parent_sha256': update_parent or parent_sha,
                'metrics': metrics, 'collection_seconds': 3.4, 'update_seconds': 1.2, 'actual_games': 5,
                'used_decisions': 2,
            }
            if game_actions is not None:
                update['source_proof'] = {'accepted_decisions': game_actions}
            data = encode_update(update, compressed=self.compressed)
            path = self.root / 'updates' / update_name(n, compressed=self.compressed)
            path.write_bytes(data)
            update_sha = sha256(data).hexdigest()
        return self.write(f'generations/{n:06d}.json', {
            'schema_version': 6, 'run_id': self.root.name, 'generation': n,
            'parent_sha256': parent_sha, 'update_sha256': update_sha, 'inference_sha256': 'b' * 64,
            'used_decisions': n * 2, 'collected_decisions': n * 3,
        })

    def commit_pointer(self, n, *, publish=True):
        self.write('latest.json', {'generation': n, 'sha256': self.hashes[n]})
        if publish:
            self.publish(n)

    def publish(self, n):
        self.state.update(updates=n, generation_sha256=self.hashes[n])
        self.write('run.json', self.state)

    def add(self, n, *, publish=True, update_parent=None, learning_diagnostics=None, game_actions=None):
        self.hashes[n] = self.generation(n, self.hashes[n - 1], update_parent=update_parent,
            learning_diagnostics=learning_diagnostics, game_actions=game_actions)
        self.commit_pointer(n, publish=publish)


@pytest.fixture(params=[False, True], ids=['json', 'zstd'])
def history_files(tmp_path, request):
    return HistoryFiles(tmp_path / 'standalone', compressed=request.param)


def test_backfill_then_reads_only_new_commits(history_files, monkeypatch):
    from gf_cli import hpo_progress_records as records

    history_files.add(1)
    history_files.add(2)
    history = records.StandaloneScalarHistory(history_files.root)
    reads = []
    real_read = records.read_hpo_update

    def count_read(parent, number, *args, **kwargs):
        reads.append(number)
        return real_read(parent, number, *args, **kwargs)

    monkeypatch.setattr(records, 'read_hpo_update', count_read)
    rows = history.poll()
    assert [row.step for row in rows] == [1, 2]
    assert rows[0].values == {
        'ppo/total_loss': .1, 'ppo/policy_loss': -.03, 'ppo/value_mse': .4,
        'ppo/entropy': .8, 'ppo/approx_kl': .01, 'diagnostics/clip_fraction': .3,
        'diagnostics/pre_clip_grad_norm_max': 17, 'diagnostics/learning_rate': .001,
        'timing/collection_seconds': 3.4, 'timing/update_seconds': 1.2,
        'progress/used_decisions': 2, 'progress/collected_decisions': 3,
    }
    assert 'diagnostics/clip_fraction' not in rows[1].values
    assert sorted(reads) == [1, 2]

    assert history.poll() == []
    history_files.add(3, publish=False)
    assert history.poll() is None
    assert sorted(reads) == [1, 2]
    history_files.publish(3)
    assert [row.step for row in history.poll()] == [3]
    assert history.poll() == []
    assert sorted(reads) == [1, 2, 3]


def test_requires_verified_generation_zero_and_no_point_at_zero(history_files):
    from gf_cli.hpo_progress_records import StandaloneScalarHistory

    history = StandaloneScalarHistory(history_files.root)
    assert history.poll() is None
    history_files.commit_pointer(0)
    assert history.poll() == []
    history_files.add(1)
    assert [row.step for row in history.poll()] == [1]


def test_extended_cumulative_counters_include_old_commits_once(history_files):
    from gf_cli.hpo_progress_records import StandaloneScalarHistory

    history_files.add(1)
    history = StandaloneScalarHistory(history_files.root)
    first = history.poll()[0].values
    assert 'progress/cumulative_games' not in first
    expanded = {'schema_version': 1, 'update': {}, 'epochs': [], 'opponents': {}}
    history_files.add(2, learning_diagnostics=expanded)
    second = history.poll()[0].values
    assert second['progress/cumulative_games'] == 10
    assert second['timing/cumulative_active_seconds'] == pytest.approx(9.2)
    history_files.add(3, learning_diagnostics=expanded, update_parent='a' * 64)
    assert history.poll() is None
    history_files.add(3, learning_diagnostics=expanded)
    third = history.poll()[0].values
    assert third['progress/cumulative_games'] == 15
    assert third['timing/cumulative_active_seconds'] == pytest.approx(13.8)
    assert history.poll() == []


@pytest.mark.parametrize('fault', ['update-bytes', 'update-parent', 'previous-anchor', 'rewind'])
def test_rejects_entire_invalid_suffix(history_files, fault):
    from gf_cli.hpo_progress_records import StandaloneScalarHistory

    history_files.add(1)
    history = StandaloneScalarHistory(history_files.root)
    assert [row.step for row in history.poll()] == [1]
    if fault == 'rewind':
        history_files.commit_pointer(0)
    else:
        if fault == 'previous-anchor':
            history_files.hashes[1] = 'f' * 64
        history_files.add(2, update_parent='e' * 64 if fault == 'update-parent' else None)
        history_files.add(3)
        if fault == 'update-bytes':
            name = update_name(2, compressed=history_files.compressed)
            (history_files.root / 'updates' / name).write_bytes(b'changed')
    assert history.poll() is None
    if fault == 'previous-anchor':
        history_files.hashes[1] = sha256(
            (history_files.root / 'generations/000001.json').read_bytes()).hexdigest()
    history_files.add(2)
    history_files.add(3)
    assert [row.step for row in history.poll()] == [2, 3]


@pytest.mark.parametrize(('tty', 'screen', 'once', 'json', 'tensorboard', 'starts'), [
    (True, True, False, False, True, 1),
    (True, False, False, False, True, 1),
    (True, True, True, False, True, 0),
    (True, True, False, True, True, 0),
    (False, False, False, False, True, 0),
    (True, True, False, False, False, 0),
])
def test_watch_tensorboard_terminal_line(
    tmp_path, monkeypatch, tty, screen, once, json, tensorboard, starts,
):
    from gf_cli import hpo_progress, hpo_tensorboard

    files = HistoryFiles(tmp_path / 'standalone', compressed=False)
    files.add(1)

    class Output(io.StringIO):
        def isatty(self):
            return tty

    started, closed, overviews = [], [], []
    url = 'TensorBoard: http://127.0.0.1:4321/'

    class Session:
        def __init__(self, root, *, interval):
            started.append((root, interval))

        def line(self):
            return url

        def publish_overview(self, overview):
            overviews.append(overview)

        def close(self):
            closed.append(True)

    frames = 0

    async def stop_after_two(_interval):
        nonlocal frames
        frames += 1
        if frames == 2:
            raise asyncio.CancelledError

    monkeypatch.setattr(hpo_progress, '_terminal_screen',
                        lambda _output: ('ENTER', 'LEAVE', 'CLEAR') if screen else None)
    monkeypatch.setattr(hpo_progress.asyncio, 'sleep', stop_after_two)
    monkeypatch.setattr(hpo_tensorboard, 'TensorBoardWatch', Session)
    output = Output()
    coroutine = hpo_progress.watch(files.root, output=output, once=once, as_json=json,
                                   tensorboard=tensorboard, interval=.2)
    if once:
        assert asyncio.run(coroutine) == 0
    else:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(coroutine)
    assert started == [(files.root, .2)] * starts
    assert closed == [True] * starts
    assert len(overviews) == 2 * starts
    assert all(step == 1 and '## Committed progress' in text for step, text in overviews)
    assert output.getvalue().splitlines().count(url) == starts * (2 if screen else 1)
    if screen and not (once or json):
        assert output.getvalue().endswith('LEAVE')


def test_tensorboard_missing_is_optional(tmp_path, monkeypatch):
    from gf_cli import hpo_tensorboard as tb

    monkeypatch.setattr(tb.importlib.util, 'find_spec', lambda _: None)
    session = tb.TensorBoardWatch(tmp_path, interval=1.)
    try:
        assert 'not installed' in session.line()
    finally:
        session.close()


@pytest.mark.parametrize('fail', [False, True])
def test_companion_status_and_reap(tmp_path, monkeypatch, fail):
    from gf_cli import hpo_tensorboard as tb

    popen = tb.subprocess.Popen
    started = []
    script = """
import os
import sys
from pathlib import Path

assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
directory = Path(sys.argv[1])
if sys.argv[2] == 'True':
    sys.exit(9)
(directory / 'status').write_text('4321 ready', encoding='ascii')
assert sys.stdin.read() == ''
"""

    def spawn(args, **kwargs):
        directory = Path(args[args.index('--work-dir') + 1])
        child = popen([sys.executable, '-c', script, str(directory), str(fail)], **kwargs)
        started.append((child, directory))
        return child

    monkeypatch.setattr(tb.importlib.util, 'find_spec', lambda _: object())
    monkeypatch.setattr(tb.subprocess, 'Popen', spawn)
    session = tb.TensorBoardWatch(tmp_path, interval=1.)
    child, directory = started[0]
    try:
        import time

        deadline = time.monotonic() + 3
        while 'starting' in session.line() and time.monotonic() < deadline:
            time.sleep(.01)
        assert ('exit 9' if fail else 'http://127.0.0.1:4321/') in session.line()
    finally:
        session.close()
    assert child.poll() == (9 if fail else 0)
    assert not directory.exists()


def test_worker_writes_tensorboard_scalar_events(tmp_path, monkeypatch):
    from gf_cli import hpo_tensorboard as tb

    program = pytest.importorskip('tensorboard.program')
    loader = pytest.importorskip('tensorboard.backend.event_processing.event_file_loader')
    summary_pb2 = pytest.importorskip('tensorboard.compat.proto.summary_pb2')
    files = HistoryFiles(tmp_path / 'standalone', compressed=True)
    files.add(1, learning_diagnostics={
        'schema_version': 1, 'update': {'gradient/gradient_clipping_rate': .9},
        'epochs': [{'approx_kl': .02}, {'approx_kl': .1}],
        'opponents': {'self': {'used_decisions': 2}, 'heuristic/refresh': {'used_decisions': 1}},
    })
    files.add(2)
    work_dir = tmp_path / 'dashboard'
    work_dir.mkdir()

    monkeypatch.setattr(program.TensorBoard, 'launch', lambda self: 'http://127.0.0.1:4321/')
    select = tb.select.select

    def stop_after_first_poll(readable, writable, exceptional, timeout):
        if readable == [sys.stdin]:
            return (readable if timeout else [], [], [])
        return select(readable, writable, exceptional, timeout)

    monkeypatch.setattr(tb.select, 'select', stop_after_first_poll)
    tb._worker(files.root, work_dir, 1.)

    assert (work_dir / 'status').read_text(encoding='ascii') == '4321 ready'
    [events] = (work_dir / 'events').glob('events.out.tfevents.*')
    summaries = [
        (event.step, {value.tag: value for value in event.summary.value})
        for event in loader.LegacyEventFileLoader(str(events)).Load() if event.HasField('summary')
    ]
    assert [step for step, _ in summaries] == [1, 2]
    loss = summaries[0][1]['ppo/total_loss']
    assert loss.metadata.plugin_data.plugin_name == 'scalars'
    assert loss.metadata.data_class == summary_pb2.DATA_CLASS_SCALAR
    assert list(loss.tensor.double_val) == [.1]
    assert {tag: list(summaries[0][1][tag].tensor.double_val) for tag in (
        'diagnostics/clip_fraction', 'gradient/gradient_clipping_rate',
        'epoch/01/approx_kl', 'epoch/02/approx_kl', 'opponent/self/used_decisions',
        'opponent/heuristic%2Frefresh/used_decisions', 'progress/cumulative_games',
        'progress/cumulative_decisions', 'progress/used_decisions_this_update', 'timing/cumulative_active_seconds',
    )} == {
        'diagnostics/clip_fraction': [.3], 'gradient/gradient_clipping_rate': [.9],
        'epoch/01/approx_kl': [.02], 'epoch/02/approx_kl': [.1], 'opponent/self/used_decisions': [2.],
        'opponent/heuristic%2Frefresh/used_decisions': [1.], 'progress/cumulative_games': [5.],
        'progress/cumulative_decisions': [2.], 'progress/used_decisions_this_update': [2.],
        'timing/cumulative_active_seconds': [4.6],
    }
    assert 'policy/final_approx_kl' not in summaries[0][1]
    assert 'diagnostics/clip_fraction' not in summaries[1][1]


def _watch_observation():
    return {
        'availability': 'available',
        'snapshot': {
            'standalone': True, 'phase': 'collect', 'status': 'running',
            'batch_games_ended': 51, 'batch_games_planned': 256,
            'transient_learner_decisions': 72, 'invocation_elapsed_seconds': 200.5,
            'target_updates': 145, 'eta_seconds': 111.4,
        },
        'durable': {
            'model': 'mlp', 'seed': 17, 'availability': 'available', 'status': 'running',
            'elapsed_seconds': 210.6, 'target_updates': 1000, 'decision_budget': 50000,
            'committed_updates': 12, 'committed_used': 1212, 'committed_collected': 1220,
            'latest_metrics': {'total_loss': .05, 'entropy': 1.24, 'approx_kl': .008},
            'latest_durations': {'collection_seconds': 12.3, 'update_seconds': 7.4},
            'last_collection_games_per_second': 8.2, 'last_collection_actions_per_second': 190.4,
        },
    }


def test_run_overview_uses_watch_values_in_four_groups():
    from gf_cli.hpo_progress import _standalone_overview

    value = _watch_observation()
    step, markdown = _standalone_overview(value)
    assert step == 12
    run, batch, committed, latest = markdown.split('\n\n## ')
    assert run.startswith('## Run\n')
    assert '**Model** mlp' in run and '**Seed** 17' in run and '**Recorded status** running' in run
    assert batch.startswith('Current batch\n')
    for item in ('collect', '51 / 256', '72', '200.50 s', '**Invocation ETA** 111 s'):
        assert item in batch
    assert committed.startswith('Committed progress\n')
    for item in ('12 / 145', '1,212 / 50,000', '1,220'):
        assert item in committed
    assert latest.startswith('Latest update\n')
    for item in ('0.05', '1.24', '0.008', '12.30 s', '7.40 s', '8.20 games/s · 190.40 actions/s'):
        assert item in latest


def test_run_overview_marks_independent_freshness_and_hides_stale_live_values():
    from gf_cli.hpo_progress import _standalone_overview

    value = _watch_observation()
    value['availability'] = 'stale'
    value['durable']['host_result'] = 'awaiting-supervised-finalization'
    step, markdown = _standalone_overview(value)
    assert step == 12
    assert 'Pending supervised finalization' in markdown
    assert '**Live observation** Stale' in markdown
    assert '**Run elapsed** 210.60 s' in markdown
    assert '**Updates** 12 / 1,000' in markdown
    assert '**Phase**' not in markdown and '51 / 256' not in markdown and 'Invocation ETA' not in markdown
    assert '0.05' in markdown and 'Last verified' not in markdown

    value['availability'] = 'available'
    value['durable']['availability'] = 'stale'
    step, markdown = _standalone_overview(value)
    assert step == 12
    assert '**Phase** collect' in markdown and '51 / 256' in markdown
    assert 'Last verified run records' in markdown and 'Invocation ETA' not in markdown
    assert '**Updates** 12 / 1,000' in markdown

    value['availability'] = 'missing'
    value['snapshot'] = None
    value['durable']['availability'] = 'partial'
    value['durable']['committed_updates'] = None
    value['durable']['latest_metrics'] = None
    step, markdown = _standalone_overview(value)
    assert step is None
    assert '**Live observation** Unavailable' in markdown
    assert 'Committed records unavailable' in markdown
    assert '**Updates**' not in markdown and '**Loss**' not in markdown
    assert '**Step 0** Unconfirmed placeholder' in markdown
    del value['durable']
    value.update(availability='available', snapshot={'standalone': True, 'phase': 'learn'})
    assert _standalone_overview(value) is None


def test_overview_preserves_confirmed_generation_zero():
    from gf_cli.hpo_progress import _standalone_overview

    value = _watch_observation()
    value['durable'].update(committed_updates=0, committed_used=0, committed_collected=0)
    step, markdown = _standalone_overview(value)
    assert step == 0 and '**Updates** 0 / 145' in markdown
    assert 'Unconfirmed placeholder' not in markdown


def test_overview_snapshot_replaces_only_changed_values(tmp_path, monkeypatch):
    import json

    from gf_cli import hpo_tensorboard as tb

    monkeypatch.setattr(tb.importlib.util, 'find_spec', lambda _: object())
    child = type('Child', (), {'poll': lambda self: None})()
    monkeypatch.setattr(tb.subprocess, 'Popen', lambda *args, **kwargs: child)
    session = tb.TensorBoardWatch(tmp_path, interval=1.)
    assert session._workspace is not None
    directory = Path(session._workspace.name)
    snapshot = directory / 'overview.json'
    try:
        session.publish_overview((1, '## First'))
        first = json.loads(snapshot.read_bytes())
        assert first['step'] == 1 and first['markdown'] == '## First'
        original = snapshot.stat().st_ino
        session.publish_overview((1, '## First'))
        assert snapshot.stat().st_ino == original
        session.publish_overview((2, '## Second'))
        assert snapshot.stat().st_ino != original
        assert json.loads(snapshot.read_bytes())['markdown'] == '## Second'
        snapshot.with_suffix('.next').mkdir()
        session.publish_overview((3, '## Fails'))
        assert not snapshot.exists()
    finally:
        session._workspace.cleanup()


def test_overview_reuses_native_text_routes_and_sanitizes_markdown(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from gf_cli import hpo_tensorboard as tb

    base = pytest.importorskip('tensorboard.plugins.base_plugin')
    util = pytest.importorskip('tensorboard.plugin_util')
    client = pytest.importorskip('werkzeug.test')
    plugins = tb._overview_plugins(tmp_path)
    overview = next(plugin for plugin in plugins if getattr(plugin, 'plugin_name', None) == 'text')
    assert sum(plugin is overview for plugin in plugins) == 1
    assert any(getattr(plugin, 'plugin_name', None) == 'scalars' for plugin in plugins)
    instance = overview(SimpleNamespace(sampling_hints={}, data_provider=None))
    assert instance.is_active()
    metadata = instance.frontend_metadata()
    assert isinstance(metadata, base.FrontendMetadata)
    assert metadata.tab_name == 'Overview'
    assert metadata.element_name == 'tf-text-dashboard'
    routes = instance.get_plugin_apps()
    tags = client.Client(routes['/tags']).get('/tags').get_json()
    assert tags == {'.': ['HPO watch']}
    http = client.Client(routes['/text'])

    def current_row():
        [row] = http.get('/text', query_string={'run': '.', 'tag': 'HPO watch'}).get_json()
        return row

    missing = current_row()
    assert missing['step'] == 0 and 'overview unavailable' in missing['text']
    assert 'Step 0 is an unconfirmed placeholder' in missing['text']
    snapshot = tmp_path / 'overview.json'
    snapshot.write_text(json.dumps({
        'wall_time': 123.45, 'step': 17, 'markdown': '## Run\n\n<script>bad()</script>\n\n**Seed** 17',
    }))
    first = current_row()
    assert first['step'] == 17
    assert '<h2>Run</h2>' in first['text'] and '<strong>Seed</strong> 17' in first['text']
    assert '<script>' not in first['text']
    second = {'wall_time': 123.46, 'step': 18, 'markdown': '## Current batch'}
    snapshot.write_text(json.dumps(second))
    assert current_row()['step'] == 18 and '<h2>Current batch</h2>' in current_row()['text']
    snapshot.write_text('malformed')
    corrupt = current_row()
    assert corrupt['step'] == 0 and 'Step 0 is an unconfirmed placeholder' in corrupt['text']
    snapshot.write_text(json.dumps({**second, 'step': True}))
    assert 'overview unavailable' in current_row()['text']
    assert http.get('/text', query_string={'run': 'anything', 'tag': 'HPO watch'}).get_json() == []

    def bad_render(_):
        raise RuntimeError('third-party rendering failure')

    monkeypatch.setattr(util, 'markdown_to_safe_html', bad_render)
    snapshot.write_text(json.dumps(second))
    degraded = current_row()
    assert degraded['step'] == 18 and 'overview unavailable' in degraded['text']
    assert 'unconfirmed placeholder' not in degraded['text']
    snapshot.write_text(json.dumps({**second, 'step': None}))
    unconfirmed = current_row()
    assert unconfirmed['step'] == 0 and 'Step 0 is an unconfirmed placeholder' in unconfirmed['text']


class CampaignFiles:
    campaign_id = '9bb8900a-2f58-4f2d-a654-56ce9884a534'
    run_id = 'c308b121-66bf-48c0-b283-432cf05a7f57'
    other_id = '83355bf4-1cf3-43c3-94be-9dae91de7290'
    game_seed = '10000000-0000-0000-0000-000000000001'

    def __init__(self, tmp_path, *, budget=500, generation_interval=None, compressed=False):
        self.seats = {'eval-p000000-seat0': 1, 'eval-p000000-seat1': 2}
        self.root = tmp_path / 'campaign'
        self.root.mkdir()
        self.supervision_id = 'a' * 32
        self.control = self.root / 'supervision' / self.supervision_id
        self.seed_folder = 'proposals/000000/seeds/17'
        self.config = {'schema_version': 6, 'base_config_sha256': 'e' * 64,
            'model_id': 'mlp', 'learning_seeds': [17], 'evaluation_game_seeds': [self.game_seed],
            'decision_budget': budget, 'storage': {'parent_root': str(tmp_path), 'campaign_dir': str(self.root)},
            'operating': {'max_updates': 1000, 'checkpoint_evaluation': {'enabled': True, 'updates': [0, 1]}}}
        if generation_interval is not None:
            self.config['training_opponents'] = {'version': '2', 'generation_interval_updates': generation_interval,
                                                'weights': {'self': '1'}}
        self.loaded_sha = digest({'campaign': self.config, 'base': self.config['base_config_sha256']})
        conditions = {'decision_budget': budget, 'learning_seeds': [17], 'game_seeds': [self.game_seed]}
        self.conditions_sha = digest(conditions)
        self.put('campaign.json', {'schema_version': 1, 'kind': 'hpo-campaign', 'campaign_id': self.campaign_id,
            'loaded_config_sha256': self.loaded_sha, 'effective_config': self.config,
            'conditions': conditions, 'conditions_sha256': self.conditions_sha})
        self.parent = self.new_run(self.run_id, compressed=compressed)
        self.select(self.parent)
        self.snapshot(self.parent)

    def put(self, path, data):
        full = self.root / path
        full.parent.mkdir(parents=True, exist_ok=True)
        raw = canonical(data).encode() + (b'' if full.is_relative_to(self.root / 'supervision') else b'\n')
        full.write_bytes(raw)
        return sha256(raw).hexdigest()

    def new_run(self, run_id, *, compressed=False):
        return HistoryFiles(self.root.parent / run_id, compressed=compressed, campaign_sha=self.loaded_sha,
                            budget=self.config['decision_budget'])

    def select(self, run, *, proposal=0):
        if run is None:
            awaiting_path = awaiting_sha = None
        else:
            awaiting_path = self.control / 'awaiting' / f'{self.supervision_id}.json'
            awaiting_sha = self.put(awaiting_path, {
                'kind': 'rust-player-training-awaiting-v1', 'schema_version': 1, 'campaign_id': self.campaign_id,
                'proposal_no': proposal, 'learning_seed': 17, 'run_id': run.root.name, 'run_path': str(run.root),
                'config_path': str(run.root / '.rust-player/effective-config.json'),
                'config_sha256': run.state['config_sha256'], 'runtime_binding_sha256': run.state['runtime_binding_sha256'],
                'operation_path': str(self.control / f'operation-{self.supervision_id}.json'),
                'operation_sha256': 'd' * 64, 'supervision_id': self.supervision_id, 'session_clock_sha256': 'c' * 64,
                'created_unix': 3,
            })
        self.put('supervision/current.json', {'kind': 'rust-player-campaign-supervision-v1', 'schema_version': 1,
            'campaign_id': self.campaign_id, 'supervision_id': self.supervision_id, 'session_clock_sha256': 'c' * 64,
            'awaiting_path': None if awaiting_path is None else str(awaiting_path),
            'awaiting_sha256': awaiting_sha, 'phase': 'control' if run is None else 'awaiting-host',
            'current_invocation_id': None})
        if run is not None:
            base = f'proposals/{proposal:06}'
            intent_sha = self.put(base + '/intent.json', {'kind': 'hpo-proposal-intent', 'schema_version': 1,
                'campaign_id': self.campaign_id, 'proposal_no': proposal})
            self.proposal_sha = self.put(base + '/proposal.json', {'kind': 'hpo-proposal', 'schema_version': 1,
                'intent_sha256': intent_sha, 'effective_settings_sha256': 'f' * 64})

    def snapshot(self, run, *, proposal=0, **fields):
        self.put('telemetry/progress.json', {'schema_version': 1, 'kind': 'hpo-progress',
            'updated_unix': 1., 'phase': 'evaluate', 'status': 'running', 'campaign': True,
            'run_id': run.root.name, 'proposal_no': proposal, 'seed': 17,
            'evaluation_generation': 0, 'evaluation_kind': 'checkpoint',
            'evaluation_games_archived': 1, 'evaluation_games_planned': 2, **fields})

    def seal_link(self, link):
        from gf_common.card_instance_collection import hpo_evaluation_groups
        from gf_common.schedule import serialize_schedule

        link.update(kind='hpo-evaluation-linkage', schema_version=2 if link['purpose'] == 'checkpoint' else 1,
                    right_parent=None, schedule_digest='0' * 64, policy_registry_digest='1' * 64)
        link['left_parent']['policy_label'] = 'frozen-model'
        link['schedule_digest'] = digest(serialize_schedule(hpo_evaluation_groups(link), 4))

    def termination(self, run_id, eval_id):
        context = {'campaign_id': self.campaign_id, 'operation_id': eval_id, 'kind': 'evaluation',
                   'run_id': run_id, 'evaluation_id': eval_id}
        return {'schema_version': 1, 'kind': 'hpo-gpu-termination', 'ticket': 'b' * 32,
                'admission_sha256': 'c' * 64, 'context_sha256': digest(context), 'boot_id': 'boot',
                'confirmed_unix': 20., 'resources': [{'key': 1, 'kind': 'worker', 'outcome': 'reaped', 'pid': 100}]}

    def checkpoint(self, run, generation, *, receipt_generation_sha=None, termination=None, intent_fields=None):
        base = f'{self.seed_folder}/checkpoint-evaluations/{generation}'
        facts = {'conditions_sha256': self.conditions_sha, 'run_id': run.root.name,
            'generation': generation, 'training_seed': 17,
            'generation_sha256': receipt_generation_sha or run.hashes[generation],
            'inference_sha256': 'b' * 64, 'decision_budget': 500,
            'runtime_binding_sha256': run.state['runtime_binding_sha256'], 'used_decisions': generation * 2,
            'training_games': generation * 8}
        boundary_sha = self.put(base + '/checkpoint.json', {'schema_version': 1,
            'kind': 'hpo-checkpoint-boundary', 'config_sha256': run.state['config_sha256'],
            'proposal_sha256': self.proposal_sha, 'run_path': str(run.root), **facts})
        eval_id = '117dc230-d834-4bb3-8e32-f884ebcf9fd8'
        gpu_ticket = 'b' * 32
        directory = str(self.root / 'evaluations' / eval_id)
        link = {'campaign_id': self.campaign_id, 'conditions_sha256': self.conditions_sha,
            'evaluation_id': eval_id, 'gpu_ticket': gpu_ticket, 'purpose': 'checkpoint',
            'game_seeds': [self.game_seed], 'learner_seats': self.seats,
            'left_parent': {k: facts[k] for k in ('run_id', 'training_seed', 'generation',
                                                   'generation_sha256', 'inference_sha256')}}
        link['left_parent'].update(run_path=str(run.root), checkpoint_receipt_sha256=boundary_sha)
        self.seal_link(link)
        intent = {'kind': 'hpo-evaluation-intent', 'schema_version': 1,
            'config_sha256': 'a' * 64, 'directory': directory, 'evaluation_id': eval_id}
        intent_sha = self.put(base + '/evaluation.intent.json', {**intent,
            'checkpoint_receipt_sha256': boundary_sha, 'conditions_sha256': self.conditions_sha,
            'generation': generation, 'inference_sha256': 'b' * 64,
            'game_seeds': [self.game_seed], 'training_games': facts['training_games'],
            'used_decisions': facts['used_decisions'], **(intent_fields or {})})
        gpu_sha = self.put(base + '/evaluation-gpu-termination.json',
            termination or self.termination(run.root.name, eval_id))
        games = [{'learner_seat': seat, 'episode_id': f'{eval_id}/{episode}', 'game_id': f'game-{seat}',
            'outcome': {'win': {'winner': 1}}} for episode, seat in self.seats.items()]
        self.put(base + '/evaluation.json', {**facts, 'schema_version': 1,
            'kind': 'hpo-checkpoint-evaluation', 'status': 'complete', 'config_sha256': intent['config_sha256'],
            'train_config_sha256': run.state['config_sha256'], 'directory': directory, 'linkage': link,
            'linkage_sha256': digest(link), 'checkpoint_receipt_sha256': boundary_sha,
            'evaluation_intent_sha256': intent_sha, 'gpu_termination_sha256': gpu_sha, 'elapsed_seconds': 3.75,
            'panel': {'games': 2, 'wins': 1, 'losses': 1, 'draws': 0, 'score': .5, 'win_rate': .5,
                'pairs': [{'game_seed': self.game_seed, 'games': games}]}})


def test_live_validation_is_read_at_curriculum_step_after_supervisor_resume(tmp_path):
    import json

    from gf_cli.hpo_campaign_progress import CampaignScalarHistory, read_native_campaign
    from gf_cli.hpo_progress import read_progress

    files = CampaignFiles(tmp_path, generation_interval=2)
    files.parent.add(1)
    files.parent.add(2)
    cold = f'{files.seed_folder}/checkpoint-evaluations/2'
    live = f'{files.seed_folder}/live-validations/2'
    files.checkpoint(files.parent, 2)
    receipt = json.loads((files.root / cold / 'evaluation.json').read_bytes())
    link = receipt['linkage']
    identifier, parent = link['evaluation_id'], link['left_parent']
    boundary = {'schema_version': 2, 'kind': 'hpo-live-checkpoint-v2', **parent,
        'proposal_sha256': files.proposal_sha, 'train_config_sha256': files.parent.state['config_sha256'],
        'used_decisions': 4, 'source_manifest_sha256': 'f' * 64, 'panel_sha256': 'd' * 64,
        'invocation_id': 'e' * 32, 'supervision_id': files.supervision_id, 'evaluation_id': identifier}
    del boundary['checkpoint_receipt_sha256']
    checkpoint_sha = files.put(live + '/checkpoint.json', boundary)
    parent['checkpoint_receipt_sha256'] = checkpoint_sha
    parked = {key: boundary[key] for key in ('run_id', 'invocation_id', 'generation', 'generation_sha256',
        'inference_sha256', 'source_manifest_sha256', 'evaluation_id', 'panel_sha256')}
    parked.update(schema_version=2, kind='rust-player-live-evaluation-boundary-v2', request_sha256='c' * 64)
    parked_sha = files.put(files.control / f'live-park-{identifier}.json', parked)
    manifest_sha = 'e' * 64
    retirement_sha = files.put(files.control / f'live-evaluation-{identifier}.json', {'schema_version': 2,
        'kind': 'rust-player-live-evaluation-retirement-v2', 'boundary_sha256': parked_sha,
        'evaluator_retirement': {'descendants_reaped': True, 'wait': {'exit_code': 0}},
        'result': {'request_sha256': parked['request_sha256'], 'manifest_sha256': manifest_sha,
                   'cleanup_confirmed': True, 'error': None}})
    files.put(live + '/intent.json', {'schema_version': 2, 'kind': 'hpo-live-validation-intent-v2',
        'checkpoint_sha256': checkpoint_sha, 'boundary_sha256': parked_sha, 'linkage': link,
        'config_sha256': receipt['config_sha256'], 'directory': receipt['directory']})
    panel_sha = files.put(live + '/evaluation.json', {'schema_version': 2, 'kind': 'hpo-live-validation-v2',
        'status': 'complete', 'checkpoint_sha256': checkpoint_sha, 'retirement_sha256': retirement_sha,
        'manifest_sha256': manifest_sha, 'originals_digest': 'f' * 64, 'linkage': link,
        'config_sha256': receipt['config_sha256'], 'directory': receipt['directory'],
        'panel': receipt['panel'], 'elapsed_seconds': 3.25})
    history = CampaignScalarHistory(files.root, read_native_campaign(files.root))
    first = history.poll(read_progress(files.root))
    assert first.step == 2
    assert all('evaluation/checkpoint/evaluation_seconds' not in row.values for row in first.rows)

    resume_path = files.control / f'live-resume-{identifier}.json'
    resume = {'schema_version': 2,
        'kind': 'rust-player-live-evaluation-resume-v2', 'boundary_sha256': parked_sha,
        'retirement_sha256': retirement_sha, 'panel_sha256': panel_sha}
    files.put(resume_path, {**resume, 'panel_sha256': '0' * 64})
    assert not history.poll(read_progress(files.root)).rows

    files.put(resume_path, resume)
    settled = history.poll(read_progress(files.root))
    assert [(row.step, row.values['evaluation/checkpoint/evaluation_seconds']) for row in settled.rows] == [(2, 3.25)]
    assert settled.rows[0].values['evaluation/checkpoint/paired_score'] == .5
    assert not history.poll(read_progress(files.root)).rows

    files.select(None)
    reopened = CampaignScalarHistory(files.root, read_native_campaign(files.root)).poll(read_progress(files.root))
    assert reopened.parent.run_id == files.run_id
    assert any(row.step == 2 and row.values.get('evaluation/checkpoint/evaluation_seconds') == 3.25
               for row in reopened.rows)


def test_campaign_history_pins_parent_and_ignores_live_counter_claims(tmp_path):
    from gf_cli.hpo_campaign_progress import CampaignScalarHistory, read_native_campaign
    from gf_cli.hpo_progress import read_progress

    files = CampaignFiles(tmp_path)
    files.parent.add(1)
    files.checkpoint(files.parent, 0)
    files.snapshot(files.parent, committed_updates=99, committed_used=500)
    history = CampaignScalarHistory(files.root, read_native_campaign(files.root))
    first = history.poll(read_progress(files.root, now=10.))
    assert first.step == 1
    assert first.parent.run_id == files.run_id
    assert 'Stale' in first.markdown and '1970-01-01T00:00:01' in first.markdown
    assert '1 / 1,000' in first.markdown
    assert 'checkpoint G0' in first.markdown
    assert {tag: row.step for row in first.rows for tag in row.values}['evaluation/checkpoint/paired_score'] == 0
    assert {tag: value for row in first.rows for tag, value in row.values.items()}[
        'evaluation/checkpoint/evaluation_seconds'] == 3.75

    other = files.new_run(files.other_id)
    other.add(1)
    files.snapshot(other)
    second = history.poll(read_progress(files.root, now=1.))
    assert second.parent == first.parent
    assert second.rows == []
    assert 'Different parent' in second.markdown
    assert '1 / 2' not in second.markdown

    files.select(other, proposal=1)
    files.snapshot(other, proposal=1)
    third = history.poll(read_progress(files.root, now=1.))
    assert third.parent.run_id == files.other_id
    assert third.parent.label != first.parent.label
    assert third.rows[0].step == 1
    assert '1 / 2' in third.markdown


def test_campaign_history_after_host_retires_requires_linked_generation(tmp_path):
    from gf_cli.hpo_campaign_progress import CampaignScalarHistory, read_native_campaign
    from gf_cli.hpo_progress import read_progress

    files = CampaignFiles(tmp_path)
    files.parent.add(1)
    files.checkpoint(files.parent, 0)
    files.checkpoint(files.parent, 1, receipt_generation_sha='0' * 64)
    files.select(None)
    history = CampaignScalarHistory(files.root, read_native_campaign(files.root))
    first = history.poll(read_progress(files.root))
    assert first.step == 1
    assert [(row.step, row.values['evaluation/checkpoint/win_rate']) for row in first.rows
            if 'evaluation/checkpoint/win_rate' in row.values] == [(0, .5)]

    files.checkpoint(files.parent, 1)
    second = history.poll(read_progress(files.root))
    assert [(row.step, row.values['evaluation/checkpoint/win_rate']) for row in second.rows] == [(1, .5)]
    files.parent.add(2, publish=False)
    transient = history.poll(read_progress(files.root))
    assert transient.step == 1
    assert transient.rows == []
    assert 'Last verified' in transient.markdown


@pytest.mark.parametrize('legacy_field', [{}, {'latest_actual_inference_decisions': None}])
def test_campaign_watch_reads_one_verified_legacy_update_for_text(tmp_path, legacy_field):
    import json

    from gf_cli.hpo_progress import watch

    files = CampaignFiles(tmp_path, compressed=True)
    expanded = {'schema_version': 1, 'update': {'progress/inference_decisions': 51}, 'epochs': [], 'opponents': {}}
    files.parent.add(1)
    files.parent.add(2, learning_diagnostics=expanded, game_actions=68)
    (files.parent.root / 'generations/000001.json').unlink()
    (files.parent.root / 'updates' / update_name(1, compressed=True)).unlink()
    files.snapshot(files.parent, committed_updates=2, committed_used=4, **legacy_field)
    output = io.StringIO()
    assert asyncio.run(watch(files.root, once=True, output=output)) == 0
    assert 'last collect=3.40s 1.47 games/s, 20.00 actions/s, 15.00 inference decisions/s' in output.getvalue()

    output = io.StringIO()
    assert asyncio.run(watch(files.root, once=True, as_json=True, output=output)) == 0
    snapshot = json.loads(output.getvalue())['snapshot']
    assert snapshot.get('latest_actual_inference_decisions') is None
    assert 'latest_durations' not in snapshot


def test_campaign_watch_legacy_updates_without_inference_still_show_available_rates(tmp_path):
    from gf_cli.hpo_progress import watch

    files = CampaignFiles(tmp_path)
    files.parent.add(1, game_actions=68)
    files.snapshot(files.parent, committed_updates=1, committed_used=2)
    output = io.StringIO()
    asyncio.run(watch(files.root, once=True, output=output))
    assert 'last collect=3.40s 1.47 games/s, 20.00 actions/s' in output.getvalue()
    assert 'inference decisions/s' not in output.getvalue()


@pytest.mark.parametrize('fault', ['run', 'proposal', 'seed', 'generation', 'used', 'gap',
                                  'update-parent', 'update-hash', 'ahead-of-run'])
def test_campaign_watch_does_not_mix_legacy_updates_or_parents(tmp_path, fault):
    from gf_cli.hpo_progress import watch

    files = CampaignFiles(tmp_path)
    expanded = {'schema_version': 1, 'update': {'progress/inference_decisions': 51}, 'epochs': [], 'opponents': {}}
    files.parent.add(1, learning_diagnostics=expanded, game_actions=68,
        publish=fault != 'ahead-of-run', update_parent='a' * 64 if fault == 'update-parent' else None)
    snapshot_parent = files.new_run(files.other_id) if fault == 'run' else files.parent
    if fault == 'gap':
        files.select(None)
    elif fault == 'update-hash':
        (files.parent.root / 'updates' / update_name(1, compressed=False)).write_bytes(b'{}')
    files.snapshot(snapshot_parent, proposal=int(fault == 'proposal'),
        **({'seed': 18} if fault == 'seed' else {}),
        committed_updates=2 if fault == 'generation' else 1, committed_used=3 if fault == 'used' else 2,
        latest_durations={'collection_seconds': 3.4}, latest_actual_games=5, latest_actual_game_actions=68)
    output = io.StringIO()
    asyncio.run(watch(files.root, once=True, output=output))
    assert '1.47 games/s, 20.00 actions/s' in output.getvalue()
    assert 'inference decisions/s' not in output.getvalue()


def test_campaign_watch_retries_transient_legacy_miss_and_caches_one_exact_commit(tmp_path, monkeypatch):
    from gf_cli import hpo_progress

    files = CampaignFiles(tmp_path)
    expanded = {'schema_version': 1, 'update': {'progress/inference_decisions': 51}, 'epochs': [], 'opponents': {}}
    files.parent.add(1, learning_diagnostics=expanded)
    files.snapshot(files.parent, committed_updates=1, committed_used=2)
    path = files.parent.root / 'updates' / update_name(1, compressed=False)
    data = path.read_bytes()
    path.unlink()
    output = io.StringIO()

    async def next_poll(_interval):
        count = len(output.getvalue().splitlines())
        if count == 1:
            path.write_bytes(data)
        elif count == 2:
            path.unlink()
            files.select(None)
        elif count == 3:
            files.snapshot(files.parent, committed_updates=2, committed_used=4)
        else:
            raise asyncio.CancelledError

    monkeypatch.setattr(hpo_progress.asyncio, 'sleep', next_poll)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(hpo_progress.watch(files.root, output=output, tensorboard=False))
    assert ['15.00 inference decisions/s' in line for line in output.getvalue().splitlines()] == [
        False, True, True, False]


def test_campaign_interactive_watch_starts_before_parent_exists(tmp_path, monkeypatch):
    from gf_cli import hpo_progress, hpo_tensorboard

    files = CampaignFiles(tmp_path)
    files.select(None)
    (files.root / 'telemetry/progress.json').unlink()

    class Output(io.StringIO):
        def isatty(self):
            return True

    started = []

    class Session:
        def __init__(self, root, *, interval):
            started.append(root)

        def line(self):
            return 'TensorBoard: http://127.0.0.1:4321/'

        def close(self):
            started.append('closed')

    async def stop(_interval):
        raise asyncio.CancelledError

    monkeypatch.setattr(hpo_tensorboard, 'TensorBoardWatch', Session)
    monkeypatch.setattr(hpo_progress, '_terminal_screen', lambda _: None)
    monkeypatch.setattr(hpo_progress.asyncio, 'sleep', stop)
    output = Output()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(hpo_progress.watch(files.root, output=output))
    assert started == [files.root, 'closed']
    assert 'http://127.0.0.1:4321/' in output.getvalue()


def test_campaign_final_scalar_requires_actual_final_training_and_same_cleanup(tmp_path):
    from gf_cli.hpo_campaign_progress import CampaignScalarHistory, read_native_campaign
    from gf_cli.hpo_progress import read_progress

    files = CampaignFiles(tmp_path, budget=2)
    run = files.parent
    run.state['status'] = 'complete'
    run.add(1)
    files.select(None)
    training = {key: 'e' * 64 for key in ('state_sha256', 'source_receipt_sha256', 'gpu_termination_sha256',
        'completion_receipt_sha256', 'prepared_sha256', 'exit_sha256')}
    training.update(schema_version=2, kind='hpo-rust-seed-training', run_id=files.run_id, run_path=str(run.root),
        generation=1, training_seed=17, generation_sha256=run.hashes[1], inference_sha256='b' * 64,
        used_decisions=2, proposal_sha256=files.proposal_sha, config_sha256=run.state['config_sha256'],
        runtime_binding_sha256=run.state['runtime_binding_sha256'])
    base = files.seed_folder
    training_sha = files.put(base + '/training.json', training)
    eval_id = '117dc230-d834-4bb3-8e32-f884ebcf9fd8'
    directory = str(files.root / 'evaluations' / eval_id)
    link = {'campaign_id': files.campaign_id, 'conditions_sha256': files.conditions_sha,
        'evaluation_id': eval_id, 'gpu_ticket': 'b' * 32, 'purpose': 'objective',
        'game_seeds': [files.game_seed], 'learner_seats': files.seats,
        'left_parent': {key: training[key] for key in ('run_id', 'run_path', 'training_seed', 'generation',
                                                       'generation_sha256', 'inference_sha256', 'source_receipt_sha256')}}
    files.seal_link(link)
    identity = [{'game_seed': files.game_seed, 'learner_seat': seat, 'episode_id': f'{eval_id}/{episode}',
                 'game_id': f'game-{seat}'} for episode, seat in files.seats.items()]
    projection = {'run': {'training_seed': 17, 'run_id': files.run_id, 'checkpoint_sha256': 'b' * 64,
                          'source_receipt_sha256': training['source_receipt_sha256'], 'games': identity},
        'conditions_sha256': files.conditions_sha, 'used_decisions': 2,
        'completed_normally': True, 'source_ok': True, 'save_ok': True, 'cleanup_ok': True,
        'games': [{'identity': game, 'result_json': '"draw"', 'end_kind': 'natural', 'transport_ok': True,
                   'save_ok': True, 'cleanup_ok': True} for game in identity]}
    files.put(base + '/evaluation.intent.json', {'kind': 'hpo-evaluation-intent', 'schema_version': 1,
        'training_receipt_sha256': training_sha, 'config_sha256': 'a' * 64,
        'evaluation_id': eval_id, 'directory': directory})
    termination = files.termination(files.run_id, eval_id)
    termination_path = base + '/evaluation-gpu-termination.json'
    termination_sha = files.put(termination_path, termination)
    files.put(base + '/evaluation.json', {'kind': 'hpo-seed-evaluation', 'schema_version': 1,
        'config_sha256': 'a' * 64, 'directory': directory, 'gpu_termination_sha256': termination_sha,
        'linkage_sha256': digest(link), 'linkage': link, 'conditions_sha256': files.conditions_sha,
        'training_receipt_sha256': training_sha, 'projection': projection})
    files.put(termination_path, {**termination, 'ticket': 'c' * 32})
    (files.root / 'telemetry/progress.json').unlink()
    history = CampaignScalarHistory(files.root, read_native_campaign(files.root))
    first = history.poll(read_progress(files.root))
    assert first.step == 1
    assert 'final G1' not in first.markdown

    files.put(termination_path, termination)
    second = history.poll(read_progress(files.root))
    assert [(row.step, row.values) for row in second.rows] == [(1, {
        'evaluation/final/win_rate': 0, 'evaluation/final/paired_score': .5})]
    assert 'final G1' in second.markdown


@pytest.mark.parametrize('telemetry', [None, b'corrupt optional telemetry'])
def test_idle_campaign_recovers_latest_verified_parent_without_progress(tmp_path, telemetry):
    from gf_cli.hpo_campaign_progress import CampaignScalarHistory, read_native_campaign
    from gf_cli.hpo_progress import read_progress

    files = CampaignFiles(tmp_path)
    files.parent.add(1)
    files.checkpoint(files.parent, 0)
    files.select(None)
    path = files.root / 'telemetry/progress.json'
    if telemetry is None:
        path.unlink()
    else:
        path.write_bytes(telemetry)
    # Canonical directory numbers are discovered from durable originals. The
    # trial cap and uncommitted/symlinked future proposal cannot choose a parent.
    future = files.root / 'proposals/1234567890'
    future.mkdir()
    (files.root / 'proposals/9876543210').symlink_to(future, target_is_directory=True)
    history = CampaignScalarHistory(files.root, read_native_campaign(files.root))
    observed = history.poll(read_progress(files.root))
    assert observed.step == 1
    assert observed.parent.run_id == files.run_id
    assert 'checkpoint G0' in observed.markdown
    assert 'Unavailable' in observed.markdown


@pytest.mark.parametrize('fault', ['ticket-only', 'foreign-context', 'wrong-intent-generation'])
def test_campaign_evaluation_rejects_hash_repinned_malformed_controls(tmp_path, fault):
    from gf_cli.hpo_campaign_progress import CampaignScalarHistory, read_native_campaign
    from gf_cli.hpo_progress import read_progress

    files = CampaignFiles(tmp_path)
    files.parent.add(1)
    eval_id = '117dc230-d834-4bb3-8e32-f884ebcf9fd8'
    options = {}
    if fault == 'ticket-only':
        options['termination'] = {'schema_version': 1, 'kind': 'hpo-gpu-termination', 'ticket': 'b' * 32}
    elif fault == 'foreign-context':
        options['termination'] = files.termination(files.other_id, eval_id)
    else:
        options['intent_fields'] = {'generation': 1}
    files.checkpoint(files.parent, 0, **options)
    history = CampaignScalarHistory(files.root, read_native_campaign(files.root))
    first = history.poll(read_progress(files.root))
    assert first.step == 1
    assert '## Committed evaluation' not in first.markdown
    assert all('evaluation/checkpoint/paired_score' not in row.values for row in first.rows)


def test_dashboard_has_only_one_event_writer_during_campaign_handoff(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from gf_cli import hpo_campaign_progress, hpo_tensorboard
    from gf_cli.hpo_progress_records import ScalarUpdate

    program = pytest.importorskip('tensorboard.program')
    writer_module = pytest.importorskip('tensorboard.summary.writer.event_file_writer')
    labels = ['parent-a', 'parent-b', 'parent-b', 'parent-a', 'parent-a']
    observations = iter(SimpleNamespace(parent=SimpleNamespace(label=label), step=1, markdown=label,
        rows=[ScalarUpdate(1, {'ppo/total_loss': .25})] if index in (0, 2, 4) else [])
        for index, label in enumerate(labels))
    monkeypatch.setattr(hpo_campaign_progress, 'read_native_campaign', lambda _: True)
    monkeypatch.setattr(hpo_campaign_progress, 'CampaignScalarHistory',
                        lambda *_: SimpleNamespace(poll=lambda _: next(observations)))
    monkeypatch.setattr(program.TensorBoard, 'launch', lambda self: 'http://127.0.0.1:4321/')
    events = []

    class Writer:
        active = 0

        def __init__(self, path):
            assert self.active == 0
            Writer.active += 1
            self.label = Path(path).name
            events.append(('open', self.label))

        def add_event(self, event):
            events.append(('emit', self.label))

        def flush(self):
            pass

        def close(self):
            assert self.active == 1
            Writer.active -= 1
            events.append(('close', self.label))

    monkeypatch.setattr(writer_module, 'EventFileWriter', Writer)
    polls = 0
    real_select = hpo_tensorboard.select.select

    def stop_after_handoff(readable, writable, exceptional, timeout):
        nonlocal polls
        if readable != [sys.stdin]:
            return real_select(readable, writable, exceptional, timeout)
        if timeout:
            polls += 1
        return (readable if polls == len(labels) else [], [], [])

    monkeypatch.setattr(hpo_tensorboard.select, 'select', stop_after_handoff)
    hpo_tensorboard._worker(tmp_path / 'campaign', tmp_path, 1.)
    assert events == [(action, label) for label in ('parent-a', 'parent-b', 'parent-a')
                      for action in ('open', 'emit', 'close')]
