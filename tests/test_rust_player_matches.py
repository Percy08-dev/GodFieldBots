"""Managed pump ordering/ownership fixtures; no game or Source authority."""
import asyncio
import json
import threading
import time
import uuid
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from gf_common.domain import EpisodeGroup, EpisodeSpec, digest
from gf_training.rust_player_storage import PolicyJournalContext


@dataclass(frozen=True)
class Controls:
    value: int


@dataclass(frozen=True)
class PrejoinControls(Controls):
    generator: str


def pump_fixture(tmp_path, monkeypatch, *, failure=None, concurrency=2, http_diagnostics=None,
                 native_rollout=False, player_worker_threads=None, startup_v2=False, shared_capacity=None,
                 prejoin=False):
    from gf_training import rust_player_matches as module
    events, servers = [], []
    execution, cleanup = time.monotonic()+30, time.monotonic()+40
    shared = shared_capacity is not None
    groups = tuple(EpisodeGroup(str(uuid.UUID(int=i+1)) if shared else f'seed-{i}',
        tuple(EpisodeSpec(f'e{i}{j}', ('p1', 'p2'), (1, 2),
        f'pair-{i}', 1) for j in range(2))) for i in range(3))
    game_ids = {ep.episode_id: f"{i:026d}" if shared else f"game-{ep.episode_id}"
                for i, ep in enumerate(ep for group in groups for ep in group.episodes)}
    policies = (PolicyJournalContext({'kind': 'random'}, {'policy': 'p1'}),
        PolicyJournalContext({'kind': 'heuristic'}, {'policy': 'p2'}))
    actions = PrejoinControls(1, module.GROUPED_GENERATOR_V7) if prejoin else Controls(1)
    rules = Controls(2)
    contexts = {ep.episode_id: {'run_id': 'run', 'trial': 'batch', 'episode_id': ep.episode_id,
        'actions': actions, 'rules': rules, 'numeric_costs': {'cost': 3}, 'policies': policies,
        'deadline': execution, 'clock': None} for group in groups for ep in group.episodes}
    arrivals = [('journal', 'e10'), ('terminal', 'e10'), ('terminal', 'e00'),
        ('terminal', 'e11'), ('terminal', 'e20'), ('terminal', 'e01'), ('terminal', 'e21')]
    class Runtime:
        def __init__(self):
            self.bundles = [SimpleNamespace(id=i, kind=kind, episode=ep, game=game_ids[ep],
                transport_sha256=str(i), reserved_bytes=i+1, written=False) for i, (kind, ep) in enumerate(arrivals)]
            for bundle in self.bundles:
                bundle._http_diagnostics = lambda: (1, 0, 1, False)
            self.started = []
            self.start_batches = []
            self.condition = threading.Condition()
            self.cancelled = False
        def start(self, specs):
            with self.condition:
                self.started.extend(specs)
                self.start_batches.append(tuple(s['episode'] for s in specs))
                events.append(('start', specs[0]['episode']))
                self.condition.notify_all()
        def next_storage(self, deadline):
            assert deadline == execution
            with self.condition:
                while not self.cancelled:
                    if self.bundles and any(s['episode'] == self.bundles[0].episode for s in self.started):
                        return self.bundles.pop(0)
                    self.condition.wait(deadline - time.monotonic())
                    if time.monotonic() >= deadline:
                        raise TimeoutError('original storage deadline')
                raise OSError('original storage cancelled')
        def storage_ack(self, bundle):
            assert bundle.written
            events.append(('ack', bundle.id))
        def cancel(self, reason):
            with self.condition:
                self.cancelled = True
                events.append(('runtime-cancel', reason))
                self.condition.notify_all()
        def wait(self, deadline):
            assert deadline == execution and not self.bundles
            events.append(('wait',))
        def completed_reports(self, keys):
            events.append(('reports', tuple(keys)))
            rows = [{'run': run, 'trial': trial, 'episode': ep} for run, trial, ep in keys]
            if shared:
                for row in rows:
                    episode = row['episode']
                    game = game_ids[episode]
                    row['report'] = {'game': game, 'shared_slot': {
                        'slot_id': 'wrong-slot' if failure == 'shared-slot' else episode,
                        'state': 'created', 'game_id': game}}
            return rows
    runtime = Runtime()
    pump = module.RustMatchPump(runtime)
    class Server:
        def __init__(self, binary, config, seed, count, directory, **kwargs):
            self.index, self.stopped = len(servers), False
            self.process, self.expected = object(), {'seed': seed}
            self.health = ({'exit_code': 0, 'shutdown': 'exited_before_stop' if failure == 'shared-stop'
                           else 'stdin_eof'} if shared else {'exit_code': 0})
            self.http_capture = kwargs.pop('http_capture', None)
            if shared:
                assert count == 6 and seed is None and directory.name == 'shared-server'
                self.plan = kwargs.pop('shared_plan')
                assert kwargs.pop('shared_max_active_games') == min(shared_capacity, 6)
                assert kwargs.pop('shared_tokio_workers') == 3
                self.shared_token_path = directory / 'management-token'
            assert binary == 'binary' and config == 'config' and count == (6 if shared else 2)
            assert kwargs == {'startup_seconds': 5., 'shutdown_seconds': 7.,
                'cleanup_deadline': cleanup, 'strict_cleanup_deadline': True}
            servers.append(self); events.append(('acquire', self.index))
        async def start(self):
            assert self in pump.servers.values()
            assert pump.server_history[self.index] == {'server': self, 'runtime_evidence': None}
            if failure == 'start': raise OSError('original server start failure')
            effective = self.expected
            if shared:
                return {'base_url': 'http://actual', 'shared_test_server_info': {
                    'effective_config': effective}}
            if startup_v2:
                effective = {**effective, 'schema_version': 2, 'storage': {'http_log_mode': 'errors'}}
            return {'base_url': 'http://actual', 'test_server_info': {'seed_fingerprint': 'fingerprint'},
                'test_server_config': effective}
        async def attest_shared(self, startup, *, deadline, request_seconds, facts):
            assert shared and startup['shared_test_server_info']['effective_config'] == self.expected
            assert deadline == execution and request_seconds == 9.
            if facts is not None:
                facts.observe_response(200)
            events.append(('attest-shared', self.index))
        async def stop(self):
            self.stopped = True; events.append(('stop', self.index))
            return self.health
        async def settle_http(self, **facts):
            assert self.stopped and facts == {'deadline': cleanup, 'abnormal': False,
                'responses': 7 if shared else 2, 'error_responses': 0,
                'transport_errors': 6 if shared else 2}
            events.append(('http-settle', self.index))
            if failure == "shared-http":
                return {"status": "archived", "capture_error": "private capture path", "observed_responses": 7,
                        "transport_errors": 6, "logged_error_responses": 0, "raw_bytes": 0, "archive_bytes": 18}
            return {'status': 'archived'}
    class Evidence:
        def preflight(self): raise AssertionError('preflight belongs to caller before try')
        def read_receipt(self, index):
            events.append(('receipt', index))
            if failure == 'receipt': raise OSError('original receipt failure')
            return {'executed': {'pid': 100+index}}
        def verify_executed(self, process):
            server = next(server for server in servers if server.process is process)
            return self.read_receipt(server.index)
        def prepare_executed_read(self, process, *, deadline):
            assert deadline == execution
            server = next(server for server in servers if server.process is process)
            return ExecutedRead(server.index, self)
        def confirm_executed_read(self, process, original):
            assert process is servers[original.index].process
    class ExecutedRead:
        def __init__(self, index, evidence):
            self.index = index
            self.evidence = evidence
        def read(self):
            return self.evidence.read_receipt(self.index)
    class Writer:
        def __init__(self):
            self.contexts = []
            self.evaluation = False
            self._rollout = object() if native_rollout else None
            self._actor_owned_journal = prejoin
        def _finish_rollout_registration(self):
            pass
        def _begin_rollout_read(self):
            return self._rollout
        def bind_contexts(self, actual, *, shared=False):
            self.contexts.append(actual); events.append(('bind', actual[0].episode_id))
            if shared:
                assert all(context.runtime_evidence is actual[0].runtime_evidence for context in actual)
            assert any(row['runtime_evidence'] is actual[0].runtime_evidence for row in pump.server_history)
            if failure == 'bind': raise OSError('original bind failure')
        def accept(self, bundle):
            events.append(('write', bundle.id))
            if failure == 'write': raise OSError('original writer failure')
            bundle.written = True
        def cancel(self, reason):
            events.append(('writer-cancel', reason))
    writer = Writer()
    monkeypatch.setattr(module, 'ManagedServer', Server)
    server_config = SimpleNamespace(binary='binary', config='config', startup_seconds=5., shutdown_seconds=7., request_seconds=9.)
    if shared:
        server_config.shared_max_active_games = shared_capacity
        server_config.shared_tokio_workers = 3
    def execute(*, batch_id='batch', output=tmp_path, **options):
        return pump.execute(groups, contexts, writer, server=server_config, actions=actions,
            max_decisions=11, output=output, execution_deadline=execution, cleanup_deadline=cleanup,
            game_concurrency=concurrency, run_id='run', batch_id=batch_id, evidence=Evidence(),
            **({} if player_worker_threads is None else {'player_worker_threads': player_worker_threads}),
            **({} if http_diagnostics is None else {'http_diagnostics': http_diagnostics}), **options)
    return pump, runtime, writer, contexts, servers, events, execute


def test_shared_testserver_owns_whole_plan_and_stops_after_native_drain(tmp_path, monkeypatch):
    from gf_common.hpo_storage import HPODiagnosticsConfig
    from gf_simulator_client.http import seed_fingerprint
    from gf_training import rust_player_matches

    def forbidden(*args, **kwargs):
        pytest.fail("successful shared collection entered failure diagnostics")

    monkeypatch.setattr(rust_player_matches, "_shared_health_error", forbidden)
    pump, runtime, writer, _, servers, events, execute = pump_fixture(
        tmp_path, monkeypatch, concurrency=2, shared_capacity=2,
        http_diagnostics=HPODiagnosticsConfig(str(tmp_path / 'ram'), str(tmp_path / 'archive')))
    execution = asyncio.run(execute())

    assert list(pump.servers.values()) == servers and len(servers) == 1
    assert runtime.start_batches == [('e00', 'e01', 'e10', 'e11', 'e20', 'e21')]
    plan = json.loads(servers[0].plan)
    assert plan['max_active_games'] == 2
    assert [s['slot_id'] for s in plan['slots']] == list(runtime.start_batches[0])
    assert len(writer.contexts) == 1
    assert [context.episode_id for context in writer.contexts[0]] == list(runtime.start_batches[0])
    assert len({s['seed'] for s in plan['slots']}) == 3
    for slot, spec in zip(plan['slots'], runtime.started, strict=True):
        native_server = spec['server']
        assert native_server['shared']['slot_id'] == slot['slot_id']
        assert native_server['shared']['token_path'] == str(servers[0].shared_token_path)
        assert native_server['expected_fingerprint'] == seed_fingerprint(slot['seed'])
    assert events.index(('receipt', 0)) < events.index(('attest-shared', 0)) < events.index(('start', 'e00'))
    assert all(events.index(('ack', i)) < events.index(('stop', 0)) for i in range(7))
    assert events.index(('wait',)) < events.index(('stop', 0))
    assert events.index(('stop', 0)) < events.index(('http-settle', 0))
    assert servers[0].http_capture.pair_id == 'shared-server'
    assert len({id(group['runtime_evidence']) for group in execution.completed_groups.values()}) == 1
    assert [s['slot_id'] for group in execution.completed_groups.values()
            for s in group['shared_slots']] == list(runtime.start_batches[0])


def test_shared_registration_failure_starts_no_native_games(tmp_path, monkeypatch):
    _, runtime, writer, _, _, events, execute = pump_fixture(
        tmp_path, monkeypatch, failure='bind', shared_capacity=2)

    with pytest.raises(OSError, match='original bind failure'):
        asyncio.run(execute())

    assert len(writer.contexts) == 1
    assert len(writer.contexts[0]) == 6
    assert ('attest-shared', 0) in events
    assert runtime.started == []


@pytest.mark.parametrize("cleanup_failure", [False, True])
def test_prejoin_bind_failure_settles_original_actors_before_server_stop(tmp_path, monkeypatch, cleanup_failure):
    from gf_training import rust_player_matches as module

    _, runtime, writer, _, servers, events, execute = pump_fixture(
        tmp_path, monkeypatch, failure="bind", concurrency=6, shared_capacity=6,
        native_rollout=True, prejoin=True,
    )

    def launch(specs, *, prejoin):
        assert prejoin and len(specs) == 6 and not writer.contexts
        events.append(("prejoin-launched",))

    def settle(deadline):
        assert deadline > time.monotonic() and runtime.cancelled and not servers[0].stopped
        events.append(("actors-settled",))
        if cleanup_failure:
            raise TimeoutError("prejoin cleanup expired")

    monkeypatch.setattr(runtime, "start", launch)
    monkeypatch.setattr(runtime, "wait", settle)
    monkeypatch.setattr(runtime, "activate_prejoin", lambda: pytest.fail("failed binding opened Join"), raising=False)

    async def inline(call, *args, **kwargs):
        return call(*args, **kwargs)

    monkeypatch.setattr(module.asyncio, "to_thread", inline)
    async def run():
        try:
            return await execute()
        finally:
            await servers[0].stop()

    with pytest.raises(OSError, match="original bind failure") as caught:
        asyncio.run(run())
    assert (events.index(("prejoin-launched",)) < events.index(("bind", "e00"))
            < events.index(("actors-settled",)) < events.index(("stop", 0)))
    if cleanup_failure:
        assert "prejoin worker settled with TimeoutError" in caught.value.__notes__


@pytest.mark.parametrize("outcome", ["success", "retirement-fault", "retirement-cancel", "registration-cancel", "deadline"])
def test_prejoin_parent_retirement_gates_join(tmp_path, monkeypatch, outcome):
    from gf_training import rust_player_matches as module

    _, runtime, writer, _, servers, events, execute = pump_fixture(
        tmp_path, monkeypatch, concurrency=6, shared_capacity=6, native_rollout=True, prejoin=True,
    )
    owner = threading.get_ident()
    primary = OSError('original retirement failure')
    joined = OSError('passed Join gate')
    deadline = time.monotonic() + 30

    def launch(specs, *, prejoin):
        assert prejoin and len(specs) == 6 and not writer.contexts
        events.append(('prejoin-launched',))

    def settle(_deadline):
        assert runtime.cancelled and not servers[0].stopped
        events.append(('actors-settled',))

    def cancel_current():
        task = asyncio.current_task()
        assert task is not None
        asyncio.get_running_loop().call_soon(task.cancel, 'retirement-boundary cancellation')

    def finish_registration():
        events.append(('registration',))
        if outcome == 'registration-cancel':
            cancel_current()

    def activate():
        events.append(('join',))
        # Stop at the requested boundary. Other tests exercise terminal drain.
        raise joined

    def retire():
        nonlocal deadline
        assert threading.get_ident() == owner
        assert events[-1] == ('prejoin-launched',)
        events.append(('retire',))
        if outcome == 'retirement-fault':
            raise primary
        if outcome == 'retirement-cancel':
            cancel_current()
        if outcome == 'deadline':
            deadline = 0

    # Keep real task scheduling for the cancellation race while running the
    # fake Native owners inline, as in the binding error coverage above.
    async def inline(call, *args, **kwargs):
        return call(*args, **kwargs)

    original_remaining = module.remaining

    def remaining(actual_deadline):
        return original_remaining(min(deadline, actual_deadline))

    monkeypatch.setattr(module.asyncio, 'to_thread', inline)
    monkeypatch.setattr(module, 'remaining', remaining)
    monkeypatch.setattr(runtime, 'start', launch)
    monkeypatch.setattr(runtime, 'wait', settle)
    monkeypatch.setattr(writer, '_finish_rollout_registration', finish_registration)
    monkeypatch.setattr(runtime, 'activate_prejoin', activate, raising=False)

    async def run():
        try:
            return await execute(retire_before_join=retire)
        finally:
            if servers:
                await servers[0].stop()

    expected = {'success': OSError, 'retirement-fault': OSError, 'deadline': TimeoutError,
        'retirement-cancel': asyncio.CancelledError, 'registration-cancel': asyncio.CancelledError}[outcome]
    with pytest.raises(expected) as error:
        asyncio.run(run())
    if outcome == 'success':
        assert error.value is joined
        assert events.index(('retire',)) < events.index(('registration',)) < events.index(('join',))
    else:
        assert ('join',) not in events
    if outcome == 'retirement-fault':
        assert error.value is primary
        assert not writer.contexts
    assert events.count(('prejoin-launched',)) == 1
    assert events.index(('actors-settled',)) < events.index(('stop', 0))


@pytest.mark.parametrize("actor_owned", [False, True], ids=["mailbox", "actor-owned"])
def test_shared_native_journal_accepts_plan_larger_than_concurrent_games(
    tmp_path, monkeypatch, actor_owned
):
    _, runtime, writer, _, _, events, execute = pump_fixture(
        tmp_path, monkeypatch, concurrency=2, shared_capacity=2, native_rollout=True)
    runtime.bundles = [bundle for bundle in runtime.bundles if bundle.kind == "terminal"]
    if actor_owned:
        for terminal in runtime.bundles:
            terminal.id += 20

    def next_terminal(deadline):
        terminal = runtime.next_storage(deadline)
        prior = [{"id": 26 - terminal.id, "kind": "pending"}] if actor_owned else []
        return SimpleNamespace(prior_receipts=lambda: json.dumps(prior), bundle=lambda: terminal)

    writer._rollout = SimpleNamespace(next_terminal=next_terminal, actor_owned=lambda: actor_owned)
    writer.accept_rollout = lambda bundle, _: writer.accept(bundle)
    writer._finish_rollout_read = lambda *, failed: events.append(("finish", failed))

    matches = asyncio.run(execute())
    assert matches.total == 6
    assert len(runtime.start_batches) == 1 and len(runtime.start_batches[0]) == 6
    assert events.index(("finish", False)) < events.index(("stop", 0))
    terminal_ids = list(range(21, 27)) if actor_owned else list(range(1, 7))
    assert {event[1] for event in events if event[0] == "ack"} == set(terminal_ids)
    expected = list(range(6)) + terminal_ids if actor_owned else terminal_ids
    assert [row["id"] for row in matches.accepted] == expected


@pytest.mark.parametrize(("condition", "message"), (
    ("shared-stop", "graceful shutdown"),
    ("shared-slot", "slot receipt"),
    ("shared-http", "HTTP diagnostic custody"),
))
def test_shared_testserver_requires_stop_and_matching_slot_receipts(tmp_path, monkeypatch, condition, message):
    from gf_cli.rust_player_failure import failure_detail
    from gf_common.domain import ContractError
    from gf_common.hpo_storage import HPODiagnosticsConfig

    diagnostics = HPODiagnosticsConfig(str(tmp_path / "ram"), str(tmp_path / "archive")) if condition == "shared-http" else None
    _, _, _, _, servers, _, execute = pump_fixture(
        tmp_path, monkeypatch, concurrency=2, shared_capacity=2, failure=condition, http_diagnostics=diagnostics)
    with pytest.raises(ContractError, match=message) as failed:
        asyncio.run(execute())
    detail = failure_detail(failed.value)
    if condition == "shared-stop":
        assert detail["observations"]["simulator"] == {
            "stopped": True, "exit_code": 0, "shutdown": "exited_before_stop",
            "log_error": False, "reap_failure": False, "budget_overrun": False,
        }
    elif condition == "shared-http":
        assert detail["observations"]["simulator"]["shutdown"] == "stdin_eof"
        assert detail["observations"]["http"] == {
            "status": "archived", "capture_error": True, "observed_responses": 7,
            "transport_errors": 6, "logged_error_responses": 0, "raw_bytes": 0, "archive_bytes": 18,
        }
        assert "private capture path" not in str(detail)
    else:
        assert "observations" not in detail
    assert len(servers) == 1 and servers[0].stopped


def test_parallel_native_startup_joins_bounded_groups_before_planned_bind_and_wave(tmp_path, monkeypatch):
    from gf_training import rust_player_matches as module

    pump, runtime, writer, _, servers, events, execute = pump_fixture(
        tmp_path, monkeypatch, concurrency=6, native_rollout=True, player_worker_threads=2,
    )
    original_start = module.ManagedServer.start
    running = set()

    class WaveAdmitted(Exception):
        pass

    async def start(server):
        if server.index < 2:
            assert set(pump.servers) == {0, 1}
        running.add(server.index)
        try:
            if server.index == 0:
                async with asyncio.timeout(1):
                    while pump.server_history[1]['runtime_evidence'] is None:
                        await asyncio.sleep(0)
            elif server.index == 1:
                assert running == {0, 1}
            else:
                assert running == {2}
                assert all(row['runtime_evidence'] for row in pump.server_history[:2])
            return await original_start(server)
        finally:
            running.remove(server.index)

    def launch(specs):
        assert not running
        assert [pair[0].episode_id for pair in writer.contexts] == ['e00', 'e10', 'e20']
        assert all(row['runtime_evidence'] for row in pump.server_history)
        assert tuple(spec['episode'] for spec in specs) == ('e00', 'e01', 'e10', 'e11', 'e20', 'e21')
        raise WaveAdmitted

    async def inline(call, *args):
        return call(*args)

    monkeypatch.setattr(module.ManagedServer, 'start', start)
    monkeypatch.setattr(runtime, 'start', launch)
    monkeypatch.setattr(module.asyncio, 'to_thread', inline)
    with pytest.raises(WaveAdmitted):
        asyncio.run(execute())
    assert len(servers) == 3 and not running
    assert [i for kind, i in events if kind == 'receipt'] == [1, 0, 2]
    assert events.index(('receipt', 2)) < events.index(('bind', 'e00'))


@pytest.mark.parametrize('cancel', [False, True])
def test_parallel_native_startup_keeps_same_cleanup_owners_and_primary_failure(tmp_path, monkeypatch, cancel):
    from gf_common.hpo_storage import HPODiagnosticsConfig
    from gf_training import rust_player_matches as module

    config = HPODiagnosticsConfig(str(tmp_path / 'ram'), str(tmp_path / 'archive'))
    pump, runtime, writer, _, servers, _, execute = pump_fixture(
        tmp_path, monkeypatch, concurrency=6, native_rollout=True,
        player_worker_threads=2, http_diagnostics=config,
    )
    original_start = module.ManagedServer.start
    owned = asyncio.Event()
    finished = set()
    error = OSError('original parallel startup failure')
    cause = ValueError('simulator rejected startup')

    async def start(server):
        assert set(pump.servers) == {0, 1}
        assert all(owner in pump._pending_http for owner in pump.servers.values())
        try:
            if server.index == 0:
                return await original_start(server)
            async with asyncio.timeout(1):
                while pump.server_history[0]['runtime_evidence'] is None:
                    await asyncio.sleep(0)
            owned.set()
            if cancel:
                await asyncio.Future()
            raise error from cause
        finally:
            finished.add(server.index)

    async def run():
        task = asyncio.create_task(execute())
        if cancel:
            await asyncio.wait_for(owned.wait(), 1)
            task.cancel('original parallel startup cancellation')
            with pytest.raises(asyncio.CancelledError, match='original parallel startup cancellation'):
                await task
        else:
            with pytest.raises(OSError, match='original parallel startup failure') as caught:
                await task
            assert caught.value is error
            assert caught.value.__cause__ is cause

    monkeypatch.setattr(module.ManagedServer, 'start', start)
    async def inline(call, *args):
        return call(*args)
    monkeypatch.setattr(module.asyncio, 'to_thread', inline)
    asyncio.run(run())
    assert finished == {0, 1}
    assert list(pump.servers.values()) == servers
    assert set(pump._pending_http) == set(servers)
    assert [row['server'] for row in pump.server_history] == servers
    assert pump.server_history[0]['runtime_evidence'] == {'executed': {'pid': 100}}
    assert pump.server_history[1]['runtime_evidence'] is None
    assert not runtime.started and not writer.contexts


@pytest.mark.parametrize('failure', [False, True])
def test_parallel_native_attestation_drains_original_readers_through_repeat_cancellation(tmp_path, monkeypatch, failure):
    from gf_training import rust_player_matches as module

    pump, runtime, writer, _, _, _, execute = pump_fixture(
        tmp_path, monkeypatch, concurrency=6, native_rollout=True, player_worker_threads=2,
    )
    entered, release = asyncio.Event(), asyncio.Event()
    readers, retired = set(), set()

    async def read(call, *args):
        index = call.__self__.index
        readers.add(index)
        if readers == {0, 1}:
            entered.set()
        try:
            await release.wait()
            if failure and index == 1:
                raise OSError('original executable read failure')
            return call(*args)
        finally:
            retired.add(index)

    async def run():
        task = asyncio.create_task(execute())
        try:
            await asyncio.wait_for(entered.wait(), 1)
            task.cancel('first startup cancellation')
            await asyncio.sleep(0)
            task.cancel('repeated startup cancellation')
            await asyncio.sleep(0)
            assert not task.done() and not retired
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError, match='first startup cancellation'):
            await task

    monkeypatch.setattr(module.asyncio, 'to_thread', read)
    asyncio.run(run())
    assert retired == {0, 1}
    assert set(pump.servers) == {0, 1}
    assert pump.server_history[0]['runtime_evidence'] == {'executed': {'pid': 100}}
    second = None if failure else {'executed': {'pid': 101}}
    assert pump.server_history[1]['runtime_evidence'] == second
    assert not runtime.started and not writer.contexts


def test_match_pump_uses_v1_http_projection_and_keeps_v2_startup_evidence(tmp_path, monkeypatch):
    _, runtime, _, _, servers, _, execute = pump_fixture(tmp_path, monkeypatch, startup_v2=True)
    result = asyncio.run(execute())
    for spec in runtime.started:
        expected = servers[int(spec['episode'][1])].expected
        assert spec['server']['expected_effective'] == expected
    for group in result.completed_groups.values():
        assert group['startup']['test_server_config']['schema_version'] == 2


def test_match_pump_preserves_slots_write_ack_arrival_and_plan_report_order(tmp_path, monkeypatch):
    pump, runtime, writer, contexts, servers, events, execute = pump_fixture(tmp_path, monkeypatch)
    result = asyncio.run(execute())
    assert [row['episode'] for row in result.accepted] == ['e10', 'e10', 'e00', 'e11', 'e20', 'e01', 'e21']
    assert [row['episode'] for row in result.reports] == ['e00', 'e01', 'e10', 'e11', 'e20', 'e21']
    assert [spec['episode'] for spec in runtime.started] == ['e00', 'e10', 'e11', 'e01', 'e20', 'e21']
    assert events.index(('stop', 1)) < events.index(('acquire', 2))
    assert result.total == 6 and all(server.stopped for server in servers)
    assert len(pump.server_history) == len(servers) == 3
    for row in result.accepted:
        assert events.index(('write', row['id'])) < events.index(('ack', row['id']))
    assert events[-2] == ('wait',) and events[-1][0] == 'reports'
    for index, actual in enumerate(writer.contexts):
        from dataclasses import asdict
        assert result.bound_contexts[index] == digest([asdict(context) for context in actual])
        assert result.receipts[index] is actual[0].runtime_evidence
        assert result.completed_groups[index]['runtime_evidence'] is result.receipts[index]
    spec = runtime.started[0]
    assert spec['numeric_costs'] is contexts['e00']['numeric_costs']
    assert spec['policies'][0] is contexts['e00']['policies'][0].native


def test_http_pair_facts_settle_after_terminal_ack_without_changing_capture_receipts(tmp_path, monkeypatch):
    from gf_common.hpo_storage import HPODiagnosticsConfig

    config = HPODiagnosticsConfig(str(tmp_path / 'ram'), str(tmp_path / 'archive'))
    pump, _, _, _, servers, events, execute = pump_fixture(tmp_path, monkeypatch, http_diagnostics=config)
    result = asyncio.run(execute())
    assert all(server.http_capture is not None for server in servers)
    assert events.index(('ack', 3)) < events.index(('stop', 1)) < events.index(('http-settle', 1))
    assert events.index(('http-settle', 1)) < events.index(('acquire', 2))
    assert all(group['http_diagnostics'] == {'status': 'archived'} for group in result.completed_groups.values())
    assert all(item['http_diagnostics'] == {'status': 'archived'} for item in pump.server_history)
    assert all(set(row) == {'id', 'kind', 'episode', 'game', 'transport_sha256', 'bytes'}
               for row in result.accepted)


@pytest.mark.parametrize('concurrency', [6, 8])
def test_match_pump_admits_fitting_wave_once_after_all_contexts_are_bound(tmp_path, monkeypatch, concurrency):
    _, runtime, writer, _, servers, events, execute = pump_fixture(tmp_path, monkeypatch, concurrency=concurrency)
    # Odd seats finish first. Each group must remain alive until both of its
    # original terminal records have passed writer acceptance and ACK.
    runtime.bundles[:] = [runtime.bundles[i] for i in (3, 5, 6, 1, 2, 4)]
    first_start = runtime.start

    def start(specs):
        assert len(writer.contexts) == 3
        first_start(specs)

    monkeypatch.setattr(runtime, 'start', start)
    result = asyncio.run(execute())

    planned = ('e00', 'e01', 'e10', 'e11', 'e20', 'e21')
    assert runtime.start_batches == [planned]
    assert tuple(row['episode'] for row in result.reports) == planned
    assert [row['episode'] for row in result.accepted] == ['e11', 'e01', 'e21', 'e10', 'e00', 'e20']
    for index, (pair, server) in enumerate(zip(writer.contexts, servers, strict=True)):
        first, second = runtime.started[index * 2:index * 2 + 2]
        assert server.expected == {'seed': f'seed-{index}'} and server.stopped
        assert first['runtime_evidence'] is second['runtime_evidence'] is result.receipts[index]
        assert first['runtime_evidence'] is pair[0].runtime_evidence is pair[1].runtime_evidence
        for row in result.accepted:
            if row['episode'] in planned[index * 2:index * 2 + 2]:
                assert events.index(('ack', row['id'])) < events.index(('stop', index))


def test_match_pump_retains_same_runtime_handle_map_and_original_history_across_executes(tmp_path, monkeypatch):
    pump, runtime, _writer, contexts, servers, _events, execute = pump_fixture(tmp_path, monkeypatch)
    handles, history = pump.servers, pump.server_history
    asyncio.run(execute())
    original = tuple(history)
    for context in contexts.values(): context['trial'] = 'next-batch'
    arrivals = [('journal', 'e10'), ('terminal', 'e10'), ('terminal', 'e00'),
        ('terminal', 'e11'), ('terminal', 'e20'), ('terminal', 'e01'), ('terminal', 'e21')]
    runtime.bundles = [SimpleNamespace(id=100+i, kind=kind, episode=ep, game='game-'+ep,
        transport_sha256=str(i), reserved_bytes=i+1, written=False) for i, (kind, ep) in enumerate(arrivals)]
    result = asyncio.run(execute(batch_id='next-batch', output=tmp_path/'next'))
    assert pump.runtime is runtime and pump.servers is handles and pump.server_history is history
    assert all(now is before for now, before in zip(history[:3], original, strict=True))
    assert len(history) == len(servers) == 6 and all(server.stopped for server in servers)
    assert [handles[i] for i in range(3)] == servers[3:]
    assert all(key[1] == 'next-batch' for key in result.keys)
    assert not pump._pending_http


def test_match_pump_keeps_draining_originals_during_server_stop(tmp_path, monkeypatch):
    from gf_training import rust_player_matches as module

    _, runtime, _, _, _, events, execute = pump_fixture(tmp_path, monkeypatch)
    stopping_group = 1
    concurrent_terminal = runtime.bundles.pop(5)
    runtime.bundles.insert(4, concurrent_terminal)
    original_stop = module.ManagedServer.stop
    original_ack = runtime.storage_ack

    async def run():
        loop = asyncio.get_running_loop()
        released = asyncio.Event()

        def ack(bundle):
            original_ack(bundle)
            if bundle is concurrent_terminal:
                loop.call_soon_threadsafe(released.set)

        async def stop(server):
            if server.index == stopping_group:
                await asyncio.wait_for(released.wait(), 2)
            return await original_stop(server)

        monkeypatch.setattr(runtime, 'storage_ack', ack)
        monkeypatch.setattr(module.ManagedServer, 'stop', stop)
        return await execute()

    result = asyncio.run(run())
    assert events.index(('ack', concurrent_terminal.id)) < events.index(('stop', stopping_group))
    assert [r['id'] for r in result.accepted] == [0, 1, 2, 3, 5, 4, 6]


def test_match_pump_worker_failure_wakes_terminal_wait_and_cancels_both_owners(tmp_path, monkeypatch):
    _, runtime, _, _, _, events, execute = pump_fixture(tmp_path, monkeypatch, failure='write')

    async def run():
        with pytest.raises(OSError, match='original writer failure'):
            await asyncio.wait_for(execute(), 2)

    asyncio.run(run())
    assert runtime.cancelled and any(event[0] == 'writer-cancel' for event in events)
    assert not any(event[0] in ('ack', 'stop', 'wait', 'reports') for event in events)


def test_match_pump_preserves_reader_failure_when_native_rolling_start_races_it(tmp_path, monkeypatch):
    _, runtime, _, _, _, events, execute = pump_fixture(tmp_path, monkeypatch)
    rolling_start = threading.Event()
    native_cancelled = threading.Event()
    original_start, original_cancel = runtime.start, runtime.cancel
    original_error = OSError('original reader failure')
    original_next = runtime.next_storage

    def receive(deadline):
        if runtime.bundles[0].id == 2:
            assert rolling_start.wait(2)
            raise original_error
        return original_next(deadline)

    def start(specs):
        if specs[0]['episode'] == 'e11':
            rolling_start.set()
            assert native_cancelled.wait(2)
            raise RuntimeError('native scheduler closed')
        original_start(specs)

    def cancel(reason):
        original_cancel(reason)
        native_cancelled.set()

    monkeypatch.setattr(runtime, 'next_storage', receive)
    monkeypatch.setattr(runtime, 'start', start)
    monkeypatch.setattr(runtime, 'cancel', cancel)

    with pytest.raises(OSError, match='original reader failure') as caught:
        asyncio.run(execute())
    assert caught.value is original_error
    assert runtime.start_batches == [('e00',), ('e10',)]
    assert ('ack', 1) in events and ('ack', 2) not in events


def test_match_pump_repeated_cancellation_joins_original_drain(tmp_path, monkeypatch):
    _, runtime, _, _, _, events, execute = pump_fixture(tmp_path, monkeypatch)
    release = threading.Event()

    async def run():
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        cancelled = asyncio.Event()
        original_cancel = runtime.cancel

        def receive(deadline):
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(4)
            events.append(('drain-exited',))
            raise OSError('original storage cancelled')

        def cancel(reason):
            original_cancel(reason)
            cancelled.set()

        monkeypatch.setattr(runtime, 'next_storage', receive)
        monkeypatch.setattr(runtime, 'cancel', cancel)
        task = asyncio.create_task(execute())
        try:
            await asyncio.wait_for(entered.wait(), 2)
            task.cancel('primary cancellation')
            await asyncio.wait_for(cancelled.wait(), 2)
            task.cancel('repeated cancellation')
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError, match='primary cancellation'):
            await task

    asyncio.run(run())
    assert ('drain-exited',) in events
    assert any(event[0] == 'writer-cancel' for event in events)
    assert not any(event[0] in ('ack', 'wait', 'reports') for event in events)


@pytest.mark.parametrize('failure', ['start', 'receipt', 'bind', 'write'])
def test_match_pump_failure_keeps_original_handles_and_error_for_caller_cleanup(tmp_path, monkeypatch, failure):
    pump, _runtime, _writer, _contexts, servers, events, execute = pump_fixture(tmp_path, monkeypatch, failure=failure)
    with pytest.raises(OSError, match='original'):
        asyncio.run(execute())
    assert servers and pump.server_history[0]['server'] is servers[0]
    assert pump.servers[0] is servers[0] and not servers[0].stopped
    assert not any(event[0] in ('ack', 'stop', 'wait', 'reports') for event in events)
    if failure in ('start', 'receipt'):
        assert pump.server_history[0]['runtime_evidence'] is None
    assert not pump._pending_http


@pytest.mark.parametrize('cleanup_failure', [False, True])
@pytest.mark.parametrize('failure_stage', ['preflight', 'pump'])
def test_collector_keeps_original_preflight_try_cleanup_order_aliases_and_loans(tmp_path, monkeypatch, cleanup_failure, failure_stage):
    import errno

    from gf_cli.rust_player_failure import failure_detail
    from gf_common.card_instance import ActionConfigV3, defense_v3_card_instance_contract
    from gf_common.group_pack import StorageSettings
    from gf_common.rust_player import deadline_bits
    from gf_training import rust_player_collection as module
    from gf_training.group_pack_resources import StorageBudget
    from gf_training.rust_player_matches import RustMatchPump
    events = []
    deadline = time.monotonic()+30
    budget = StorageBudget(StorageSettings(), deadline)
    primary = OSError('original '+failure_stage+' failure')
    runtime_error = OSError(errno.EIO, "private runtime")
    writer_error = ValueError("private writer")
    runtime_error.cleanup_owner = object()
    writer_error.cleanup_owner = object()
    snapshot = {"batch_games_ended": 2}

    def progress(facts):
        snapshot.update(facts)
        events.append("failure-progress")
        if cleanup_failure:
            raise KeyboardInterrupt

    class Runtime:
        diagnostics = None
        def recording_account(self): return object()
        def cancel(self, reason):
            assert snapshot["status"] == "failed"
            events.append('runtime-cancel')
            if cleanup_failure: raise runtime_error
    class Writer:
        def __init__(self, *args, **kwargs): events.append('writer-acquire')
        def _attach_writer_failure(self, error):
            error.rust_player_writer_failure = {"stage": "group-commit", "exception": "OSError", "errno": errno.ENOSPC}
        def cancel(self, reason):
            assert primary.rust_player_collection_failure == ('batch-000000', 0)
            events.append('writer-cancel')
            if cleanup_failure: raise writer_error
        def close(self):
            events.append('writer-close')
            if cleanup_failure: raise OSError('uncertain writer')
    class Evidence:
        def __init__(self, *args, **kwargs): events.append('evidence-acquire')
        def preflight(self):
            events.append('preflight')
            if failure_stage == 'preflight': raise primary
    class Server:
        stopped = False
        async def stop(self):
            events.append('server-stop')
            if cleanup_failure: raise OSError('uncertain server')
            self.stopped = True
    runtime = Runtime()
    pump = RustMatchPump(runtime)
    async def fail(*args, **kwargs):
        assert events[-1] == 'preflight'
        assert kwargs['evidence'] is not None
        events.append('pump')
        pump.servers[0] = Server()
        pump.server_history.append({'server': pump.servers[0], 'runtime_evidence': None})
        plan.linkage.clear()
        raise primary
    monkeypatch.setattr(pump, 'execute', fail)
    monkeypatch.setattr(module, 'RustPlayerStorage', Writer)
    monkeypatch.setattr(module, 'CardInstanceRuntimeEvidence', Evidence)
    monkeypatch.setattr(module, 'RecordingBudget', lambda *args: object())
    monkeypatch.setattr(module, 'RecordingArtifacts', lambda *args: object())
    async def inline(function, *args): return function(*args)
    monkeypatch.setattr(module.asyncio, 'to_thread', inline)
    # Failure-only receiver: cannot issue collection/Source/admission authority.
    collector = module.RustPlayerCollector.__new__(module.RustPlayerCollector)
    collector.runtime, collector._matches = runtime, pump
    collector._servers, collector.server_history = pump.servers, pump.server_history
    collector.writer_history, collector.current = [], None
    collector._source_control_charge = None
    collector.mode = None
    collector.settings, collector.cleanup_deadline = StorageSettings(), deadline+10
    collector.declaration = {'game_concurrency': 1, 'max_batch_size': 1, 'player_worker_threads': 1}
    collector.config = SimpleNamespace(storage=SimpleNamespace(db_root=str(tmp_path/'db')),
        server=SimpleNamespace(binary='binary', source_dir='source'),
        actions=ActionConfigV3(action_contract=defense_v3_card_instance_contract()),
        run=SimpleNamespace(max_decisions=10))
    collector.registry = SimpleNamespace(require=lambda: None, budget=budget, curriculum=None,
        state={'updates': 0, 'run_id': 'run'},
        current=SimpleNamespace(files={'inference.json': 'current'}),
        service=SimpleNamespace(bind_collection=lambda *args, **kwargs: None, sequence_enabled=False,
            device_account=None),
        admission=SimpleNamespace(observation={'deadlines': {'execution_bits': deadline_bits(deadline)}}))
    monkeypatch.setattr(collector, '_contexts', lambda plan: {})
    monkeypatch.setattr(collector, '_counters', dict)
    plan = SimpleNamespace(groups=(), bindings={}, linkage={'collection_generation': 0, 'batch_id': 'batch-000000'},
        output=tmp_path/'output', execution_deadline=deadline)
    try:
        with pytest.raises(OSError, match='original') as failed:
            asyncio.run(collector._collect_owned(plan, progress=progress))
        assert failed.value is primary
        if failure_stage == 'pump':
            assert failed.value.cleanup_owner is collector
            assert events == ['writer-acquire', 'evidence-acquire', 'preflight', 'pump', 'failure-progress',
                'runtime-cancel', 'writer-cancel', 'server-stop', 'writer-close']
            assert snapshot["phase"] == "collect" and snapshot["batch_games_ended"] == 2
            assert snapshot["failure_detail"]["batch_id"] == "batch-000000"
            assert snapshot["failure_detail"]["writer"] == {"stage": "group-commit", "exception": "OSError",
                                                            "errno": errno.ENOSPC}
            assert collector.server_history[0]['server'] is collector._servers[0]
            if cleanup_failure:
                assert len(primary.__notes__) == 2
                assert primary.rust_player_runtime_cancel_error is runtime_error
                assert primary.rust_player_writer_cancel_error is writer_error
                detail = failure_detail(primary)
                assert detail["failed_cleanup"] == [
                    {"action": "runtime-cancel", "exception": "OSError", "errno": errno.EIO},
                    {"action": "writer-cancel", "exception": "ValueError"},
                ]
                assert "private" not in str(detail)
        else:
            assert events == ['writer-acquire', 'evidence-acquire', 'preflight']
            assert not hasattr(primary, 'cleanup_owner') and not collector._servers
        assert collector._servers is pump.servers and collector.server_history is pump.server_history
        charge = collector._source_control_charge
        assert not charge.closed and budget.used == charge.size > 0
    finally:
        if collector._source_control_charge is not None:
            collector._source_control_charge.close()
    assert budget.used == 0
