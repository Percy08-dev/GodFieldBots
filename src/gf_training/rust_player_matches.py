"""Concrete managed Rust match execution; no registry or publication authority."""
from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from gf_common.card_instance import GROUPED_GENERATOR_V7
from gf_common.domain import (
    ContractError,
    EpisodeGroup,
    Json,
    clone,
    digest,
    group_health_failures,
    integer,
)
from gf_common.hpo_progress import ProgressCallback, observe
from gf_simulator_client.card_instance_runtime import CardInstanceRuntimeEvidence
from gf_simulator_client.http import seed_fingerprint
from gf_simulator_client.http_diagnostics import HttpFacts, HttpPairCapture
from gf_simulator_client.process import ManagedServer
from gf_simulator_client.rust_player import RustPlayerRuntime
from gf_simulator_client.shared_testserver import seed_plan, validate_shared_slot
from gf_training.group_pack_resources import remaining
from gf_training.rust_player_storage import EpisodeEncodingContext, RustPlayerStorage

if TYPE_CHECKING:
    from gf_common.hpo_storage import HPODiagnosticsConfig


@dataclass(frozen=True)
class RustMatchResult:
    """Existing execution facts by reference; not capture/Source/role authority."""
    accepted: list[Json]
    bound_contexts: dict[int, str]
    completed_groups: dict[int, Json]
    receipts: dict[int, Json]
    keys: list[tuple[str, str, str]]
    reports: list[Json]
    total: int


def uses_prejoin(*, shared: bool, generator: str, games: int, game_concurrency: int,
                 native_journal: bool, actor_owned_journal: bool, resident_waves: bool,
                 evaluation: bool = False) -> bool:
    return (not resident_waves and not evaluation and shared and 0 < games <= game_concurrency
            and native_journal and actor_owned_journal and generator == GROUPED_GENERATOR_V7)


def _shared_health_error(message: str, *, stopped: bool, health: Json, diagnostic: Json | None) -> ContractError:
    error = ContractError(message)
    with suppress(BaseException):
        from gf_common.rust_player_failure import attach_failure_observations

        observations: Json = {"simulator": {
            "stopped": stopped, "exit_code": health.get("exit_code"), "shutdown": health.get("shutdown"),
            "log_error": bool(health.get("log_error")), "reap_failure": bool(health.get("reap_failure")),
            "budget_overrun": bool(health.get("budget_overrun_seconds")),
        }}
        if diagnostic is not None:
            observations["http"] = {key: diagnostic.get(key) for key in (
                "status", "observed_responses", "observed_error_responses", "transport_errors",
                "logged_responses", "logged_error_responses", "raw_bytes", "archive_bytes",
            )}
            observations["http"]["capture_error"] = "capture_error" in diagnostic
        attach_failure_observations(error, observations)
    return error

class RustMatchPump:
    """Retain original server handles/history beside one borrowed runtime."""

    def __init__(self, runtime: RustPlayerRuntime) -> None:
        self.runtime = runtime
        self.servers: dict[int, ManagedServer] = {}
        self.server_history: list[Json] = []
        self._pending_http: dict[ManagedServer, tuple[HttpFacts, Json]] = {}

    async def settle_http(self, server: ManagedServer, *, deadline: float, abnormal: bool) -> Json | None:
        pair = self._pending_http.get(server)
        if pair is None:
            return None
        facts, history = pair
        info = await server.settle_http(deadline=deadline, abnormal=abnormal, **vars(facts))
        history["http_diagnostics"] = info
        if info["status"] not in ("stop_unconfirmed", "settlement_unconfirmed"):
            del self._pending_http[server]
        return info

    async def execute(self, groups: tuple[EpisodeGroup, ...], contexts: dict[str, Json],
                      writer: RustPlayerStorage, *, server: Any, actions: Any,
                      max_decisions: int, output: Path, execution_deadline: float,
                      cleanup_deadline: float, game_concurrency: int, run_id: str,
                      batch_id: str, evidence: CardInstanceRuntimeEvidence,
                      http_diagnostics: HPODiagnosticsConfig | None = None,
                      operation_id: str | None = None,
                      progress: ProgressCallback | None = None,
                      player_worker_threads: int = 1,
                      resident_waves: tuple[tuple[int, ...], ...] = (),
                      bind_wave: Callable[[tuple[int, ...]], None] | None = None,
                      retire_before_join: Callable[[], None] | None = None) -> RustMatchResult:
        """Caller already preflighted; errors return through its original cleanup."""
        accepted: list[Json] = []
        bound_contexts: dict[int, str] = {}
        completed_groups: dict[int, Json] = {}
        current_specs: dict[str, Json] = {}
        positions: dict[int, int] = {}
        receipts: dict[int, Json] = {}
        startups: dict[int, Json] = {}
        terminal_http: dict[str, tuple[int, int, int, bool]] = {}
        shared_terminal_games: dict[str, str] = {}
        abnormal_pairs: set[int] = set()
        total = sum(len(group.episodes) for group in groups)
        shared_limit = getattr(server, "shared_max_active_games", None)
        shared = shared_limit is not None
        if shared and not total:
            raise ContractError("Shared TestServer needs an original episode plan")
        full_wave = 0 < total <= game_concurrency
        prebind_all = shared or full_wave
        actions_spec = asdict(actions)
        rules_specs: dict[int, Json] = {}
        native_journal = writer._rollout is not None
        if native_journal and not prebind_all:
            raise ContractError("native Journal reader requires prebound full cohort")
        evaluation = writer.evaluation
        if evaluation and (not shared or any(len(group.episodes) != 2 for group in groups)):
            raise ContractError("native evaluation requires whole pairs on one shared TestServer")
        prejoin = uses_prejoin(shared=shared, generator=actions_spec.get("generator", ""), games=total,
            game_concurrency=game_concurrency, native_journal=native_journal,
            actor_owned_journal=writer._actor_owned_journal, resident_waves=bool(resident_waves), evaluation=evaluation)
        if retire_before_join is not None and not prejoin:
            raise ContractError("pending parent retirement requires the original prejoin cohort")
        parallel_start = native_journal and player_worker_threads > 1
        next_group = 0
        drain_error: BaseException | None = None

        def cancel_owner(cancel: Callable[[str], None], error: BaseException) -> None:
            try:
                cancel('match journal drain failed')
            except BaseException as cleanup:  # noqa: BLE001 - preserve the first failure.
                error.add_note('Journal cancellation failed: ' + type(cleanup).__name__)

        def check_drain() -> None:
            if drain_error is not None:
                raise drain_error from None

        def start_games(specs: list[dict[str, Any]]) -> None:
            check_drain()
            try:
                if evaluation:
                    self.runtime.start(specs, evaluation_pairs=True)
                elif resident_waves and writer._actor_owned_journal:
                    self.runtime.start(specs, curriculum_wave=True)
                else:
                    self.runtime.start(specs)
            except Exception:
                # Native admission may have observed cancellation first.
                check_drain()
                raise

        def register_group(index: int) -> tuple[ManagedServer, Json]:
            group = groups[index]
            scope = "shared-server" if shared else group.episodes[0].pair_id
            count = total if shared else len(group.episodes)
            capture = (None if http_diagnostics is None else HttpPairCapture.configured(
                http_diagnostics, operation_id=operation_id or run_id, collection_id=batch_id,
                pair_id=scope, episode_count=count))
            shared_options = {}
            if shared:
                capacity = min(integer(shared_limit, 1), total)
                if min(game_concurrency, total) > capacity:
                    raise ContractError("Native game concurrency exceeds Shared TestServer capacity")
                shared_options = {
                    "shared_plan": seed_plan(((ep.episode_id, pair.seed)
                                              for pair in groups for ep in pair.episodes), capacity),
                    "shared_max_active_games": capacity,
                    "shared_tokio_workers": server.shared_tokio_workers,
                }
            managed = ManagedServer(server.binary, server.config, None if shared else group.seed,
                count, output / 'servers' / ('shared-server' if shared else group.episodes[0].episode_id),
                startup_seconds=min(server.startup_seconds, remaining(execution_deadline)),
                shutdown_seconds=server.shutdown_seconds, cleanup_deadline=cleanup_deadline,
                strict_cleanup_deadline=True,
                http_capture=capture, **shared_options)
            self.servers[index] = managed
            history: Json = {'server': managed, 'runtime_evidence': None}
            self.server_history.append(history)
            if capture is not None:
                self._pending_http[managed] = (HttpFacts(), history)
            return managed, history

        async def start_server(index: int, managed: ManagedServer, history: Json) -> None:
            startup = await managed.start()
            process = managed.process

            def retain_receipt(receipt: Json) -> None:
                history['runtime_evidence'] = receipt
                startups[index], receipts[index], positions[index] = startup, receipt, 0

            if not parallel_start:
                retain_receipt(evidence.verify_executed(process))
                return

            original = evidence.prepare_executed_read(process, deadline=execution_deadline)
            read = asyncio.create_task(asyncio.to_thread(original.read))
            try:
                receipt = await asyncio.shield(read)
            except asyncio.CancelledError as primary:
                # Do not hand this live server to cleanup while its original
                # executable is still being read.
                while not read.done():
                    try:
                        await asyncio.shield(read)
                    except asyncio.CancelledError:
                        continue
                    except BaseException:  # noqa: BLE001 - retrieve the completed result below.
                        break
                try:
                    receipt = read.result()
                    evidence.confirm_executed_read(managed.process, original)
                except BaseException as failure:  # noqa: BLE001 - preserve the original cancellation.
                    primary.add_note("executed receipt not retained: " + type(failure).__name__)
                else:
                    retain_receipt(receipt)
                raise
            evidence.confirm_executed_read(managed.process, original)
            retain_receipt(receipt)

        def group_contexts(index: int) -> tuple[EpisodeEncodingContext, ...]:
            return tuple(EpisodeEncodingContext(**contexts[episode.episode_id],
                runtime_evidence=receipts[index]) for episode in groups[index].episodes)

        def bind_specs(index: int, real_contexts: tuple[EpisodeEncodingContext, ...]) -> None:
            group = groups[index]
            startup, receipt = startups[index], receipts[index]
            managed = self.servers[0 if shared else index]
            bound_contexts[index] = digest([context.wire() for context in real_contexts])
            info = startup['shared_test_server_info' if shared else 'test_server_info']
            fingerprint = seed_fingerprint(group.seed) if shared else info['seed_fingerprint']
            for episode in group.episodes:
                value = contexts[episode.episode_id]
                rules = value['rules']
                if id(rules) not in rules_specs:
                    rules_specs[id(rules)] = asdict(rules)
                native_server = {'base_url': startup['base_url'], 'expected_fingerprint': fingerprint,
                    'expected_effective': managed.expected, 'startup_info': info,
                    'request_seconds': server.request_seconds}
                if shared:
                    native_server['shared'] = {'slot_id': episode.episode_id,
                        'token_path': str(managed.shared_token_path)}
                current_specs[episode.episode_id] = {'episode': episode.episode_id, 'run': value['run_id'],
                    'trial': value['trial'], 'actions': actions_spec,
                    'rules': rules_specs[id(rules)], 'numeric_costs': value['numeric_costs'],
                    'policies': [policy.native for policy in value['policies']],
                    'max_decisions': max_decisions, 'deadline': execution_deadline,
                    'cleanup_deadline': cleanup_deadline, 'runtime_evidence': receipt, 'server': native_server}
                for key in ('learner_viewer', 'learner_viewers', 'native_training'):
                    if key in value:
                        current_specs[episode.episode_id][key] = value[key]
            if not prebind_all:
                start_games([current_specs[group.episodes[0].episode_id]])

        async def bind_group(index: int) -> None:
            actual = group_contexts(index)
            await asyncio.to_thread(writer.bind_contexts, actual)
            bind_specs(index, actual)

        async def admit_group(index: int) -> None:
            managed, history = register_group(index)
            await start_server(index, managed, history)
            await bind_group(index)

        initial_groups = min(len(groups), game_concurrency)
        if shared:
            managed, history = register_group(0)
            await start_server(0, managed, history)
            pending_http = self._pending_http.get(managed)
            await managed.attest_shared(startups[0], deadline=execution_deadline,
                request_seconds=server.request_seconds, facts=None if pending_http is None else pending_http[0])
            for index in range(len(groups)):
                startups[index], receipts[index], positions[index] = startups[0], receipts[0], 0
            cohort_contexts = tuple(group_contexts(index) for index in range(len(groups)))
            all_contexts = tuple(context for pair in cohort_contexts for context in pair)
            if prejoin:
                retained: list[asyncio.Task[None]] = []
                try:
                    for index, actual in enumerate(cohort_contexts):
                        bind_specs(index, actual)
                    specs = [current_specs[episode.episode_id] for group in groups for episode in group.episodes]
                    launch = asyncio.create_task(asyncio.to_thread(self.runtime.start, specs, prejoin=True))
                    retained.append(launch)
                    await asyncio.shield(launch)
                    if retire_before_join is not None:
                        # The run lock and original retirement writer belong to this thread.
                        retire_before_join()
                    # Native actors can now run through post-Create attest
                    # while the writer binds their Journal cohort.
                    binding = asyncio.create_task(asyncio.to_thread(writer.bind_contexts, all_contexts, shared=True))
                    retained.append(binding)
                    await asyncio.shield(binding)
                    writer._finish_rollout_registration()
                    if retire_before_join is not None:
                        await asyncio.sleep(0)
                        remaining(execution_deadline)
                    self.runtime.activate_prejoin()
                except BaseException as primary:
                    cancel_owner(self.runtime.cancel, primary)
                    cancel_owner(writer.cancel, primary)
                    # asyncio cancellation does not retire the original
                    # to_thread calls. Wait before server/writer teardown.
                    async def settle(task: asyncio.Task[None], error: BaseException) -> None:
                        while not task.done():
                            try:
                                await asyncio.shield(task)
                            except asyncio.CancelledError:
                                continue
                            except BaseException:  # noqa: BLE001 - inspect the settled result below.
                                break
                        try:
                            task.result()
                        except BaseException as secondary:  # noqa: BLE001 - keep the primary failure.
                            if secondary is not error:
                                error.add_note("prejoin worker settled with " + type(secondary).__name__)

                    for task in retained:
                        await settle(task, primary)
                    # Known game IDs are reclaimed by the actors. If this
                    # wait fails, the caller attempts shared shutdown within
                    # the original remaining budget.
                    actors = asyncio.create_task(asyncio.to_thread(self.runtime.wait, cleanup_deadline))
                    await settle(actors, primary)
                    raise
            else:
                await asyncio.to_thread(writer.bind_contexts, all_contexts, shared=True,
                                        **({"curriculum_waves": True} if resident_waves else {}))
                for index, actual in enumerate(cohort_contexts):
                    bind_specs(index, actual)
        elif parallel_start:
            for offset in range(0, initial_groups, player_worker_threads):
                cohort = range(offset, min(offset + player_worker_threads, initial_groups))
                owners = [(index, *register_group(index)) for index in cohort]
                try:
                    async with asyncio.TaskGroup() as startup_tasks:
                        for index, managed, history in owners:
                            startup_tasks.create_task(start_server(index, managed, history))
                except ExceptionGroup as failure:
                    if len(failure.exceptions) == 1 and not isinstance(failure.exceptions[0], BaseExceptionGroup):
                        original = failure.exceptions[0]
                        raise original from original.__cause__
                    raise
            # Every startup has settled. Bind the original contexts in plan
            # order before the single native admission of the whole wave.
            for index in range(initial_groups):
                await bind_group(index)
            next_group = initial_groups
        elif not resident_waves or prebind_all:
            while next_group < initial_groups:
                await admit_group(next_group)
                next_group += 1

        remaining_wave_groups: Iterator[int] = iter(())

        async def launch_wave(indices: tuple[int, ...]) -> list[tuple[str, str, str]]:
            nonlocal remaining_wave_groups
            assert bind_wave is not None
            bind_wave(indices)
            if prebind_all:
                start_games([current_specs[ep.episode_id] for index in indices for ep in groups[index].episodes])
            else:
                initial = min(game_concurrency, len(indices))
                remaining_wave_groups = iter(indices[initial:])
                for index in indices[:initial]:
                    await admit_group(index)
            return [(run_id, batch_id, ep.episode_id) for index in indices for ep in groups[index].episodes]

        waves = iter(resident_waves)
        wave_keys: list[tuple[str, str, str]] = []
        if resident_waves:
            writer._finish_rollout_registration()
            wave_keys = await launch_wave(next(waves))
        elif prebind_all and not prejoin:
            # Native admission owns the game-concurrency semaphore, including
            # when a Shared TestServer plan has more slots than concurrent games.
            writer._finish_rollout_registration()
            start_games([current_specs[episode.episode_id] for group in groups for episode in group.episodes])
        episode_group = {episode.episode_id: index for index, group in enumerate(groups) for episode in group.episodes}
        loop = asyncio.get_running_loop()
        terminal_ready = asyncio.Event()
        actor_journal = False

        def drain_storage() -> None:
            nonlocal drain_error, actor_journal
            terminal_count = 0
            rollout = None
            deferred_releases: list[tuple[tuple[str, str, str], str]] = []
            try:
                rollout = writer._begin_rollout_read()
                actor_journal = rollout is not None and rollout.actor_owned()
                defer_release = not resident_waves and not evaluation and rollout is not None and full_wave
                while terminal_count < total:
                    if rollout is None:
                        bundle, packet = self.runtime.next_storage(execution_deadline), None
                    else:
                        packet = rollout.next_terminal(execution_deadline)
                        accepted.extend(json.loads(packet.prior_receipts()))
                        bundle = packet.bundle()
                    row = {'id': bundle.id, 'kind': bundle.kind, 'episode': bundle.episode,
                        'game': bundle.game, 'transport_sha256': bundle.transport_sha256, 'bytes': bundle.reserved_bytes}
                    if packet is None:
                        writer.accept(bundle)
                    else:
                        writer.accept_rollout(bundle, packet)
                    if defer_release or resident_waves and row["kind"] == "terminal":
                        owner = self.runtime._storage_ack_defer_release(bundle)
                        if owner is not None and resident_waves:
                            self.runtime._settle_deferred_storage_releases([owner], execution_deadline)
                        elif owner is not None:
                            deferred_releases.append(owner)
                    else:
                        self.runtime.storage_ack(bundle)
                    if http_diagnostics is not None and row['kind'] == 'terminal':
                        facts = bundle._http_diagnostics()
                        if facts is None:
                            raise ContractError('Rust terminal bundle is missing its HTTP diagnostic facts')
                        terminal_http[row['episode']] = facts
                    # One producer appends completed metadata. The event-loop cursor
                    # only reads this prefix and never owns a native bundle.
                    accepted.append(row)
                    del bundle, packet
                    if row['kind'] == 'terminal':
                        terminal_count += 1
                        loop.call_soon_threadsafe(terminal_ready.set)
                if defer_release:
                    self.runtime._settle_deferred_storage_releases(
                        deferred_releases, execution_deadline,
                    )
            except BaseException as error:
                # Publish the cause and stop native admission even if the event loop
                # has not yet delivered the executor future's completion callback.
                drain_error = error
                cancel_owner(self.runtime.cancel, error)
                if rollout is not None:
                    cancel_owner(lambda _: writer._finish_rollout_read(failed=True), error)
                raise
            if rollout is not None:
                writer._finish_rollout_read(failed=False)

        drain = loop.run_in_executor(None, drain_storage)
        drain.add_done_callback(lambda _: terminal_ready.set())
        terminal_count = cursor = 0
        wave_end = len(wave_keys)
        try:
            while terminal_count < total:
                terminal_ready.clear()
                check_drain()
                while cursor < len(accepted):
                    row = accepted[cursor]
                    cursor += 1
                    if row['kind'] == 'terminal':
                        break
                else:
                    await terminal_ready.wait()
                    continue
                terminal_count += 1
                if progress is not None:
                    # Terminal receipts include abnormal closures. Storage ACK
                    # precedes the event-loop observation, not durable sealing.
                    observe(progress, {'batch_games_ended': terminal_count})
                index = episode_group[row['episode']]
                positions[index] += 1
                group = groups[index]
                managed = self.servers[0 if shared else index]
                if http_diagnostics is not None:
                    responses, errors, network, abnormal = terminal_http.pop(row["episode"])
                    facts, _ = self._pending_http[managed]
                    facts.responses += responses
                    facts.error_responses += errors
                    facts.transport_errors += network
                    if abnormal:
                        abnormal_pairs.add(index)
                if shared:
                    shared_terminal_games[row["episode"]] = row["game"]
                    if evaluation and progress is not None and positions[index] == len(group.episodes):
                        archived = sum(value == 2 for value in positions.values()) * 2
                        observe(progress, {"transient_games": archived})
                elif positions[index] == len(group.episodes):
                    health = await managed.stop()
                    completed_groups[index] = {'runtime_evidence': receipts[index],
                        'startup': startups[index], 'expected_effective': managed.expected, 'process': clone(health)}
                    diagnostic = await self.settle_http(managed, deadline=cleanup_deadline,
                                                        abnormal=index in abnormal_pairs)
                    if diagnostic is not None:
                        completed_groups[index]["http_diagnostics"] = diagnostic
                    if resident_waves:
                        check_drain()
                        pending_group = next(remaining_wave_groups, None)
                        if pending_group is not None:
                            await admit_group(pending_group)
                    elif next_group < len(groups):
                        check_drain()
                        await admit_group(next_group)
                        next_group += 1
                elif not full_wave:
                    start_games([current_specs[group.episodes[positions[index]].episode_id]])
                if resident_waves and terminal_count == wave_end:
                    await asyncio.to_thread(self.runtime.wait, execution_deadline)
                    wave_reports = self.runtime.completed_reports(wave_keys)
                    if (len(wave_reports) != len(wave_keys)
                            or any(row["report"]["end_kind"] != "natural"
                                   or not row["report"]["storage_accepted"]
                                   or not row["report"]["inference_released"]
                                   or row["report"]["cleanup_errors"] or row["report"]["error"]
                                   for row in wave_reports)):
                        raise ContractError("original RAM-backed game wave failed before retirement")
                    if terminal_count < total:
                        wave_keys = await launch_wave(next(waves))
                        wave_end += len(wave_keys)
            await asyncio.shield(drain)
        except BaseException as error:
            for cancel in (self.runtime.cancel, writer.cancel):
                cancel_owner(cancel, error)
            # The caller owns final cleanup. Keep the original reader alive
            # until it has actually unwound, including on a second cancellation.
            while not drain.done():
                try:
                    await asyncio.shield(drain)
                except asyncio.CancelledError:
                    continue
                except BaseException:  # noqa: BLE001 - retrieve the completed outcome below.
                    break
            try:
                drain.result()
            except BaseException as cleanup:  # noqa: BLE001 - preserve the first failure.
                if cleanup is not error:
                    error.add_note('Journal drain exit: ' + type(cleanup).__name__)
            raise
        await asyncio.to_thread(self.runtime.wait, execution_deadline)
        keys = [(run_id, batch_id, episode.episode_id) for group in groups for episode in group.episodes]
        reports = self.runtime.completed_reports(keys)
        if shared:
            managed = self.servers[0]
            health = clone(await managed.stop())
            diagnostic = await self.settle_http(managed, deadline=cleanup_deadline, abnormal=bool(abnormal_pairs))
            if not managed.stopped or group_health_failures({"process": health}):
                raise _shared_health_error("Shared TestServer did not confirm graceful shutdown and durable storage",
                    stopped=managed.stopped, health=health, diagnostic=diagnostic)
            if (diagnostic is not None
                    and (diagnostic["status"] not in ("archived", "discarded") or "capture_error" in diagnostic)):
                raise _shared_health_error("Shared TestServer HTTP diagnostic custody is incomplete",
                    stopped=managed.stopped, health=health, diagnostic=diagnostic)
            observed = iter(reports)
            games = set()
            for index, group in enumerate(groups):
                slots = []
                for episode in group.episodes:
                    reported = next(observed, None)
                    if reported is None or reported.get("episode") != episode.episode_id:
                        raise ContractError("Shared TestServer report differs from planned slot order")
                    report = reported["report"]
                    game_id = report["game"]
                    if shared_terminal_games[episode.episode_id] != game_id:
                        raise ContractError("Shared TestServer report differs from accepted terminal GameId")
                    slots.append(validate_shared_slot(report.get("shared_slot"), slot_id=episode.episode_id,
                                                      game_id=game_id))
                    if game_id in games:
                        raise ContractError("Shared TestServer slots reused one GameId")
                    games.add(game_id)
                completed_groups[index] = {'runtime_evidence': receipts[index], 'startup': startups[index],
                    'expected_effective': managed.expected, 'process': health, 'shared_slots': slots}
                if diagnostic is not None:
                    completed_groups[index]['http_diagnostics'] = diagnostic
            if next(observed, None) is not None:
                raise ContractError("unexpected Shared TestServer report")
        if actor_journal:
            # Each terminal returns the receipts for its own game. The progress
            # reader has consumed the append-only stream before this audit sort.
            accepted.sort(key=lambda row: row['id'])
        return RustMatchResult(accepted, bound_contexts, completed_groups, receipts, keys, reports, total)
