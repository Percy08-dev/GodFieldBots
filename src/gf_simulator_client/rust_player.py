"""Owned Rust game runtime. Python owns processes, immutable inference and writer custody."""

from __future__ import annotations

import json
import threading
import time
from typing import Any, NamedTuple

import gf_native

from gf_common.domain import ContractError, canonical
from gf_common.rust_player import (
    BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE,
    LEARNED_POLICY_KINDS,
    SEQUENCE_MODEL_KINDS,
)
from gf_simulator_client._rust_player_replies import InferenceReplyWorker

_INFERENCE_WAIT_DEADLINE = 10_000_000_000.0
_GameRoute = tuple[str, str, str]


def _batch_routes(batch: dict[str, Any]) -> list[_GameRoute]:
    routes = []
    for row in batch["rows"]:
        identity = json.loads(row["identity"])
        routes.append((identity["run"], identity["trial"], identity["game"]))
    return routes


class _DeferredReply(NamedTuple):
    pending: Any
    routes: list[_GameRoute]
    rows: int


class _InferencePrefetch:
    """Transfer at most one Native export ahead of the single scorer."""

    def __init__(self, runtime: RustPlayerRuntime) -> None:
        self._runtime = runtime
        self._dispatcher = runtime.dispatcher
        self._changed = threading.Condition()
        self._slot: dict[str, Any] | None = None
        self._stopping = False
        self._done = False
        self._thread = threading.Thread(target=self._export, name="gf-player-inference-export")

    def start(self) -> None:
        self._thread.start()

    def _export(self) -> None:
        try:
            while True:
                with self._changed:
                    while self._slot is not None and not self._stopping:
                        self._changed.wait()
                    if self._stopping:
                        return
                # Only this worker may fill the slot. An export in progress
                # already owns it, even before publishing the Python object.
                self._runtime.service.calls["next_batch"] += 1
                work = self._dispatcher.next_prefetch_work(_INFERENCE_WAIT_DEADLINE)
                self._runtime.service.stage_gpu_prefetch(work)
                with self._changed:
                    if self._stopping:
                        return
                    self._slot = work
                    del work
                    self._changed.notify_all()
        except BaseException as exc:  # noqa: BLE001 - Every unexpected worker exit cancels Native.
            if not (self._runtime._closing.is_set() and isinstance(exc, RuntimeError)
                    and str(exc) == "native preparation ownership is closed"):
                self._runtime._fail_inference(exc)
        finally:
            with self._changed:
                self._done = True
                self._changed.notify_all()

    def take(self) -> dict[str, Any] | None:
        with self._changed:
            demand = self._slot is None and not self._done
            if demand:
                self._dispatcher.set_prefetch_demand(True)
                while self._slot is None and not self._done:
                    self._changed.wait()
            if self._done:
                return None
            # Stop partial eligibility before the exporter can reuse its slot.
            if demand:
                self._dispatcher.set_prefetch_demand(False)
            work, self._slot = self._slot, None
            self._changed.notify_all()
            return work

    def try_take_gpu_ready(
        self, excluding: list[_GameRoute]
    ) -> tuple[dict[str, Any], list[_GameRoute]] | None:
        with self._changed:
            work = self._slot
            if self._done or work is None or "retirement" in work:
                return None
            staged = work.get("_staged_inputs")
            if staged is None or not staged.ready():
                return None
            routes = _batch_routes(work)
            if not set(excluding).isdisjoint(routes):
                return None
            self._slot = None
            self._changed.notify_all()
            return work, routes

    def join(self) -> None:
        with self._changed:
            self._stopping = True
            self._changed.notify_all()
        if self._thread.ident is not None:
            self._thread.join()
        self._slot = None


class RustPlayerRuntime:
    """Explicit online owner; storage acceptance is never a persistence receipt.

    The writer must keep each StorageBundle (or its read-only view) through its
    actual last use. storage_ack transfers that same reservation; it only lets
    the actor progress. No writer or archive-success substitute is installed.
    """

    _reply_worker_started = False

    def __init__(self, config: dict[str, Any], *, service: Any = None) -> None:
        from gf_simulator_client.performance_diagnostics import host_diagnostics
        self.diagnostics = host_diagnostics()
        self._measurement_scope: dict[str, Any] | None = None
        self._measurement_stages: dict[str, float] | None = None
        self._performance_wait_started: float | None = None
        self._profile_status: Any = None
        self._profile_reported = False
        if service is not None:
            from gf_models.rust_player import RustPlayerInference

            if (
                type(service) is not RustPlayerInference
                or service.runtime != config["runtime_identity"]
            ):
                raise ContractError("runtime requires same immutable inference service identity")

        self._sequence = service is not None and service.sequence_enabled
        self._parallel_window = (self._sequence
            and service.inference_recipe == BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE)
        if config.get("parallel_window_inference") and not self._parallel_window:
            raise ContractError("finite-window dispatcher requires its actual Model5 service")
        if self._sequence:
            config = config | {"sequence_inference": True}
            if self._parallel_window:
                config["parallel_window_inference"] = True
        elif config.get("sequence_inference") or config.get("parallel_window_inference"):
            raise ContractError("sequence dispatcher requires its actual sequence service")
        self._native = gf_native.PlayerRuntime(canonical(config).encode())
        self.dispatcher = self._native.dispatcher
        self.service = service
        self._holds: dict[tuple[str, str, str], list[str]] = {}
        self._active_routes: dict[tuple[str, str, str], int] = {}
        self._game_admission_attempts: set[tuple[str, str, str]] = set()
        self._admission_attempt_lock = threading.Lock()
        self._pending_prejoin_keys: tuple[tuple[str, str, str], ...] | None = None
        self._settled = threading.Condition()
        self._service_thread: threading.Thread | None = None
        self._prefetch_worker_started = False
        self._service_error: str | None = None
        self._closing = threading.Event()
        self._native_joined = False
        self._joined = False
        self._joining = False
        self._quiesced = False
        self._report: dict[str, Any] | None = None
        self._join_error: str | None = None
        self._lock = threading.RLock()
        self._join_done = threading.Condition(self._lock)
        if self._use_prefetch():
            self.service.enable_gpu_prefetch()
        if self.diagnostics is not None:
            self.measurement_begin(self.diagnostics.current_scope or self.diagnostics.scope(phase='startup'))

    def _stage_snapshot(self) -> dict[str, float]:
        if self.service is None:
            return {}
        stages = dict(self.service.timings)
        if self._performance_wait_started is not None:
            stages['native_wait'] += time.perf_counter() - self._performance_wait_started
        return stages

    def measurement_begin(self, scope: dict[str, Any]) -> None:
        if self.diagnostics is None:
            return
        if self._measurement_scope is not None:
            self.measurement_end()
        try:
            with self._settled:
                if self._active_routes or self._holds:
                    raise ValueError('measurement overlaps unsettled actual inference')
                self._native.measurement_begin(canonical(scope).encode())
                self._measurement_scope = dict(scope)
                self._measurement_sealed_ns: int | None = None
                self._measurement_stages = self._stage_snapshot() if self.service is not None else None
                if self.service is not None and scope['phase'] == 'collection':
                    self.service.begin_collection_metrics()
                if self.diagnostics.profile_recipe == 'forward-window-v1' and self._profile_status is None and self.service is not None:
                    from gf_simulator_client.performance_profile import (
                        ForwardProfile,
                        ProfileStatus,
                    )
                    self._profile_status = ProfileStatus.local()
                    self.service.performance_callback = ForwardProfile(self.diagnostics.directory,
                        self.diagnostics.observation_id, self._profile_status, role='native-inference')
                if self._profile_status is not None and scope['phase'] == 'collection':
                    self._profile_status.begin(scope)
        except Exception as error:  # noqa: BLE001 - diagnostic failure is never policy/Source authority.
            self.diagnostics.error('native_measurement_begin:' + type(error).__name__)

    def note_collection_seal(self) -> None:
        if self._measurement_scope is not None and self._measurement_scope['phase'] == 'collection':
            self._measurement_sealed_ns = time.monotonic_ns()

    def measurement_end(self, *, complete: bool = True) -> None:
        if self.diagnostics is None or self._measurement_scope is None:
            return
        try:
            # Logical END is independent of fallible native snapshots/decoding/publication.
            if self._profile_status is not None and self._measurement_scope['phase'] == 'collection':
                self._profile_status.end()
            with self._settled:
                if complete and (self._active_routes or self._holds):
                    raise ValueError('measurement overlaps unsettled actual inference')
                inference = (self.service.end_collection_metrics()
                    if self.service is not None and self._measurement_scope['phase'] == 'collection' else None)
                data = json.loads(self._native.measurement_end(canonical(self._measurement_scope).encode(), complete))
                if self._measurement_sealed_ns is not None:
                    data['collection_sealed_ns'] = self._measurement_sealed_ns
                self.diagnostics.metrics(data, role='native-runtime')
                if self._measurement_stages is not None:
                    from gf_common.performance_metrics import PhaseMetrics
                    stages = self._stage_snapshot()
                    stage_metrics = PhaseMetrics(scope=self._measurement_scope,
                        start_ns=data['start_monotonic_ns'], counters=(), histograms=())
                    for name, start in self._measurement_stages.items():
                        seconds = stages[name] - start
                        if seconds < 0:
                            stage_metrics.error('invalid_stage_interval:' + name)
                        else:
                            stage_metrics.stages[name] = {'method': 'synchronized-host-wall-v1', 'seconds': seconds}
                    metrics = stage_metrics.snapshot(end_ns=data['end_monotonic_ns'], complete=complete)
                    if inference is not None:
                        metrics['native_inference'] = inference
                    self.diagnostics.metrics(metrics, role='native-inference')
                if (self._profile_status is not None and self._measurement_scope['phase'] == 'collection'
                        and not self._profile_reported):
                    import torch

                    from gf_simulator_client.performance_profile import missing_profile_result
                    result = self._profile_status.read()['result']
                    if result is None:
                        result = missing_profile_result(observation_id=self.diagnostics.observation_id,
                            owner=self.diagnostics.owner | {'role': 'native-inference'}, clock=self.diagnostics.clock,
                            scope=self._measurement_scope, boundary='native-post-row-forward', torch_version=torch.__version__)
                    self.diagnostics.write(result)
                    self._profile_reported = True
        except Exception as error:  # noqa: BLE001 - diagnostic failure is never policy/Source authority.
            self.diagnostics.error('native_measurement_end:' + type(error).__name__)
        finally:
            self._measurement_scope = self._measurement_stages = None

    def _use_prefetch(self) -> bool:
        if not self._parallel_window:
            return False
        device: str = self.service.device
        if device != "cuda" and not device.startswith("cuda:"):
            return False
        supported = getattr(self.dispatcher, "prefetch_supported", None)
        return supported is not None and bool(supported())

    def _use_reply_overlap(self) -> bool:
        return bool(getattr(self.service, "gpu_reply_overlap_enabled", False))

    def _fail_inference(self, exc: BaseException) -> None:
        # Keep traceback ownership with the original thread and mark the
        # failure before any waiter can release a checkpoint on route zero.
        with self._settled:
            if self._service_error is not None:
                return
            self._service_error = f"{type(exc).__name__}: {exc}"
            self.service.calls["failures"] += 1
        if self._sequence:
            self._native.cancel_inference("inference service failed")
        else:
            self.dispatcher.cancel("native inference service failed")
            self._native.cancel("inference service failed")

    def _next_inference_work(self, prefetch: _InferencePrefetch | None) -> dict[str, Any] | None:
        at = time.perf_counter()
        if self.diagnostics is not None:
            with self._settled:
                self._performance_wait_started = at
        try:
            if prefetch is not None:
                return prefetch.take()
            self.service.calls["next_batch"] += 1
            return (self.dispatcher.next_work(_INFERENCE_WAIT_DEADLINE) if self._sequence
                    else self.dispatcher.next_batch(_INFERENCE_WAIT_DEADLINE))
        finally:
            if self.diagnostics is None:
                self.service.timings["native_wait"] += time.perf_counter() - at
            else:
                with self._settled:
                    self.service.timings["native_wait"] += time.perf_counter() - at
                    self._performance_wait_started = None

    def _release_inference_routes(self, routes: list[_GameRoute]) -> None:
        with self._settled:
            for route in routes:
                count = self._active_routes[route] - 1
                if count:
                    self._active_routes[route] = count
                else:
                    del self._active_routes[route]
            self._settled.notify_all()

    def _record_inference_results(self, delivered: int, rows: int) -> None:
        self.service.calls["accepted"] += delivered
        self.service.calls["expired"] += rows - delivered

    def _serve(self) -> None:
        in_batch = False
        prefetch = None
        reply = None
        deferred: _DeferredReply | None = None
        carried: tuple[dict[str, Any], list[_GameRoute]] | None = None

        def accept_deferred() -> None:
            nonlocal deferred
            assert reply is not None and deferred is not None
            accepted, elapsed = reply.take_reply()
            at = time.perf_counter()
            try:
                self.service.accept_sequence(deferred.pending, accepted)
                self._record_inference_results(sum(accepted), deferred.rows)
            finally:
                self.service.timings["native_submit"] += elapsed + (time.perf_counter() - at)
            routes = deferred.routes
            deferred = None
            self._release_inference_routes(routes)

        try:
            if self._use_prefetch():
                prefetch = _InferencePrefetch(self)
                prefetch.start()
                self._prefetch_worker_started = True
            while True:
                if carried is None:
                    batch = self._next_inference_work(prefetch)
                    if batch is None:
                        return
                    routes = None
                else:
                    batch, routes = carried
                    carried = None
                in_batch = True
                if self._sequence and "retirement" in batch:
                    ticket, key = batch["retirement"]
                    self.service.retire_sequence_game(key)
                    self.dispatcher.ack_retirement(ticket)
                    in_batch = False
                    continue
                if routes is None:
                    routes = _batch_routes(batch)
                with self._settled:
                    for route in routes:
                        self._active_routes[route] = self._active_routes.get(route, 0) + 1
                answers = pending = None
                deferred_current = False
                try:
                    if deferred is not None and reply is not None and reply.ready:
                        accept_deferred()
                    if self._sequence:
                        answers, pending = self.service.evaluate_sequence(batch)
                    else:
                        answers = self.service.evaluate(batch)
                    if deferred is not None:
                        accept_deferred()

                    if prefetch is not None and self._use_reply_overlap():
                        carried = prefetch.try_take_gpu_ready(routes)
                    if carried is not None:
                        if reply is None:
                            reply = InferenceReplyWorker(self.dispatcher.submit_rows, self._fail_inference)
                        self.service.calls["submit_results"] += 1
                        reply.start_reply(batch["batch_id"], answers)
                        deferred = _DeferredReply(pending, routes, len(answers))
                        deferred_current = True
                        in_batch = False
                        continue

                    at = time.perf_counter()
                    try:
                        self.service.calls["submit_results"] += 1
                        if self._sequence:
                            accepted = self.dispatcher.submit_rows(batch["batch_id"], answers)
                            self.service.accept_sequence(pending, accepted)
                            delivered = sum(accepted)
                        else:
                            delivered = self.dispatcher.submit_results(batch["batch_id"], answers)
                        self._record_inference_results(delivered, len(answers))
                    finally:
                        self.service.timings["native_submit"] += time.perf_counter() - at
                except BaseException as exc:
                    # A failing evaluate/submit traceback can still own Tensors
                    # after these local references are deleted. Publish failure
                    # under the SAME settlement lock before any route reaches
                    # zero; those holds can only release after original join.
                    self._fail_inference(exc)
                    raise
                finally:
                    # Success has synchronous CPU/device return and drops all
                    # original local owners here. Failure is already marked and
                    # route retirement never claims physical Tensor settlement.
                    del batch, answers, pending
                    if not deferred_current:
                        self._release_inference_routes(routes)
                in_batch = False
        except BaseException as exc:  # noqa: BLE001 - every service exit must wake original actors.
            if prefetch is not None or in_batch or not self._closing.is_set():
                self._fail_inference(exc)
        finally:
            try:
                if reply is not None:
                    reply.join()
                    self._reply_worker_started = reply.started
                    if deferred is not None:
                        routes = deferred.routes
                        deferred = None
                        self._release_inference_routes(routes)
            finally:
                if prefetch is not None:
                    prefetch.join()

    def start(self, games: list[dict[str, Any]], *, prejoin: bool = False,
              evaluation_pairs: bool = False, curriculum_wave: bool = False) -> None:
        """Admit a precomputed wave under its original absolute deadlines.

        Each game carries cleanup_deadline bounded by the supervised cooperative
        cutoff. HTTP cleanup and terminal storage share that SAME deadline.
        Optional per-policy numeric_costs overrides the GameSpec default for
        that acting participant only; production supplies its own model recipe.
        Idle original runtimes remain alive between waves.
        """
        if evaluation_pairs and (prejoin or not games or len(games) % 2):
            raise ContractError("evaluation submission requires whole ordered pairs")
        if curriculum_wave and (prejoin or evaluation_pairs
                                or not callable(getattr(self._native, "_start_curriculum_wave", None))):
            raise ContractError("curriculum waves require the training-only Native cohort entry")
        with self._lock:
            if self._joined or self._joining or self._quiesced:
                raise ContractError("native runtime admission closed")
            if self._pending_prejoin_keys is not None:
                raise ContractError("native prejoin wave awaiting Journal activation")
            games = [
                {**game, "policies": [dict(policy) for policy in game["policies"]]}
                for game in games
            ]
            for game in games:
                for policy in game["policies"]:
                    if policy["kind"] in LEARNED_POLICY_KINDS:
                        if self.service is None:
                            raise ContractError(
                                "learned descriptor requires actual same-service retain"
                            )
                        from gf_models.rust_player import serialized_torch
                        from gf_models.structured_config import temporal_window_size

                        checkpoint = policy["checkpoint"]
                        with serialized_torch():
                            if checkpoint not in self.service.registry.networks:
                                raise ContractError("unpublished native checkpoint reference")
                            network = self.service.registry.networks[checkpoint]
                            model, binding = network.config, network.binding
                            version = "5" if model.version == "5" else None
                            if "model_version" in policy and policy["model_version"] != version:
                                raise ContractError("native descriptor version differs from published model")
                            if version is not None:
                                policy["model_version"] = version
                            finite = temporal_window_size(model) is not None
                            sequence_model = model.model_id in SEQUENCE_MODEL_KINDS or finite
                            if model.model_id != policy["kind"] or sequence_model and not self._sequence:
                                raise ContractError("native descriptor kind differs from published model")
                            if finite and not self._parallel_window:
                                raise ContractError("native finite-window checkpoint requires its exact dispatcher")
                            if (sequence_model and self.service.device != "cpu"
                                    and checkpoint not in self.service._sequence_groups):
                                raise ContractError("native sequence descriptor lacks a funded collection envelope")
                            limits = {
                                "max_decisions": model.temporal.max_decisions,
                                "max_episode_events": model.event.max_episode,
                                "max_interval_events": model.event.max_interval,
                                "max_candidates": binding.max_candidates,
                                "max_positions": model.max_positions,
                                "aggregate_window": model.event.aggregate_window,
                            }
                            if "limits" in policy and policy["limits"] != limits:
                                raise ContractError(
                                    "descriptor differs from actual model/binding limits"
                                )
                            policy["limits"] = limits
                            # Preserve the obligation through uncertain native admission.
                            self.service.retain(checkpoint)
                            self._holds.setdefault(
                                (game["run"], game["trial"], game["episode"]), []
                            ).append(checkpoint)
            # Existing live-process owner produces the exact schema2 receipt;
            # representation validation is separate from native policy input.
            from gf_common.card_instance_runtime import validate_runtime_receipt

            for game in games:
                # Native baseline construction errors still precede HTTP admission.
                if "runtime_evidence" in game:
                    validate_runtime_receipt(game["runtime_evidence"], require_executed=True)
                    from gf_simulator_client.http import EFFECTIVE_KEYS, validate_info

                    server = game["server"]
                    if "shared" in server:
                        from gf_simulator_client.shared_testserver import validate_shared_info

                        info = validate_shared_info(server["startup_info"])
                        if (info["effective_config"] != server["expected_effective"]
                                or server["shared"]["slot_id"] != game["episode"]):
                            raise ContractError("Shared TestServer startup or planned slot mismatch")
                    else:
                        info = validate_info(server["startup_info"])
                        if {key: info[key] for key in EFFECTIVE_KEYS} != server[
                            "expected_effective"
                        ] or info["seed_fingerprint"] != server["expected_fingerprint"]:
                            raise ContractError("managed startup/effective config mismatch")
            if self.service is not None and self._service_thread is None:
                self._service_thread = threading.Thread(
                    target=self._serve, name="gf-player-inference"
                )
                self._service_thread.start()
            keys = tuple((game["run"], game["trial"], game["episode"]) for game in games)
            if prejoin:
                self._native._start_prejoin(canonical(games).encode())
                self._pending_prejoin_keys = keys
            else:
                with self._admission_attempt_lock:
                    self._game_admission_attempts.update(keys)
                if evaluation_pairs:
                    pairs = [games[index:index + 2] for index in range(0, len(games), 2)]
                    self._native._start_evaluation_pairs(canonical(pairs).encode())
                elif curriculum_wave:
                    self._native._start_curriculum_wave(canonical(games).encode())
                else:
                    self._native.start(canonical(games).encode())

    def activate_prejoin(self) -> None:
        with self._lock:
            keys = self._pending_prejoin_keys
            if keys is None:
                raise ContractError("native prejoin wave is absent")
            self._native._activate_prejoin()
            with self._admission_attempt_lock:
                self._game_admission_attempts.update(keys)
            self._pending_prejoin_keys = None

    def episode_admission_attempted(self, episode: str) -> bool:
        """Compatibility-only text observation; Source uses full context keys."""
        with self._admission_attempt_lock:
            return any(key[2] == episode for key in self._game_admission_attempts)

    def game_admission_attempted(self, run: str, trial: str, episode: str) -> bool:
        with self._admission_attempt_lock:
            return (run, trial, episode) in self._game_admission_attempts

    def next_storage(self, deadline: float) -> Any:
        return self._native.next_storage(deadline)

    def storage_ack(self, bundle: Any, *, failure: str | None = None) -> None:
        with self._lock:
            self._native.storage_ack(bundle, failure)
            if failure is not None:
                self.cancel(f"writer failed: {failure}")
                return
            key = bundle.release_key
            if key is not None and self.service is not None:
                route = (key[0], key[1], bundle.game)
                with self._settled:
                    while self._active_routes.get(route, 0):
                        self._settled.wait()
                if self._service_error is None:
                    for checkpoint in self._holds.pop(key, []):
                        self.service.release(checkpoint)

    def _storage_ack_defer_release(
        self, bundle: Any,
    ) -> tuple[tuple[str, str, str], str] | None:
        """Commit the original native ACK and return its exact checkpoint owner."""
        with self._lock:
            self._native.storage_ack(bundle, None)
            key = bundle.release_key
            if key is not None and self.service is not None:
                return key, bundle.game
            return None

    def _settle_deferred_storage_releases(
        self, owners: list[tuple[tuple[str, str, str], str]], deadline: float,
    ) -> None:
        """Release the acknowledged full wave after its inference routes retire."""
        if not owners:
            return
        from gf_models.rust_player import serialized_torch

        def remaining() -> float:
            left = deadline - time.monotonic()
            if left <= 0:
                raise ContractError("terminal checkpoint release deadline expired")
            return left

        with self._lock:
            with self._settled:
                for (run, trial, _episode), game in owners:
                    route = (run, trial, game)
                    while self._active_routes.get(route, 0):
                        self._settled.wait(remaining())
                remaining()
                if self._service_error is not None:
                    return
            # Leave each unreleased checkpoint owned by joined cleanup.
            with serialized_torch(deadline=deadline):
                for key, _game in owners:
                    if (checkpoints := self._holds.get(key)) is None:
                        continue
                    while checkpoints:
                        remaining()
                        self.service.release(checkpoints[0])
                        del checkpoints[0]
                    del self._holds[key]
                remaining()

    def recording_account(self) -> Any:
        """Return the SAME native recording account, without another pool/charge."""
        return self._native.recording_account()

    def storage_bytes(self) -> int:
        return int(self._native.storage_bytes())

    def wait(self, deadline: float) -> None:
        """Wait for the current submitted wave without ending idle runtimes."""
        self._native.wait(deadline)

    def completed_reports(self, keys: list[tuple[str, str, str]]) -> list[dict[str, Any]]:
        """Actual full-key settled observations; no worker shutdown or Source authority."""
        return json.loads(self._native.completed_reports(keys))

    def quiesce(self) -> None:
        """Stop new admissions while existing actors and original I/O tasks finish."""
        with self._lock:
            self._quiesced = True
            self._native.quiesce()

    def cancel(self, reason: str) -> None:
        self._native.cancel(reason)

    def join(self) -> dict[str, Any]:
        """Join original actors and service before releasing actual checkpoint holds."""
        with self._join_done:
            while self._joining:
                self._join_done.wait()
            if self._join_error is not None:
                raise RuntimeError(self._join_error)
            if self._report is not None:
                return self._report
            self._joining = True
            self._closing.set()
        # Writer acknowledgements must progress while original actors join.
        try:
            try:
                report = json.loads(self._native.join())
                self._native_joined = True
            finally:
                if self._service_thread is not None:
                    self._service_thread.join()
            if self._sequence:
                # Original producers and exported rows have settled. A failed
                # fence must leave the admission charges and checkpoint holds.
                self.service.settle_joined_sequence_service(dispatcher=self.dispatcher)
            with self._lock:
                for checkpoints in self._holds.values():
                    for checkpoint in checkpoints:
                        self.service.release(checkpoint)
                self._holds.clear()
            scorer_started = self._service_thread is not None
            exporter_started = self._prefetch_worker_started
            report["python_service_threads"] = (
                int(scorer_started) + int(exporter_started) + int(self._reply_worker_started)
            )
            if self.service is not None:
                import torch

                report["torch_threads"] = {
                    "intraop": torch.get_num_threads(),
                    "interop": torch.get_num_interop_threads(),
                }
            else:
                report["torch_threads"] = None
            report["torch_thread_counts_kind"] = (
                "configured Torch API counts; OS ownership not measured"
            )
            report["io_executor_threads"] = report["player_threads"]
            report["batch_formation_owner"] = (
                "dedicated Python export thread" if exporter_started else
                "same Python service thread" if self.service is not None else None
            )
            if self._service_error is not None:
                raise RuntimeError(f"native inference service failed: {self._service_error}")
            with self._lock:
                self._report = report
            return report
        except BaseException as exc:
            with self._lock:
                self._join_error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.measurement_end(complete=self._join_error is None)
            with self._join_done:
                self._joined = True
                self._joining = False
                self._join_done.notify_all()
