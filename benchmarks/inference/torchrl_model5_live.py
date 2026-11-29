"""Install the optional Model5 TorchRL adapter in an isolated experiment worker."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

from tensordict import TensorDict
from torchrl.modules.inference_server import (
    InferenceServer,
    InferenceServerConfig,
    InferenceTransport,
)

_NATIVE_CLOSED = "native preparation ownership is closed"
_NATIVE_WAIT_DEADLINE = 10_000_000_000.0
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _record_failure(runtime, error):
    with runtime._settled:
        if runtime._service_error is not None:
            return
        runtime._service_error = f"{type(error).__name__}: {error}"
        runtime.service.calls["failures"] += 1
    runtime._native.cancel_inference("TorchRL diagnostic inference service failed")


class NativeMarkerTransport(InferenceTransport):
    """Consume the Native FIFO with marker-only TorchRL inputs and replies."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.service = runtime.service
        self.dispatcher = runtime.dispatcher
        self.stop = threading.Event()
        self.clean_close = False
        self.batches = 0
        self.rows = 0
        self.accepted_rows = 0
        self.expired_rows = 0
        self.retirement_acks = 0
        self._batch = None
        self._result = None
        self._routes = []
        self._drained = False
        # Only the adapter owns the exported input and provisionals. Upstream
        # may keep these placeholders alive through the following wait.
        self._request_marker = TensorDict({}, batch_size=[])
        self._response_marker = TensorDict({}, batch_size=[1])

    def submit(self, _):
        raise RuntimeError("Native actors submit to their original dispatcher")

    def fail(self, error):
        self.stop.set()
        _record_failure(self.runtime, error)

    def discard_current(self):
        self._batch = self._result = None
        self._drained = False
        with self.runtime._settled:
            for route in self._routes:
                count = self.runtime._active_routes[route] - 1
                if count:
                    self.runtime._active_routes[route] = count
                else:
                    del self.runtime._active_routes[route]
            self._routes = []
            self.runtime._settled.notify_all()

    def _next_work(self):
        at = time.perf_counter()
        diagnostics = self.runtime.diagnostics is not None
        if diagnostics:
            with self.runtime._settled:
                self.runtime._performance_wait_started = at
        try:
            self.service.calls["next_batch"] += 1
            return self.dispatcher.next_work(_NATIVE_WAIT_DEADLINE)
        finally:
            if diagnostics:
                with self.runtime._settled:
                    self.service.timings["native_wait"] += time.perf_counter() - at
                    self.runtime._performance_wait_started = None
            else:
                self.service.timings["native_wait"] += time.perf_counter() - at

    def wait_for_work(self, timeout):
        # Native already owns the one existing batch formation wait.
        del timeout
        try:
            while not self.stop.is_set():
                try:
                    batch = self._next_work()
                except RuntimeError as error:
                    if self.runtime._closing.is_set() and str(error) == _NATIVE_CLOSED:
                        self.clean_close = True
                        self.stop.set()
                        return
                    raise
                if "retirement" in batch:
                    ticket, key = batch["retirement"]
                    self.service.retire_sequence_game(key)
                    self.dispatcher.ack_retirement(ticket)
                    self.retirement_acks += 1
                    continue

                self._batch = batch
                routes = []
                for row in batch["rows"]:
                    identity = json.loads(row["identity"])
                    routes.append((identity["run"], identity["trial"], identity["game"]))
                with self.runtime._settled:
                    for route in routes:
                        active = self.runtime._active_routes
                        active[route] = active.get(route, 0) + 1
                    self._routes = routes
                self.batches += 1
                self.rows += len(batch["rows"])
                return
        except BaseException as error:  # noqa: BLE001 - Every failed wait cancels Native.
            # TorchRL waits outside its exception-to-response handling.
            try:
                self.fail(error)
            finally:
                self.discard_current()

    def drain(self, max_items):
        if self.stop.is_set() or max_items < 1 or self._batch is None or self._drained:
            return [], []
        self._drained = True
        return [self._request_marker], [self.batches]

    def score(self, _marker):
        self._result = self.service.evaluate_sequence(self._batch)
        return self._response_marker

    def _submit_results(self):
        answers, pending = self._result
        at = time.perf_counter()
        try:
            self.service.calls["submit_results"] += 1
            accepted = self.dispatcher.submit_rows(self._batch["batch_id"], answers)
            self.service.accept_sequence(pending, accepted)
            delivered = sum(accepted)
            expired = len(answers) - delivered
            self.service.calls["accepted"] += delivered
            self.service.calls["expired"] += expired
            self.accepted_rows += delivered
            self.expired_rows += expired
        finally:
            self.service.timings["native_submit"] += time.perf_counter() - at

    def resolve(self, callback, _marker):
        if callback != self.batches:
            raise RuntimeError("TorchRL fulfilled an unexpected Native batch marker")
        # The submit call returns before discarding the two attributes, so
        # its local answer and history aliases no longer exist on success.
        self._submit_results()
        self.discard_current()

    def resolve_exception(self, _callback, error):
        try:
            self.fail(error)
        finally:
            # The traceback can still own references. The failure marker
            # forces existing checkpoint release to await the joined fence.
            self.discard_current()


def serve(runtime, sidecar: Path) -> None:
    transport = server = worker = None
    faulted = joined = ready = False
    try:
        transport = NativeMarkerTransport(runtime)
        server = InferenceServer(
            model=transport.score,
            transport=transport,
            shutdown_event=transport.stop,
            server_config=InferenceServerConfig(
                max_batch_size=1, min_batch_size=1, timeout=0.05, collect_stats=False
            ),
            policy_version_key=None,
        )
        server.start()
        worker = server._worker
        if worker is None:
            raise RuntimeError("TorchRL did not start an inference worker")
        ready = True
        worker.join()
        joined = True
        if not transport.stop.is_set():
            raise RuntimeError("TorchRL worker exited before Native inference settled")
    except BaseException as error:  # noqa: BLE001 - Wake Native on every service exit.
        faulted = True
        if transport is None:
            _record_failure(runtime, error)
        else:
            transport.fail(error)
    finally:
        # A start error can leave a worker owned by the original server.
        if worker is None and server is not None:
            worker = server._worker
        if not joined and worker is not None and worker.ident is not None:
            worker.join()
            joined = True
        if faulted and transport is not None:
            transport.discard_current()
        evidence = {
            "transport": "native-torchrl-marker-v1",
            "backend": "torchrl.InferenceServer",
            "adapter_sha256": _SOURCE_SHA256,
            "pid": os.getpid(),
            "ready": ready,
            "clean_close": transport is not None
            and transport.clean_close
            and runtime._service_error is None,
            "service_failed": runtime._service_error is not None,
            "original_worker_joined": joined,
            "worker_name": worker.name if worker is not None else None,
            "worker_native_id": worker.native_id if worker is not None else None,
            "native_batches": transport.batches if transport is not None else 0,
            "native_rows": transport.rows if transport is not None else 0,
            "accepted_rows": transport.accepted_rows if transport is not None else 0,
            "expired_rows": transport.expired_rows if transport is not None else 0,
            "retirement_acks": transport.retirement_acks if transport is not None else 0,
            "game_admission_attempts": len(runtime._game_admission_attempts),
            "service_calls": dict(runtime.service.calls),
        }
        with sidecar.open("x", encoding="utf-8") as stream:
            json.dump(evidence, stream, indent=2)
            stream.write("\n")


def install(sidecar: Path) -> None:
    """Select the adapter for the worker process that installs this hook."""
    from gf_simulator_client.rust_player import RustPlayerRuntime

    original = RustPlayerRuntime._serve

    def experimental_serve(runtime):
        if runtime._parallel_window:
            serve(runtime, sidecar)
        else:
            original(runtime)

    RustPlayerRuntime._serve = experimental_serve
