"""Exercise live adapter ownership with the actual CPU TorchRL worker."""

from __future__ import annotations

import json
import os
import threading
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torchrl")

ROUTE = ("run", "trial", "game")


class Payload:
    pass


class Routes(threading.Condition):
    def __init__(self, runtime):
        super().__init__()
        self.runtime = runtime
        self.released = []

    def notify_all(self):
        runtime = self.runtime
        if not runtime._active_routes and runtime.references and not self.released:
            self.released.append(
                (runtime._service_error, [alias() is None for alias in runtime.references])
            )
        super().notify_all()


class Service:
    def __init__(self, runtime):
        self.runtime = runtime
        self.calls = dict.fromkeys(
            ("next_batch", "submit_results", "accepted", "expired", "failures"), 0
        )
        self.timings = dict.fromkeys(("native_wait", "native_submit"), 0.0)

    def evaluate_sequence(self, batch):
        assert self.runtime._active_routes == {ROUTE: 2}
        assert threading.current_thread().name == "InferenceServer-worker"
        self.runtime.scoring_tid = threading.get_native_id()
        if self.runtime.failure == "score":
            raise ValueError("failure while scoring")
        answers, pending = [Payload(), Payload()], Payload()
        self.runtime.references.extend(weakref.ref(x) for x in [*answers, pending])
        return answers, pending

    def accept_sequence(self, pending, accepted):
        assert self.runtime._active_routes == {ROUTE: 2}
        assert accepted == [True, False]
        assert self.runtime.references[-1]() is pending
        if self.runtime.failure == "accept":
            raise ValueError("failure while accepting")
        self.runtime.events.append("accept")

    def retire_sequence_game(self, route):
        assert route == ROUTE
        assert not self.runtime._active_routes
        if self.runtime.failure == "retire":
            raise ValueError("failure while retiring")
        self.runtime.events.append("retire")


class Dispatcher:
    def __init__(self, runtime):
        self.runtime = runtime

    def next_work(self, deadline):
        if not self.runtime.exported:
            self.runtime.exported = True
            if self.runtime.failure == "export":
                raise ValueError("failure while exporting")
            identity = json.dumps(dict(zip(("run", "trial", "game"), ROUTE, strict=True))).encode()
            values = Payload(), Payload()
            self.runtime.references.extend(weakref.ref(payload) for payload in values)
            return {
                "batch_id": 8,
                "rows": [{"identity": identity, "operands": payload} for payload in values],
            }
        if not self.runtime.retired:
            self.runtime.retired = True
            return {"retirement": (912, ROUTE)}
        raise RuntimeError("native preparation ownership is closed")

    def submit_rows(self, batch_id, answers):
        assert batch_id == 8 and len(answers) == 2
        assert all(ref() is answer for ref, answer in zip(self.runtime.references[2:], answers))
        if self.runtime.failure == "submit":
            raise ValueError("failure while submitting")
        self.runtime.events.append("submit")
        return [True, False]

    def ack_retirement(self, ticket):
        assert ticket == 912
        self.runtime.events.append("ack")


class Runtime:
    def __init__(self, failure=None, closing=True):
        self.failure = failure
        self._sequence = True
        self._parallel_window = True
        self._closing = threading.Event()
        if closing:
            self._closing.set()
        self.diagnostics = object()
        self._performance_wait_started = None
        self._service_error = None
        self._active_routes = {}
        self._game_admission_attempts = {ROUTE}
        self._settled = Routes(self)
        self._native = SimpleNamespace(cancel_inference=self.cancel)
        self.service = Service(self)
        self.dispatcher = Dispatcher(self)
        self.exported = False
        self.retired = False
        self.cancellations = []
        self.events = []
        self.references = []
        self.scoring_tid = None

    def cancel(self, reason):
        assert self._service_error is not None
        self.cancellations.append(reason)


def test_authoritative_mask_and_alias_retirement(tmp_path):
    from torchrl_model5_live import serve

    runtime = Runtime()
    sidecar = tmp_path / "adapter.json"
    serve(runtime, sidecar)
    evidence = json.loads(sidecar.read_text())
    assert runtime.events == ["submit", "accept", "retire", "ack"]
    assert runtime._settled.released == [(None, [True] * 5)]
    assert runtime._service_error is None and not runtime.cancellations
    assert runtime._performance_wait_started is None
    assert runtime.service.calls["next_batch"] == 3
    assert runtime.service.calls["submit_results"] == 1
    assert runtime.service.calls["accepted"] == runtime.service.calls["expired"] == 1
    assert evidence["clean_close"] and evidence["original_worker_joined"]
    assert evidence["worker_native_id"] == runtime.scoring_tid
    assert evidence["pid"] == os.getpid()
    assert evidence["native_batches"] == 1
    assert evidence["native_rows"] == 2
    assert evidence["accepted_rows"] == evidence["expired_rows"] == 1
    assert evidence["retirement_acks"] == 1
    assert len(evidence["adapter_sha256"]) == 64


@pytest.mark.parametrize(
    ("failure", "events", "recorded_error"),
    [
        ("export", [], "failure while exporting"),
        ("score", [], "failure while scoring"),
        ("submit", [], "failure while submitting"),
        ("accept", ["submit"], "failure while accepting"),
        ("retire", ["submit", "accept"], "failure while retiring"),
    ],
)
def test_failure_cancels_native_and_preserves_failed_custody(
    tmp_path, failure, events, recorded_error
):
    from torchrl_model5_live import serve

    runtime = Runtime(failure)
    serve(runtime, tmp_path / "adapter.json")
    assert runtime.events == events
    assert recorded_error in runtime._service_error
    assert len(runtime.cancellations) == runtime.service.calls["failures"] == 1
    assert not runtime._active_routes
    if failure in ("score", "submit", "accept"):
        assert runtime._settled.released[0][0] == runtime._service_error
    assert not json.loads((tmp_path / "adapter.json").read_text())["clean_close"]


def test_native_close_without_join_is_failure(tmp_path):
    from torchrl_model5_live import serve

    runtime = Runtime(closing=False)
    serve(runtime, tmp_path / "adapter.json")
    assert len(runtime.cancellations) == 1
    assert "ownership is closed" in runtime._service_error


def test_torchrl_constructor_failure_cancels_original_dispatcher(tmp_path, monkeypatch):
    import torchrl_model5_live as live

    def fail(**kwargs):
        raise ValueError("server constructor failed")

    monkeypatch.setattr(live, "InferenceServer", fail)
    runtime = Runtime()
    live.serve(runtime, tmp_path / "adapter.json")
    assert len(runtime.cancellations) == 1
    assert "server constructor failed" in runtime._service_error
    evidence = json.loads((tmp_path / "adapter.json").read_text())
    assert not evidence["ready"] and not evidence["original_worker_joined"]


def test_install_patches_runtime_only_in_caller_process(tmp_path, monkeypatch):
    import torchrl_model5_live as live

    from gf_simulator_client.rust_player import RustPlayerRuntime

    original = RustPlayerRuntime._serve
    monkeypatch.setattr(RustPlayerRuntime, "_serve", original)
    assert live.install(tmp_path / "picked.json") is None
    assert RustPlayerRuntime._serve is not original
    RustPlayerRuntime._serve(Runtime())
    assert Path(tmp_path / "picked.json").is_file()


def test_transport_constructor_failure_cancels_native(tmp_path, monkeypatch):
    import torchrl_model5_live as live

    def fail(_runtime):
        raise ValueError("transport constructor failed")

    monkeypatch.setattr(live, "NativeMarkerTransport", fail)
    runtime = Runtime()
    sidecar = tmp_path / "adapter.json"
    live.serve(runtime, sidecar)
    assert len(runtime.cancellations) == 1
    assert "transport constructor failed" in runtime._service_error
    evidence = json.loads(sidecar.read_text())
    assert not evidence["ready"] and not evidence["original_worker_joined"]
    assert evidence["service_failed"] and evidence["native_rows"] == 0


def test_partial_start_cancels_and_joins_before_discarding_adapter_state(tmp_path, monkeypatch):
    import torchrl_model5_live as live

    runtime = Runtime()
    entering_wait, joining_worker = threading.Event(), threading.Event()
    next_work = runtime.dispatcher.next_work
    start = live.InferenceServer.start

    def delayed_export(deadline):
        entering_wait.set()
        assert joining_worker.wait(3)
        return next_work(deadline)

    def partial_start(server):
        start(server)
        assert entering_wait.wait(3)
        join = server._worker.join

        def observe_join():
            joining_worker.set()
            join()

        server._worker.join = observe_join
        raise ValueError("startup failed after spawning inference worker")

    monkeypatch.setattr(runtime.dispatcher, "next_work", delayed_export)
    monkeypatch.setattr(live.InferenceServer, "start", partial_start)
    sidecar = tmp_path / "adapter.json"
    live.serve(runtime, sidecar)
    assert not runtime._active_routes
    assert runtime.events == []
    assert runtime._settled.released == [(runtime._service_error, [True, True])]
    assert len(runtime.cancellations) == 1
    evidence = json.loads(sidecar.read_text())
    assert not evidence["ready"] and evidence["original_worker_joined"]
    assert evidence["service_failed"]
