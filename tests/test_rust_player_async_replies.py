"""CPU reply ownership checked with real worker threads."""

import json
import threading
import weakref
from types import SimpleNamespace
from typing import Any

import pytest

from gf_simulator_client import rust_player
from gf_simulator_client._rust_player_replies import InferenceReplyWorker
from gf_simulator_client.rust_player import RustPlayerRuntime


def test_reply_worker_runs_while_caller_proceeds_and_reuses_one_thread() -> None:
    entered = threading.Event()
    cancelled_or_ready = threading.Event()
    seen: list[tuple[int, list[dict[str, Any]], threading.Thread]] = []
    errors: list[str] = []

    def submit(batch_id: int, answers: list[dict[str, Any]]) -> list[bool]:
        seen.append((batch_id, answers, threading.current_thread()))
        entered.set()
        assert cancelled_or_ready.wait(3.0)
        return [batch_id == 1]

    worker = InferenceReplyWorker(submit, lambda error: errors.append(str(error)))
    assert not worker.started
    try:
        worker.start_reply(1, [{"actor": 1}])
        assert entered.wait(3.0)
        assert seen[0][2] is not threading.current_thread()
        assert worker.started
        with pytest.raises(RuntimeError, match="already pending"):
            worker.start_reply(9, [])

        cancelled_or_ready.set()
        first, duration = worker.take_reply()
        assert first == [True]
        assert duration >= 0

        worker.start_reply(2, [{"actor": 2}])
        assert worker.take_reply()[0] == [False]
    finally:
        cancelled_or_ready.set()
        worker.join()

    assert [(batch, rows) for batch, rows, _ in seen] == [(1, [{"actor": 1}]), (2, [{"actor": 2}])]
    assert seen[0][2] is seen[1][2]
    assert not seen[0][2].is_alive()
    assert not errors


def test_reply_worker_drops_answer_alias_before_notifying() -> None:
    class Operand:
        pass

    submitting = threading.Event()
    ready = threading.Event()
    operand = Operand()
    observed = weakref.ref(operand)
    releases: list[bool] = []
    caller = threading.current_thread()

    class PublishObservation(threading.Condition):
        def notify_all(self) -> None:
            if threading.current_thread() is not caller:
                releases.append(observed() is None)
            super().notify_all()

    def submit(batch_id: int, answers: list[dict[str, Any]]) -> list[bool]:
        assert batch_id == 1 and answers[0]["logs"] is observed()
        submitting.set()
        assert ready.wait(3.0)
        return [True]

    worker = InferenceReplyWorker(submit, lambda error: pytest.fail(str(error)))
    worker._condition = PublishObservation()
    try:
        worker.start_reply(1, [{"logs": operand}])
        del operand
        assert submitting.wait(3.0)
        assert observed() is not None
        ready.set()
        assert worker.take_reply()[0] == [True]
        assert releases and all(releases)
    finally:
        ready.set()
        worker.join()


def test_reply_worker_reports_dispatcher_failure_then_exits() -> None:
    failures: list[tuple[str, threading.Thread]] = []

    def submit(batch_id: int, answers: list[dict[str, Any]]) -> list[bool]:
        raise ValueError("dispatch failed")

    def fail(error: BaseException) -> None:
        failures.append((str(error), threading.current_thread()))

    worker = InferenceReplyWorker(submit, fail)
    try:
        worker.start_reply(1, [{}])
        with pytest.raises(RuntimeError, match="reply worker failed") as reported:
            worker.take_reply()
        assert reported.value.__cause__ is None
        assert len(failures) == 1
        original_failure, owner = failures[0]
        assert original_failure == "dispatch failed"
        assert owner is not threading.current_thread()
    finally:
        worker.join()
    assert not owner.is_alive()


def test_reply_worker_joins_outstanding_native_call_after_cancellation() -> None:
    entered = threading.Event()
    cancelled = threading.Event()
    done = threading.Event()
    owners: list[threading.Thread] = []

    def submit(batch_id: int, answers: list[dict[str, Any]]) -> list[bool]:
        owners.append(threading.current_thread())
        entered.set()
        assert cancelled.wait(3.0)
        done.set()
        return [False]

    worker = InferenceReplyWorker(submit, lambda error: pytest.fail(str(error)))
    try:
        worker.start_reply(1, [{}])
        assert entered.wait(3.0)
        assert not done.is_set()
    finally:
        cancelled.set()
        worker.join()
    assert done.is_set()
    assert not owners[0].is_alive()


class _Operand:
    def __init__(self, batch_id: int) -> None:
        self.batch_id = batch_id


class _RuntimeScenario:
    device = "cuda:0"
    gpu_reply_overlap_enabled = True

    def __init__(self, kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
        self.kind = kind
        self.events: list[tuple[str, int]] = []
        self.publication = threading.Event()
        self.submitting_first = threading.Event()
        self.scoring_second = threading.Event()
        self.finished = threading.Event()
        self.cancelled = threading.Event()
        self.reply_thread: threading.Thread | None = None
        self.feeder: threading.Thread | None = None
        self.answers: dict[int, weakref.ReferenceType[_Operand]] = {}
        self.steps: dict[int, weakref.ReferenceType[_Operand]] = {}
        self.calls = dict.fromkeys(
            ("next_batch", "submit_results", "failures", "accepted", "expired"), 0
        )
        self.timings = dict.fromkeys(("native_wait", "native_submit"), 0.0)

        runtime = self.runtime = RustPlayerRuntime.__new__(RustPlayerRuntime)
        runtime.dispatcher = runtime.service = self
        runtime.diagnostics = None
        runtime._sequence = runtime._parallel_window = True
        runtime._service_error = None
        runtime._active_routes = {}
        runtime._closing = threading.Event()
        runtime._closing.set()
        runtime._native = SimpleNamespace(cancel_inference=self.cancel_inference)
        self.released_first: list[tuple[bool, bool]] = []

        class ObserveRelease(threading.Condition):
            def notify_all(inner_self) -> None:
                if (
                    ("run", "trial", "game-1") not in runtime._active_routes
                    and self.answers.get(1)
                    and not self.released_first
                ):
                    self.released_first.append((self.answers[1]() is None, self.steps[1]() is None))
                super().notify_all()

        runtime._settled = ObserveRelease()
        original_prefetch = rust_player._InferencePrefetch

        class ObservePrefetch(original_prefetch):
            def __init__(prefetch, owner: RustPlayerRuntime) -> None:
                super().__init__(owner)

                class ObservePublication(threading.Condition):
                    def notify_all(inner_self) -> None:
                        staged = prefetch._slot
                        if staged is not None and (
                            staged.get("batch_id") == 2 or "retirement" in staged
                        ):
                            self.publication.set()
                        super().notify_all()

                prefetch._changed = ObservePublication()

        monkeypatch.setattr(rust_player, "_InferencePrefetch", ObservePrefetch)

    def prefetch_supported(self) -> bool:
        return True

    def set_prefetch_demand(self, demand: bool) -> None:
        pass

    def next_prefetch_work(self, deadline: float) -> dict[str, Any]:
        self.feeder = threading.current_thread()
        index = sum(event == "export" for event, _ in self.events) + 1
        self.events.append(("export", index))
        if index > 2:
            assert self.finished.wait(3.0)
            raise RuntimeError("native preparation ownership is closed")
        if index == 2 and self.kind == "retirement":
            return {"retirement": (1, ("run", "trial", "game-1"))}
        game = 1 if self.kind == "same_game" else index
        identity = json.dumps({"run": "run", "trial": "trial", "game": f"game-{game}"}).encode()
        return {"batch_id": index, "rows": [{"identity": identity}]}

    def stage_gpu_prefetch(self, batch: dict[str, Any]) -> None:
        if batch.get("batch_id") == 2:
            batch["_staged_inputs"] = SimpleNamespace(ready=lambda: self.kind != "not_ready")

    def evaluate_sequence(self, batch: dict[str, Any]) -> tuple[list[dict[str, Any]], _Operand]:
        index = batch["batch_id"]
        self.events.append(("score", index))
        if index == 1:
            assert self.publication.wait(3.0)
        elif self.kind in ("overlap", "reply_failed", "score_failed"):
            assert self.submitting_first.wait(3.0)
            assert ("accept", 1) not in self.events
            self.scoring_second.set()
            if self.kind == "reply_failed":
                assert self.cancelled.wait(3.0)
            if self.kind == "score_failed":
                raise ValueError("second score failed")
        answer, step = _Operand(index), _Operand(index)
        self.answers[index] = weakref.ref(answer)
        self.steps[index] = weakref.ref(step)
        return [{"logs": answer}], step

    def submit_rows(self, batch_id: int, answers: list[dict[str, Any]]) -> list[bool]:
        assert answers[0]["logs"] is self.answers[batch_id]()
        self.events.append(("submit", batch_id))
        if batch_id == 1:
            self.submitting_first.set()
            if self.kind in ("overlap", "reply_failed", "score_failed"):
                self.reply_thread = threading.current_thread()
                assert self.scoring_second.wait(3.0)
                if self.kind == "reply_failed":
                    raise ValueError("first reply failed")
                if self.kind == "score_failed":
                    assert self.cancelled.wait(3.0)
                    raise ValueError("dispatcher cancelled")
        else:
            self.finished.set()
        return [batch_id == 1]

    def accept_sequence(self, pending: _Operand, mask: list[bool]) -> None:
        assert mask == [pending.batch_id == 1]
        assert threading.current_thread() is not self.reply_thread
        if pending.batch_id == 1 and self.reply_thread is not None:
            assert self.answers[1]() is None
        self.events.append(("accept", pending.batch_id))

    def retire_sequence_game(self, route: tuple[str, str, str]) -> None:
        self.events.append(("retire", 1))

    def ack_retirement(self, ticket: int) -> None:
        self.events.append(("ack", ticket))
        self.finished.set()

    def cancel_inference(self, reason: str) -> None:
        assert self.runtime._service_error is not None
        self.events.append(("cancel", 0))
        self.cancelled.set()
        self.finished.set()

    def serve(self) -> list[tuple[str, int]]:
        self.runtime._serve()
        assert self.feeder is not None and not self.feeder.is_alive()
        assert not self.runtime._active_routes
        return [event for event in self.events if event[0] != "export"]


def test_runtime_scores_ready_disjoint_batch_during_reply_then_applies_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _RuntimeScenario("overlap", monkeypatch)
    events = scenario.serve()

    assert scenario.runtime._service_error is None
    assert scenario.reply_thread is not None and not scenario.reply_thread.is_alive()
    assert scenario.reply_thread is not threading.current_thread()
    assert events[0] == ("score", 1)
    assert sorted(events[1:3]) == [("score", 2), ("submit", 1)]
    assert events[3:] == [("accept", 1), ("submit", 2), ("accept", 2)]
    assert scenario.released_first == [(True, True)]
    assert scenario.calls["accepted"] == 1 and scenario.calls["expired"] == 1


@pytest.mark.parametrize("kind", ["same_game", "not_ready", "retirement"])
def test_runtime_keeps_serial_order_without_eligible_ready_work(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    scenario = _RuntimeScenario(kind, monkeypatch)
    events = scenario.serve()

    assert scenario.runtime._service_error is None
    assert not scenario.runtime._reply_worker_started
    assert events[:3] == [("score", 1), ("submit", 1), ("accept", 1)]
    expected_tail = (
        [("retire", 1), ("ack", 1)]
        if kind == "retirement"
        else [("score", 2), ("submit", 2), ("accept", 2)]
    )
    assert events[3:] == expected_tail


@pytest.mark.parametrize(
    ("kind", "error"),
    [("reply_failed", "first reply failed"), ("score_failed", "second score failed")],
)
def test_runtime_cancels_and_joins_both_workers_without_a_later_reply(
    monkeypatch: pytest.MonkeyPatch, kind: str, error: str
) -> None:
    scenario = _RuntimeScenario(kind, monkeypatch)
    events = scenario.serve()

    assert error in scenario.runtime._service_error
    assert scenario.reply_thread is not None and not scenario.reply_thread.is_alive()
    assert events.count(("cancel", 0)) == 1
    assert ("submit", 2) not in events and ("accept", 2) not in events
    assert ("accept", 1) not in events
