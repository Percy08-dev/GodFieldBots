"""Bounded lookahead ownership checked with real Python threads."""

from __future__ import annotations

import json
import threading
import weakref
from types import SimpleNamespace

import pytest

from gf_simulator_client import rust_player
from gf_simulator_client.rust_player import RustPlayerRuntime

_CLOSED = "native preparation ownership is closed"
_ROUTE = ("run", "trial", "game")


class Operand:
    pass


class RouteRelease(threading.Condition):
    def __init__(self, runtime: RustPlayerRuntime, first_released: threading.Event):
        super().__init__()
        self.runtime = runtime
        self.first_released = first_released
        self.observed: list[tuple[bool, bool]] = []

    def notify_all(self) -> None:
        if not self.runtime._active_routes and self.runtime.dispatcher.operands:
            first = self.runtime.dispatcher.operands[0]
            if not self.first_released.is_set():
                self.observed.append((first() is None, self.runtime._service_error is not None))
                self.first_released.set()
        super().notify_all()


class Publication(threading.Condition):
    def __init__(self, prefetch, published: threading.Event):
        super().__init__()
        self.prefetch = prefetch
        self.published = published

    def notify_all(self) -> None:
        staged = self.prefetch._slot
        if staged is not None and (staged.get("batch_id") == 2 or "retirement" in staged):
            self.published.set()
        super().notify_all()


class Dispatcher:
    def __init__(self, second: str):
        self.second = second
        self.entered_second = threading.Event()
        self.published_second = threading.Event()
        self.entered_third = threading.Event()
        self.first_released = threading.Event()
        self.retired = threading.Event()
        self.second_submit = threading.Event()
        self.cancelled = threading.Event()
        self.initial_demand = threading.Event()
        self.demand: list[bool] = []
        self.events: list[tuple[str, int]] = []
        self.operands: list[weakref.ReferenceType[Operand]] = []
        self.exports = 0
        self.feeder: threading.Thread | None = None
        self.staged_owner_survived_join = False

    def prefetch_supported(self) -> bool:
        return True

    def set_prefetch_demand(self, demand: bool) -> None:
        self.demand.append(demand)
        if demand:
            self.initial_demand.set()

    def _batch(self, index: int) -> dict:
        run, trial, game = _ROUTE
        identity = json.dumps({"run": run, "trial": trial, "game": f"{game}-{index}"}).encode()
        operand = Operand()
        self.operands.append(weakref.ref(operand))
        return {"batch_id": index, "rows": [{"identity": identity, "operand": operand}]}

    def next_prefetch_work(self, deadline: float) -> dict:
        self.feeder = threading.current_thread()
        self.exports += 1
        if self.exports == 1:
            assert self.initial_demand.wait(3.0)
            return self._batch(1)
        if self.exports == 2:
            self.entered_second.set()
            if self.second in ("full", "score_failure"):
                return self._batch(2)
            if self.second == "retirement":
                return {"retirement": (8, _ROUTE)}
            if self.second == "export_failure":
                raise ValueError("export failed")
            assert self.first_released.wait(3.0)
        else:
            self.entered_third.set()
            terminal = self.retired if self.second == "retirement" else self.second_submit
            assert terminal.wait(3.0)
        raise RuntimeError(_CLOSED)

    def submit_rows(self, batch_id: int, answers: list[object]) -> list[bool]:
        assert answers == [batch_id]
        self.events.append(("submit", threading.get_ident()))
        if self.cancelled.is_set():
            raise ValueError("cancelled Native")
        if batch_id == 2:
            self.second_submit.set()
        return [batch_id == 1]

    def ack_retirement(self, ticket: int) -> None:
        assert ticket == 8
        self.events.append(("ack", threading.get_ident()))
        self.retired.set()


class Service:
    device = "cuda:0"

    def __init__(self, dispatcher: Dispatcher):
        self.dispatcher = dispatcher
        self.calls = dict.fromkeys(
            ("next_batch", "submit_results", "accepted", "expired", "failures"), 0
        )
        self.timings = dict.fromkeys(("native_wait", "native_submit"), 0.0)

    def evaluate_sequence(self, batch: dict) -> tuple[list[int], int]:
        index = batch["batch_id"]
        self.dispatcher.events.append(("score", threading.get_ident()))
        if index == 1:
            assert self.dispatcher.entered_second.wait(3.0)
            if self.dispatcher.second in ("full", "retirement", "score_failure"):
                assert self.dispatcher.published_second.wait(3.0)
            assert not self.dispatcher.entered_third.is_set()
            assert self.calls["submit_results"] == 0
            if self.dispatcher.second == "score_failure":
                raise ValueError("scorer failed")
            if self.dispatcher.second == "export_failure":
                assert self.dispatcher.cancelled.wait(3.0)
        return [index], index

    def stage_gpu_prefetch(self, batch: dict) -> None:
        pass

    def accept_sequence(self, pending: int, mask: list[bool]) -> None:
        assert mask == [pending == 1]
        self.dispatcher.events.append(("accept", threading.get_ident()))

    def retire_sequence_game(self, route: tuple[str, str, str]) -> None:
        assert route == _ROUTE
        self.dispatcher.events.append(("retire", threading.get_ident()))


def _runtime(second: str) -> RustPlayerRuntime:
    runtime = RustPlayerRuntime.__new__(RustPlayerRuntime)
    dispatcher = Dispatcher(second)
    runtime._closing = threading.Event()
    # Keep serving outstanding work after join starts. Only actual Native
    # queue closure ends the original feeder.
    runtime._closing.set()
    runtime._parallel_window = runtime._sequence = True
    runtime.diagnostics = None
    runtime._active_routes = {}
    runtime._service_error = None
    runtime._prefetch_worker_started = False
    runtime.service = Service(dispatcher)
    runtime.dispatcher = dispatcher
    runtime._settled = RouteRelease(runtime, dispatcher.first_released)

    def cancel_inference(_reason: str) -> None:
        assert runtime._service_error is not None
        dispatcher.events.append(("cancel", threading.get_ident()))
        dispatcher.cancelled.set()

    runtime._native = SimpleNamespace(cancel_inference=cancel_inference)
    return runtime


@pytest.fixture
def observe_export(monkeypatch):
    original = rust_player._InferencePrefetch

    class ObservedPrefetch(original):
        def __init__(self, runtime: RustPlayerRuntime) -> None:
            super().__init__(runtime)
            dispatcher = runtime.dispatcher
            self._changed = Publication(self, dispatcher.published_second)
            join = self._thread.join

            def observe_join():
                join()
                if dispatcher.second == "score_failure":
                    dispatcher.staged_owner_survived_join = dispatcher.operands[1]() is not None

            self._thread.join = observe_join

    monkeypatch.setattr(rust_player, "_InferencePrefetch", ObservedPrefetch)


@pytest.mark.parametrize(
    ("second", "events"),
    [
        ("full", ["score", "submit", "accept", "score", "submit", "accept"]),
        ("retirement", ["score", "submit", "accept", "retire", "ack"]),
        ("block_on_release", ["score", "submit", "accept"]),
    ],
)
def test_native_prefetch_preserves_one_slot_and_retires_owners(second, events, observe_export):
    runtime = _runtime(second)
    runtime._serve()
    d = runtime.dispatcher
    assert runtime._service_error is None
    assert runtime._prefetch_worker_started
    assert not runtime._active_routes and all(alias() is None for alias in d.operands)
    assert d.feeder is not None and d.feeder is not threading.current_thread()
    assert not d.feeder.is_alive()
    assert [event for event, _ in d.events] == events
    assert all(owner == threading.get_ident() for _, owner in d.events)
    assert runtime._settled.observed == [(True, False)]
    assert runtime.service.calls["accepted"] == 1
    assert runtime.service.calls["expired"] == (1 if second == "full" else 0)
    assert d.demand[:2] == [True, False]


@pytest.mark.parametrize(
    ("second", "error"),
    [("export_failure", "export failed"), ("score_failure", "scorer failed")],
)
def test_native_prefetch_failures_cancel_once_and_join_before_releasing_service(
    second, error, observe_export
):
    runtime = _runtime(second)
    runtime._serve()
    d = runtime.dispatcher
    assert error in runtime._service_error
    assert runtime.service.calls["failures"] == 1
    assert [event for event, _ in d.events].count("cancel") == 1
    assert runtime._settled.observed[0][1]
    assert not runtime._active_routes and all(alias() is None for alias in d.operands)
    assert d.feeder is not None and not d.feeder.is_alive()
    if second == "score_failure":
        assert d.staged_owner_survived_join


def test_native_prefetch_selection_requires_parallel_window_cuda_and_wheel_support():
    runtime = _runtime("full")
    assert runtime._use_prefetch()
    runtime.dispatcher = SimpleNamespace()
    assert not runtime._use_prefetch()
    runtime.dispatcher = Dispatcher("full")
    runtime.service.device = "cpu"
    assert not runtime._use_prefetch()
    runtime.service.device = "cuda:0"
    runtime._parallel_window = False
    assert not runtime._use_prefetch()
