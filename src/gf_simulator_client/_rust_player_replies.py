"""Single Native response slot for the scorer's CPU replies."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any


class InferenceReplyWorker:
    """Submit one CPU answer list and return its Native acceptance mask."""

    def __init__(
        self,
        submit_rows: Callable[[int, list[dict[str, Any]]], list[bool]],
        fail: Callable[[BaseException], None],
    ) -> None:
        self._submit_rows = submit_rows
        self._fail = fail
        self._condition = threading.Condition()
        self._thread: threading.Thread | None = None
        self._job: tuple[int, list[dict[str, Any]]] | None = None
        self._result: tuple[list[bool], float] | None = None
        self._outstanding = self._stopping = self._finished = False

    @property
    def started(self) -> bool:
        return self._thread is not None and self._thread.ident is not None

    @property
    def ready(self) -> bool:
        with self._condition:
            return self._outstanding and (self._result is not None or self._finished)

    def start_reply(self, batch_id: int, answers: list[dict[str, Any]]) -> None:
        """Transfer ownership of the answer list into the sole reply slot."""
        with self._condition:
            if self._stopping or self._finished:
                raise RuntimeError("Native inference reply worker is stopped")
            if self._outstanding:
                raise RuntimeError("Native inference reply is already pending")
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="gf-player-inference-reply")
                self._thread.start()
            self._job = (batch_id, answers)
            self._outstanding = True
            self._condition.notify_all()

    def _run(self) -> None:
        try:
            while True:
                with self._condition:
                    while self._job is None and not self._stopping:
                        self._condition.wait()
                    if self._stopping:
                        return
                    assert self._job is not None
                    batch_id, answers = self._job
                    self._job = None
                start = time.perf_counter()
                try:
                    accepted = self._submit_rows(batch_id, answers)
                except BaseException as error:  # noqa: BLE001 - Native failure must wake the scorer.
                    self._fail(error)
                    return
                finally:
                    # The scorer can retire the corresponding routes on publication.
                    del answers
                elapsed = time.perf_counter() - start
                with self._condition:
                    self._result = accepted, elapsed
                    self._condition.notify_all()
        finally:
            with self._condition:
                self._finished = True
                self._condition.notify_all()

    def take_reply(self) -> tuple[list[bool], float]:
        with self._condition:
            if not self._outstanding:
                raise RuntimeError("no Native inference reply is pending")
            while self._result is None and not self._finished:
                self._condition.wait()
            result, self._result = self._result, None
            self._outstanding = False
            if result is None:
                raise RuntimeError("Native inference reply worker failed")
            return result

    def join(self) -> None:
        """Wait for the actual owner after the caller cancels any blocked Native call."""
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        if self._thread is not None and self._thread.ident is not None:
            self._thread.join()
        with self._condition:
            self._job = self._result = None
            self._outstanding = False
