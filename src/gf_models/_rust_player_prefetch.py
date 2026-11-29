"""Persistent pinned/device input banks for one lookahead CUDA transfer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from gf_models.rust_player_batch import (
    BatchEstimate,
    BatchGeometry,
    BatchInputs,
    BatchShape,
    pack_native_rows,
)

type SequencePlans = dict[str, tuple[BatchGeometry, dict[BatchShape, tuple[BatchEstimate, int]]]]


def prefetched_bank_sizes(
    plans: SequencePlans, spare_bytes: int
) -> dict[np.dtype[Any], int] | None:
    sizes: dict[np.dtype[Any], int] = {}
    for geometry, shapes in plans.values():
        frequent = geometry.shape(min(64, geometry.max_candidates), min(16, geometry.max_events))
        admission = shapes.get(frequent)
        if admission is not None:
            for dtype, n in admission[0].inputs.sizes.items():
                sizes[dtype] = max(sizes.get(dtype, 0), n)
    if not sizes or two_bank_bytes(sizes) > spare_bytes:
        return None
    return sizes


def two_bank_bytes(sizes: dict[np.dtype[Any], int]) -> int:
    return 2 * sum(n * dtype.itemsize for dtype, n in sizes.items())


@dataclass
class _BankSet:
    host: dict[np.dtype[Any], Any] = field(default_factory=dict)
    views: dict[np.dtype[Any], np.ndarray] = field(default_factory=dict)
    device: dict[np.dtype[Any], Any] = field(default_factory=dict)
    event: Any = None


@dataclass(frozen=True)
class StagedInputs:
    group: tuple[str, BatchShape]
    estimate: BatchEstimate
    bank: _BankSet

    def ready(self) -> bool:
        return bool(self.bank.event.query())

    def wait_inputs(self, torch: Any, *, device: str) -> dict[str, Any]:
        torch.cuda.current_stream(device).wait_event(self.bank.event)
        return self.estimate.inputs.views(self.bank.device)


class CudaInputLookahead:
    """Own both CUDA and pinned banks until collection fence and retirement."""

    def __init__(self, sizes: dict[np.dtype[Any], int], *, device: str) -> None:
        self.device, self.sizes = device, sizes
        self.banks = (_BankSet(), _BankSet())
        self.stream: Any = None
        self._next = 0

    def allocate(self, torch: Any) -> None:
        self.stream = torch.cuda.Stream(device=self.device)
        with torch.cuda.stream(self.stream):
            for bank in self.banks:
                for dtype, n in self.sizes.items():
                    torch_dtype = torch.from_numpy(np.empty(0, dtype=dtype)).dtype
                    bank.host[dtype] = torch.empty(
                        n, dtype=torch_dtype, device="cpu", pin_memory=True
                    )
                    bank.views[dtype] = bank.host[dtype].numpy()
                    # Allocate on the copy stream that will first write this root.
                    bank.device[dtype] = torch.empty(n, dtype=torch_dtype, device=self.device)
                bank.event = torch.cuda.Event()

    def compatible(self, inputs: BatchInputs) -> bool:
        return all(n <= self.sizes.get(dtype, 0) for dtype, n in inputs.sizes.items())

    def stage(
        self,
        torch: Any,
        group: tuple[str, BatchShape],
        estimate: BatchEstimate,
        rows: list[dict[str, Any]],
    ) -> StagedInputs:
        bank = self.banks[self._next]
        sizes = estimate.inputs.sizes
        views = {dtype: bank.views[dtype][:n] for dtype, n in sizes.items()}
        pack_native_rows(rows, estimate.inputs, pooling=True, banks=views)
        with torch.cuda.stream(self.stream):
            for dtype, n in sizes.items():
                bank.device[dtype][:n].copy_(bank.host[dtype][:n], non_blocking=True)
            bank.event.record(self.stream)
        # The Native handoff permits one staged export. Before we can reuse
        # this bank, the scorer has consumed the older one and fenced its
        # final reader with the original blocking D2H.
        self._next = 1 - self._next
        return StagedInputs(group, estimate, bank)
