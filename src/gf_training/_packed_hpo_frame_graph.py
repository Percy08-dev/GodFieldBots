"""Update-scoped CUDA Graph for the fixed prefix of a packed HPO MLP frame."""

from __future__ import annotations

import gc
from dataclasses import replace
from typing import Any

from gf_common.domain import ContractError
from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT
from gf_models._rust_player_graph import _MODEL4, _graph_runtime_supported
from gf_training.group_pack_resources import close_resources

_FIELDS = (
    "state_numerics", "state_present", "state_categories", "state_category_present",
    "opponent_learned", "opponent_mask", "card_categories", "card_numerics", "card_present",
    "card_category_suffix", "card_mask", "card_order",
)
_PREFIX_MODULES = (
    "state_encoder", "definition_embedding", "ability_embedding",
    "card_encoder", "hand_encoder", "hand_attention",
)
_ROWS = 16
# Measured for this profile and runtime. Static inputs and output-gradient
# buffers are outside the private pool. The original plan covers live grads.
_POOL_BYTES = 24 * 1024**2
_OUTSIDE_POOL_BYTES = 116_128 + 98_176


class PackedHpoFrameGraph:
    charge_bytes = _POOL_BYTES + _OUTSIDE_POOL_BYTES

    def __init__(self, network: Any, torch: Any, device: str) -> None:
        self.torch, self.device = torch, device
        self._parameters = tuple(
            parameter for name in _PREFIX_MODULES for parameter in getattr(network, name).parameters()
        )
        # A stopped CUDA operation retains this owner through the original failure
        # path, including the inputs captured by pointer rather than copied.
        self._category_offsets = network._packed_hpo_category_offsets
        self._call: Any = None
        self._pool: Any = None
        self._new_grad_owners: tuple[Any, ...] = ()
        self._disabled = False
        self._cleanup_children: list[Any] = []
        self.ready = False
        self.replays: int | None = None

    @classmethod
    def for_update(
        cls, network: Any, model: Any, torch: Any, device: str, device_bytes: int | None,
    ) -> PackedHpoFrameGraph | None:
        if device_bytes is None or network.layout is not CORRECTED_CARD_INSTANCE_LAYOUT:
            return None
        # Match the measured encoder, allocator and fixed geometry before capture.
        measured = _MODEL4
        if replace(model, resources=measured.resources, event=replace(
                model.event, max_interval=measured.event.max_interval,
                max_episode=measured.event.max_episode)) != measured:
            return None
        if (not _graph_runtime_supported(torch, device)
                or torch.cuda.get_device_name(device) != "NVIDIA GeForce RTX 5070 Ti"):
            return None
        return cls(network, torch, device)

    @property
    def has_pool(self) -> bool:
        return self._pool is not None

    @property
    def retained(self) -> bool:
        return self._call is not None

    def needs_admission(self, rows: int, *, packed: bool) -> bool:
        return self.retained or (not self._disabled and packed and rows == _ROWS)

    def prepare(self, rows: int, *, packed: bool, fits: bool) -> None:
        if self.retained and not fits:
            self.retire()
        self.ready = not self._disabled and fits and packed and rows == _ROWS

    def run(self, network: Any, raw: Any) -> Any:
        inputs = tuple(raw(name) for name in _FIELDS)
        if self._call is None:
            static = tuple(value.detach().clone() for value in inputs)

            def forward(*args: Any) -> Any:
                fixed = dict(zip(_FIELDS, args[:len(_FIELDS)], strict=True))
                return network._encode_fixed_frame_operands(fixed.__getitem__, True, _packed_hpo_mlp=True)

            # A function leaves the original module's forward untouched. Passing
            # its existing leaf parameters explicitly captures their gradients.
            with self.torch.cuda.device(self.device):
                self._pool = self.torch.cuda.graph_pool_handle()
                self._call = self.torch.cuda.make_graphed_callables(
                    forward, static + self._parameters, num_warmup_iters=2, pool=self._pool,
                )
            if self._pool_bytes() > _POOL_BYTES:
                self.retire()
                return network._encode_fixed_frame_operands(raw, True, _packed_hpo_mlp=True)
        self._new_grad_owners = tuple(p for p in self._parameters if p.grad is None)
        outputs = self._call(*inputs, *self._parameters)
        if self.replays is not None:
            self.replays += 1
        return outputs

    def after_backward(self) -> None:
        # Autograd may adopt a first leaf gradient returned from a static graph
        # slot. Give it independent storage before another replay can reuse it.
        for parameter in self._new_grad_owners:
            if parameter.grad is not None:
                parameter.grad = parameter.grad.clone()
        self._new_grad_owners = ()

    def retire(self, *, fenced: bool = False) -> None:
        self.ready = False
        self._disabled = True
        if self._pool is None:
            return
        if not fenced:
            self.torch.cuda.synchronize(self.device)
        self._call = None
        if self._pool_bytes():
            # Autograd's generated forward/backward classes hold each other.
            gc.collect()
        if self._pool_bytes():
            self.torch.cuda.empty_cache()
            if self._pool_bytes():
                raise ContractError("retired HPO frame CUDA Graph still has private pool reservations")
        self._pool = None

    def close(self) -> None:
        # The stopped numerical owner calls close after its fence and after
        # clearing the frames that can still hold graph output aliases.
        # A stopped backward can leave a first leaf grad in a static slot.
        for parameter in self._new_grad_owners:
            parameter.grad = None
        self._new_grad_owners = ()
        self.retire(fenced=True)
        close_resources(self, [])

    def _pool_bytes(self) -> int:
        return sum(segment["total_size"] for segment in
                   self.torch.cuda.memory_snapshot(mempool_id=self._pool, include_traces=False))
