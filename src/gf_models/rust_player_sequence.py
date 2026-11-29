"""Service-thread custody for provisional own-decision temporal state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from gf_common.domain import ContractError
from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT
from gf_models.structured_config import (
    temporal_frame_width,
    temporal_window_size,
)

GameKey = tuple[str, str, str]
SeatKey = tuple[str, str, str, int, int, str]


@dataclass
class SeatState:
    position: int = 0
    revision: int = -1
    event_end: int = 0
    hidden: Any = None
    keys: Any = None
    values: Any = None
    projections: tuple[Any, ...] = ()


@dataclass
class PendingStep:
    key: SeatKey
    state: SeatState
    revision: int
    event_end: int
    hidden: Any = None
    projected: Any = None
    retain_projections: int = 0

    def scalar(self, network: Any, encoded: Any) -> Any:
        state = self.state
        if (width := temporal_window_size(network.config)) is not None:
            return _finite_window_step(network, encoded[None], [self], width)[0]
        if network.config.model_id == "transformer" and state.keys is None:
            state.keys, state.values = network._new_temporal_storage()
        context, self.hidden = network._temporal_step(
            encoded, state.position, state.hidden, state.keys, state.values)
        return context


class SequenceState:
    """Only an ordered native acknowledgement advances each participant cache."""

    def __init__(self) -> None:
        self.seats: dict[SeatKey, SeatState] = {}

    def stage(self, row: dict[str, Any], identity: dict[str, Any], network: Any) -> PendingStep:
        key: SeatKey = (identity["run"], identity["trial"], identity["game"],
                        identity["player"], identity["epoch"], identity["checkpoint"])
        state = self.seats.get(key)
        if state is None:
            state = SeatState()
        start, end = row["event_start"], row["event_end"]
        model = network.config
        if (identity["request"] != state.position or identity["revision"] <= state.revision
                or start != state.event_end or not 0 <= end - start <= model.event.max_interval
                or end > model.event.max_episode or row["event_length"] > end - start
                or state.position >= model.temporal.max_decisions):
            raise ContractError("native cached own-decision continuity or model limit mismatch")
        return PendingStep(key, state, identity["revision"], end)

    def accept(self, pending: list[PendingStep | None], accepted: list[bool]) -> None:
        for step, deliver in zip(pending, accepted, strict=True):
            if step is None or not deliver:
                continue
            state = step.state
            state.hidden = step.hidden
            if step.retain_projections:
                state.projections = (*state.projections, step.projected)[-step.retain_projections:]
            state.position += 1
            state.revision, state.event_end = step.revision, step.event_end
            self.seats[step.key] = state

    def retire_game(self, key: GameKey) -> None:
        for seat in [seat for seat in self.seats if seat[:3] == key]:
            del self.seats[seat]


def cache_bytes(model: Any) -> int:
    temporal = model.temporal
    if (width := temporal_window_size(model)) is not None:
        return 4 * (width - 1) * temporal_frame_width(model, layout=CORRECTED_CARD_INSTANCE_LAYOUT)
    hidden = 4 * temporal.num_layers * temporal.hidden_size
    if model.model_id == "gru":
        return hidden
    if model.model_id == "transformer":
        return 2 * temporal.max_decisions * hidden
    return 0


def pending_step_bytes(model: Any) -> int:
    if (width := temporal_window_size(model)) is not None and width > 1:
        return 4 * temporal_frame_width(model, layout=CORRECTED_CARD_INSTANCE_LAYOUT)
    return cache_bytes(model) if model.model_id == "gru" else 0


def finite_graph_history_bytes(model: Any, rows: int, width: int) -> tuple[int, int]:
    """Static inputs and separately built history operands, excluding pending rows."""
    vector = 4 * temporal_frame_width(model, layout=CORRECTED_CARD_INSTANCE_LAYOUT)
    prior = rows * (width - 1) * vector
    mask = rows * width
    # Stack with a PAD vector, then [B] length and remainder and [W] positions.
    staging = prior + max(vector if width > 1 else 0, mask + 8 * (2 * rows + width))
    return prior + mask, staging


def temporal_scratch(model: Any, *, rows: int, position: int, grouped: bool) -> tuple[int, int]:
    """Estimated extra peak and largest tensor beyond the frame/head lifetimes.

    Committed banks and independently retained GRU outputs are reserved by the
    collection. Group scratch includes only gathered inputs and batched outputs.
    """
    from gf_models.actor_cuda import _attention_scratch

    t = model.temporal
    vector = 4 * rows * t.hidden_size
    if (width := temporal_window_size(model)) is not None:
        operand = 4 * temporal_frame_width(model, layout=CORRECTED_CARD_INSTANCE_LAYOUT)
        current = rows * operand
        window = width * current
        prior = (width - 1) * current
        staged = window if width > 1 else 0
        hidden = 4 * rows * t.hidden_size
        # Current operands remain live while stack builds the prior and cat
        # builds the window. The fixed-shape diagnostic can also need the
        # separate masked window and index geometry.
        _, mask_build = finite_graph_history_bytes(model, rows, width)
        assemble = staged + prior
        mix = staged + window + 2 * hidden + 2 * rows * width
        return current + max(assemble, mask_build, mix), max(window, hidden, 8 * max(rows, width))
    stack = vector * t.num_layers
    if model.model_id == "gru":
        # Gathered old hidden and new batched hidden are live together. Each
        # no-cuDNN GRU cell holds input/hidden gates and their nonlinear output.
        geometry = 2 * stack if grouped else 0
        return geometry + 10 * vector, max(stack, 3 * vector)
    if model.model_id == "transformer":
        prefix = stack * (position + 1) if grouped else 0
        # Forced MATH SDPA materializes a scaled transposed K prefix for the
        # current layer while the old K/V and the score matrix remain live.
        scaled_key = vector * (position + 1)
        layer = rows * _attention_scratch(t.hidden_size, t.num_heads, t.feedforward_size,
            1, position + 1, scaled_key_bytes=scaled_key // rows)
        largest = max(prefix, scaled_key, 4 * rows * t.feedforward_size,
                      4 * rows * t.num_heads * (position + 1))
        return 2 * prefix + layer, largest
    return 0, 0


def grouped_step(network: Any, encoded: Any, steps: list[PendingStep]) -> Any:
    import torch

    if (width := temporal_window_size(network.config)) is not None:
        return _finite_window_step(network, encoded, steps, width)
    if network.config.model_id == "gru":
        t = network.config.temporal
        past = encoded.new_zeros((t.num_layers, len(encoded), t.hidden_size))
        for i, step in enumerate(steps):
            if step.state.hidden is not None:
                past[:, i:i + 1].copy_(step.state.hidden)
        context, hidden = network._temporal_step(encoded, 0, past)
        for i, step in enumerate(steps):
            step.hidden = hidden[:, i:i + 1].clone(memory_format=torch.contiguous_format)
        return context

    position = steps[0].state.position
    t = network.config.temporal
    shape = (t.num_layers, len(encoded), t.num_heads, position + 1, t.hidden_size // t.num_heads)
    keys, values = encoded.new_zeros(shape), encoded.new_zeros(shape)
    for i, step in enumerate(steps):
        if step.state.keys is None:
            step.state.keys, step.state.values = network._new_temporal_storage()
        if position:
            keys[:, i:i + 1, :, :position].copy_(step.state.keys[..., :position, :])
            values[:, i:i + 1, :, :position].copy_(step.state.values[..., :position, :])
    context, _ = network._temporal_step(encoded, position, keys=keys, values=values)
    for i, step in enumerate(steps):
        step.state.keys[..., position, :].copy_(keys[:, i:i + 1, :, position])
        step.state.values[..., position, :].copy_(values[:, i:i + 1, :, position])
    return context


def _history_prior(network: Any, steps: list[PendingStep], rows: int, width: int) -> Any:
    import torch

    keep = width - 1
    if not keep:
        return None
    features = temporal_frame_width(network.config, layout=CORRECTED_CARD_INSTANCE_LAYOUT)
    zero = network.frame_projection.weight.new_zeros(features)
    retained: list[Any] = []
    for step in steps:
        past = step.state.projections
        retained.extend([zero] * (keep - len(past)))
        retained.extend(past)
    retained.extend([zero] * ((rows - len(steps)) * keep))
    return torch.stack(retained).reshape(rows, keep, features)


def history_inputs(network: Any, steps: list[PendingStep], rows: int) -> dict[str, Any]:
    """Stage one complete fixed own-history bank, including invalid slots."""
    import torch

    width = temporal_window_size(network.config)
    assert width is not None
    weight = network.frame_projection.weight
    prior = _history_prior(network, steps, rows, width)
    inputs = {"graph_window_prior": prior} if prior is not None else {}
    lengths = [len(step.state.projections) + 1 for step in steps] + [0] * (rows - len(steps))
    lengths_tensor = torch.tensor(lengths, dtype=torch.long, device=weight.device)
    inputs["graph_window_mask"] = (torch.arange(width, device=weight.device)[None]
                                  >= width - lengths_tensor[:, None])
    return inputs


def detach_pending_projections(current: Any, steps: list[PendingStep], width: int) -> None:
    if width > 1:
        for index, step in enumerate(steps):
            # Neither a padded eager root nor a graph output may persist.
            step.projected = current[index].clone()
            step.retain_projections = width - 1


def _projected_window(current: Any, prior: Any) -> Any:
    import torch

    return current[:, None] if prior is None else torch.cat((prior, current[:, None]), dim=1)


def score_finite_graph(network: Any, raw: dict[str, Any]) -> tuple[Any, Any, Any, Any]:
    """Static tensor math. SequenceState and mutation stay outside capture."""
    from gf_models.rust_player_batch import score_batch_heads

    current, cards = network._encode_frame_operands(
        None, raw.__getitem__, fixed_event_indices=raw["last_event"],
    )
    actor_operands = network._prepare_batched_actor(raw, cards, project_single_chunk=True)
    window = _projected_window(current, raw.get("graph_window_prior"))
    context = network._mix_temporal_window(window, raw["graph_window_mask"])
    return (*score_batch_heads(network, raw, context, cards, actor_operands=actor_operands), current)


def _finite_window_step(network: Any, encoded: Any, steps: list[PendingStep], width: int) -> Any:
    detach_pending_projections(encoded, steps, width)
    if len(encoded) == len(steps):
        prior = _history_prior(network, steps, len(steps), width)
        return network._mix_temporal_window(_projected_window(encoded, prior))
    # Diagnostic callers with physical dummy rows retain the safe mask path.
    inputs = history_inputs(network, steps, len(encoded))
    current = _projected_window(encoded, inputs.get("graph_window_prior"))
    return network._mix_temporal_window(current, inputs["graph_window_mask"])
