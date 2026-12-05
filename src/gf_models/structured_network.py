"""Lazy structured actor/critic. Pure token APIs; no trainer, files or Simulator.

Current-weight prefix recomputation is detached; all suffix encoders remain in
one autograd graph. Inference caches are ephemeral, parameter-version checked,
and never form an authoritative learning input or a persisted latent format.
"""
from __future__ import annotations

import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from itertools import accumulate, pairwise
from typing import Any

from gf_common import structured_layout as legacy_layout_constants
from gf_common.domain import ContractError, integer
from gf_common.hpo_owned_tokens import _OwnedFrameTokens, _require_owned_endpoint
from gf_common.structured_layout import LEGACY_LAYOUT, StructuredLayout
from gf_common.structured_tokens import (
    CandidateTokens,
    FrameTokens,
    validate_candidate_tokens,
    validate_frame_tokens,
)
from gf_models.structured_config import (
    PACKED_CATEGORY_BITS,
    PARALLEL_SHORT_EVENTS,
    InferenceBindingV2,
    ModelConfigV2,
    ModelConfigV3,
    ModelConfigV4,
    ModelConfigV5,
    dimensions,
    packed_event_width,
    parameter_shapes,
    recorded_token_signature,
    resource_estimate,
    temporal_window_size,
    uses_parallel_window,
    validate_config,
)

# Historical exported aliases retain their exact legacy meaning.
ACTION_KINDS = legacy_layout_constants.ACTION_KINDS
CARD_CATEGORIES = legacy_layout_constants.CARD_CATEGORIES
EVENT_CATEGORIES = legacy_layout_constants.EVENT_CATEGORIES
SOURCES = legacy_layout_constants.SOURCES
STATE_CATEGORIES = legacy_layout_constants.STATE_CATEGORIES
STATE_WIDTH = legacy_layout_constants.STATE_WIDTH
TARGETS = legacy_layout_constants.TARGETS

@dataclass
class TemporalCache:
    model_identity: int
    parameter_versions: tuple[int, ...]
    position: int = 0
    past: Any = field(default=None, repr=False)
    owner: tuple[int, str] | None = None
    revision: int = -1
    event_end: int = 0
    keys: Any = field(default=None, repr=False)
    values: Any = field(default=None, repr=False)
    frame_binding: Any = field(default=None, repr=False)

    def reset(self) -> None:
        """Start a fresh participant episode without reallocating owned storage."""
        for buffer in (self.keys, self.values, self.past):
            if buffer is not None:
                buffer.zero_()
        self.position, self.owner, self.revision, self.event_end = 0, None, -1, 0


def make_network(model: ModelConfigV2 | ModelConfigV3 | ModelConfigV4, seed: int,
                 binding: InferenceBindingV2 | None = None, *, layout: StructuredLayout = LEGACY_LAYOUT) -> Any:
    layout_options: dict[str, Any] = {} if layout is LEGACY_LAYOUT else {"layout": layout}
    validate_config(model, layout=layout)
    runtime_binding = InferenceBindingV2() if binding is None else binding
    resource_estimate(model, runtime_binding, **layout_options)  # BEFORE Torch import / parameter allocation.
    integer(seed, 0, 2**63 - 1)
    from gf_models.torch_runtime import torch_runtime
    torch = torch_runtime(runtime_binding.device)
    nn, functional = torch.nn, torch.nn.functional
    base: Any = nn.Module
    d = dimensions(model, layout=layout)
    window_size = temporal_window_size(model)
    parallel = uses_parallel_window(model)
    current_frame_mlp = model.model_id == "mlp" and window_size is None

    def activate(value: Any, activation: str) -> Any:
        return value.tanh() if activation == "tanh" else value.relu()

    def mlp(widths: tuple[int, ...], final_relu: bool = False, activation: str = "relu") -> Any:
        layers = []
        for index, (source, target) in enumerate(pairwise(widths)):
            layers.append(nn.Linear(source, target))
            if index < len(widths) - 2 or final_relu:
                layers.append(nn.Tanh() if activation == "tanh" else nn.ReLU())
        return nn.Sequential(*layers)

    @contextmanager
    def no_cudnn() -> Iterator[None]:
        # Avoid cudnn.flags: Torch2.14 mixes its legacy TF32 getter with
        # the required new IEEE precision API even for CPU execution.
        enabled = torch.backends.cudnn.enabled
        try:
            torch.backends.cudnn.enabled = False
            yield
        finally:
            torch.backends.cudnn.enabled = enabled

    class AttentionLayer(base):
        def __init__(self, width: int, heads: int, feedforward: int, activation: str = "relu") -> None:
            super().__init__()
            self.width, self.heads = width, heads
            self.activation = activation
            self.query, self.key, self.value, self.output = (nn.Linear(width, width) for _ in range(4))
            self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
            self.feedforward1, self.feedforward2 = nn.Linear(width, feedforward), nn.Linear(feedforward, width)

        def projections(self, x: Any) -> tuple[Any, Any, Any]:
            normalized = self.norm1(x)
            return tuple(layer(normalized).reshape(x.shape[0], x.shape[1], self.heads,
                         self.width // self.heads).transpose(1, 2)
                         for layer in (self.query, self.key, self.value))

        def attend(self, query: Any, key: Any, value: Any, allowed: Any = None) -> Any:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            with sdpa_kernel(SDPBackend.MATH):
                attended = functional.scaled_dot_product_attention(query, key, value, attn_mask=allowed,
                                                                   dropout_p=0., is_causal=False)
            return attended.transpose(1, 2).contiguous().reshape(query.shape[0], query.shape[2], self.width)

        def finish(self, x: Any, attended: Any) -> Any:
            x = x + self.output(attended)
            return x + self.feedforward2(activate(self.feedforward1(self.norm2(x)), self.activation))

        def forward(self, x: Any, valid: Any, past: Any = None,
                    offset: int = 0, causal: bool = False) -> tuple[Any, Any]:
            query, key, value = self.projections(x)
            if past is not None:
                key, value = torch.cat((past[0], key), 2), torch.cat((past[1], value), 2)
            allowed = valid[:, None, None, :].expand(-1, 1, x.shape[1], -1)
            if causal:
                query_positions = offset + torch.arange(x.shape[1], device=x.device)
                key_positions = torch.arange(key.shape[2], device=x.device)
                allowed = allowed & (key_positions[None, :] <= query_positions[:, None])[None, None]
            x = self.finish(x, self.attend(query, key, value, allowed))
            return x.masked_fill(~valid[:, offset:offset + x.shape[1], None], 0), (key, value)

        def step(self, x: Any, keys: Any, values: Any, position: int) -> Any:
            query, key, value = self.projections(x)
            keys[:, :, position:position + 1].copy_(key)
            values[:, :, position:position + 1].copy_(value)
            # One query attends exactly the written past/current prefix. There
            # is no future storage in these views and no offset-zero causal mask.
            return self.finish(x, self.attend(query, keys[:, :, :position + 1],
                                               values[:, :, :position + 1]))

    def event_coefficients(lengths: Any, extent: int, dtype: Any) -> tuple[Any, Any, Any]:
        count = lengths[:, None].to(dtype)
        order = torch.arange(extent, device=lengths.device, dtype=dtype)
        valid = order < count
        mean = valid.to(dtype) / count.clamp_min(1)
        position = (2 * order / (count - 1).clamp_min(1) - 1).masked_fill(count <= 1, 0)
        return torch.stack((mean, mean * position), dim=1), valid, count

    class ActorCritic(base):
        def __init__(self) -> None:
            super().__init__()
            self.config, self.binding = model, runtime_binding
            self._measure_input_packing = False
            self._input_packing_seconds = 0.
            self._packed_hpo_category_offsets: dict[tuple[int, ...], Any] | None = None
            self._packed_hpo_frame_graph: Any = None
            self._hpo_final_probe = False
            self.state_encoder = (mlp((layout.state_width,
                                       *model.state.hidden_sizes, model.state.output_size), True, model.state.activation)
                                  if model.state.kind == "mlp" else nn.Identity())
            if parallel:
                shifts = torch.arange(PACKED_CATEGORY_BITS)
                indices = torch.arange(1 << PACKED_CATEGORY_BITS)[:, None]
                self.register_buffer("_packed_category_bits", ((indices >> shifts) & 1).float(),
                                     persistent=False)
                coefficients, _, _ = event_coefficients(
                    torch.arange(PARALLEL_SHORT_EVENTS + 1), PARALLEL_SHORT_EVENTS, torch.float32,
                )
                self.register_buffer("_parallel_event_coefficients", coefficients, persistent=False)
            else:
                self.definition_embedding = nn.Embedding(len(layout.card_categories[0]) + 2, model.card.definition_embedding, padding_idx=0)
                self.ability_embedding = nn.Embedding(len(layout.card_categories[1]) + 2, model.card.ability_embedding, padding_idx=0)
            self.card_encoder = nn.Linear(d["card_input"], model.card.output_size)
            if model.hand.kind != "direct":
                self.hand_encoder = mlp((model.card.output_size, *model.hand.hidden_sizes, model.hand.latent_size), True, model.hand.activation)
            if model.hand.kind == "attention":
                self.hand_attention = nn.ModuleList([AttentionLayer(model.card.output_size, model.hand.attention_heads,
                                                                    model.hand.attention_feedforward, model.hand.activation)
                                                    for _ in range(model.hand.attention_layers)])
            if not parallel:
                self.event_encoder = nn.GRU(layout.event_width, model.event.hidden_size, model.event.num_layers,
                                            batch_first=True)
            self.frame_projection = nn.Linear(d["frame"] * (window_size or 1), model.temporal.hidden_size)
            if (current_frame_mlp or parallel) and model.temporal.num_layers > 1:
                self.temporal_dense = mlp((model.temporal.hidden_size,) * model.temporal.num_layers,
                                          True, model.temporal.activation)
            if model.model_id == "gru":
                self.temporal = nn.GRU(model.temporal.hidden_size, model.temporal.hidden_size,
                                       model.temporal.num_layers, batch_first=True)
            elif model.model_id == "transformer":
                self.temporal = nn.ModuleList([AttentionLayer(model.temporal.hidden_size, model.temporal.num_heads,
                                                             model.temporal.feedforward_size, model.temporal.activation)
                                              for _ in range(model.temporal.num_layers)])
            self.actor = mlp((d["actor"], *model.heads.actor_hidden_sizes, 1), activation=model.heads.activation)
            self.critic = mlp((model.temporal.hidden_size, *model.heads.critic_hidden_sizes, 1), activation=model.heads.activation)
            if isinstance(model, ModelConfigV5):
                return
            positions = torch.arange(model.temporal.max_decisions, dtype=torch.float32)[:, None]
            frequencies = torch.exp(torch.arange(0, model.temporal.hidden_size, 2, dtype=torch.float32)
                                    * (-math.log(10000.) / model.temporal.hidden_size))
            angles = positions * frequencies
            pe = torch.empty((model.temporal.max_decisions, model.temporal.hidden_size))
            pe[:, 0::2] = angles.sin()
            pe[:, 1::2] = angles[:, :model.temporal.hidden_size // 2].cos()
            self.register_buffer("positions", pe, persistent=False)

        @property
        def layout(self) -> StructuredLayout:
            return layout

        @property
        def device(self) -> Any:
            return self.frame_projection.weight.device

        def _begin_packing_timing(self) -> None:
            if torch.is_grad_enabled() or self._measure_input_packing:
                raise ContractError("packing timing is participant-inference only")
            self._input_packing_seconds = 0.
            self._measure_input_packing = True

        def _end_packing_timing(self) -> float:
            self._measure_input_packing = False
            return self._input_packing_seconds * 1000

        def _tensor(self, values: Any, *, dtype: Any = None, device: Any = None) -> Any:
            if self._hpo_final_probe:
                return torch.tensor(values, dtype=dtype, device='cpu').to(
                    self.device if device is None else device, non_blocking=True)
            if not self._measure_input_packing:
                return torch.tensor(values, dtype=dtype, device=self.device if device is None else device)
            started = time.perf_counter()
            try:
                return torch.tensor(values, dtype=dtype, device=self.device if device is None else device)
            finally:
                # Host wall time for raw construction/copy submission. CUDA
                # allocation/transfers may wait prior stream work; this is not
                # a measurement of isolated H2D or GPU kernel durations.
                self._input_packing_seconds += time.perf_counter() - started

        def _float(self, values: Any) -> Any:
            raw = self._tensor(values, dtype=torch.float32, device=self.device)
            return self._float_tensor(raw)

        def _float_tensor(self, raw: Any) -> Any:
            return raw.sign() * raw.abs().log1p()

        def _onehot(self, values: Any, categories: tuple[tuple[str, ...], ...]) -> Any:
            raw = self._tensor(values, dtype=torch.long, device=self.device)
            return self._onehot_tensor(raw, categories)

        def _one_hot_float(self, raw: Any, width: int, *, _packed_hpo_mlp: bool = False) -> Any:
            if _packed_hpo_mlp:
                result = raw.new_zeros((*raw.shape, width), dtype=torch.float32)
                return result.scatter_(-1, raw.unsqueeze(-1), 1.)
            return functional.one_hot(raw, width).float()

        @contextmanager
        def _packed_hpo_categories(self) -> Iterator[None]:
            families = (layout.state_categories, layout.card_categories, layout.card_categories[2:],
                        layout.event_categories)
            widths = {tuple(len(vocabulary) + 2 for vocabulary in family) for family in families}
            self._packed_hpo_category_offsets = {
                width: torch.tensor(tuple(accumulate((0, *width[:-1]))), dtype=torch.long, device=self.device)
                for width in widths
            }
            try:
                yield
            finally:
                self._packed_hpo_category_offsets = None

        def _onehot_tensor(self, raw: Any, categories: Any, *, _packed_hpo_mlp: bool = False) -> Any:
            if _packed_hpo_mlp and (offsets := self._packed_hpo_category_offsets) is not None:
                widths = tuple(len(vocabulary) + 2 for vocabulary in categories)
                indices = raw + offsets[widths]
                # Disjoint vocabulary intervals reproduce the concatenated one-hot columns.
                result = raw.new_zeros((*raw.shape[:-1], sum(widths)), dtype=torch.float32)
                return result.scatter_(-1, indices, 1.)
            return torch.cat([
                self._one_hot_float(raw[..., index], len(vocabulary) + 2, _packed_hpo_mlp=_packed_hpo_mlp)
                for index, vocabulary in enumerate(categories)
            ], -1)

        def encode_frame(self, tokens: FrameTokens) -> tuple[Any, Any]:
            validate_frame_tokens(tokens, layout=layout)
            if tokens.aggregate_window != model.event.aggregate_window or tokens.recipe_signature != recorded_token_signature(model, layout=layout):
                raise ContractError("aggregate window recipe mismatch")
            if len(tokens.interval_numerics) > model.event.max_interval:
                raise ContractError("configured interval event limit exceeded")
            return self._encode_frame_calculate(tokens)

        def _encode_owned_frame(self, tokens: Any) -> tuple[Any, Any]:
            if type(tokens) is not _OwnedFrameTokens:
                raise ContractError('private sealed frame required')
            tokens._require_live()
            return self._encode_frame_calculate(tokens)

        def _frame_operand_values(self, tokens: Any, name: str) -> Any:
            if name == "opponent_mask":
                return [value != 0 for value in tokens.opponent_learned]
            if name == "card_category_suffix":
                return (tokens.card_categories[:, 2:] if hasattr(tokens.card_categories, "shape") else
                        tuple(row[2:] for row in tokens.card_categories))
            if name == "card_order":
                return tuple(row[layout.card_numeric_fields.index(layout.order_field)] for row in tokens.card_numerics)
            return getattr(tokens, name)

        def _frame_tensor_operand(self, tokens: Any, name: str) -> Any:
            categories = {"state_categories", "opponent_learned", "card_categories", "card_category_suffix", "interval_categories"}
            return self._tensor(self._frame_operand_values(tokens, name), dtype=(torch.long if name in categories else
                torch.bool if name == "card_mask" else torch.float32), device=self.device)

        def _encode_frame_calculate(self, tokens: Any) -> tuple[Any, Any]:
            # Lazy operands preserve original raw construction/copy/enqueue
            # expression order, including separate mask/category/order copies.
            return self._encode_frame_operands(tokens, lambda name: self._frame_tensor_operand(tokens, name))

        def _prepare_packed_frame(self, raw: Any, lengths: Any) -> tuple[Any, Any, Any, Any]:
            bits = self._packed_category_bits
            state = raw("state_numerics").asinh()
            card_categories = raw("card_categories")
            card_mask = raw("card_mask")
            excluded = ~card_mask[..., None]
            cards = torch.cat((raw("card_numerics").asinh(), raw("card_present"),
                               bits[card_categories].flatten(-2)), dim=-1).masked_fill_(excluded, 0)
            membership = self._one_hot_float(
                card_categories[..., layout.membership_index],
                len(layout.card_categories[layout.membership_index]) + 2, _packed_hpo_mlp=True,
            )
            metadata = torch.cat((membership, card_mask[..., None].to(state.dtype),
                                  raw("card_order").asinh()[..., None]), dim=-1).masked_fill_(excluded, 0)
            interval = raw("interval_numerics")
            extent = interval.shape[1]
            if extent:
                if extent <= PARALLEL_SHORT_EVENTS:
                    coefficients = self._parallel_event_coefficients[..., :extent].index_select(0, lengths)
                    valid = coefficients[:, 0] != 0
                    count = lengths[:, None].to(interval.dtype)
                else:
                    coefficients, valid, count = event_coefficients(lengths, extent, interval.dtype)
                inputs = torch.cat((interval.asinh(), raw("interval_present"),
                                    bits[raw("interval_categories")].flatten(-2)), dim=-1)
                inputs.masked_fill_(~valid[..., None], 0)
                interval_features = torch.bmm(coefficients, inputs).flatten(1)
                interval_summary = torch.cat((interval_features, count.asinh()), dim=-1)
            else:
                interval_summary = state.new_zeros((state.shape[0], 2 * packed_event_width(layout) + 1))
            context = torch.cat((state, raw("state_present"), bits[raw("state_categories")].flatten(-2),
                                 raw("state_category_present"), bits[raw("opponent_learned")].flatten(-2),
                                 raw("history").asinh(), interval_summary), dim=-1)
            return context, cards, metadata, card_mask

        def _encode_prepared_frame(self, prepared: tuple[Any, Any, Any, Any]) -> tuple[Any, Any]:
            fixed, inputs, metadata, mask = prepared
            cards = activate(self.card_encoder(inputs), model.card.activation).masked_fill(~mask[..., None], 0)
            presence = fixed.new_ones((fixed.shape[0], 1))
            return torch.cat((fixed, cards.flatten(-2), presence), dim=-1), torch.cat((cards, metadata), dim=-1)

        def _encode_fixed_frame_operands(self, raw: Any, batched: bool, *,
                                         _packed_hpo_mlp: bool = False) -> tuple[Any, Any, Any]:
            state_input = torch.cat((self._float_tensor(raw("state_numerics")),
                                     raw("state_present"),
                                     self._onehot_tensor(raw("state_categories"), layout.state_categories,
                                                         _packed_hpo_mlp=_packed_hpo_mlp),
                                     raw("state_category_present"),
                                     self._one_hot_float(raw("opponent_learned"),
                                                         len(layout.card_categories[0]) + 2,
                                                         _packed_hpo_mlp=_packed_hpo_mlp).flatten(-2)), -1)
            # PAD opponent slots have no representation; category0 is not a fact.
            opponent_width = len(layout.card_categories[0]) + 2
            state_input[..., -18 * opponent_width:] *= raw("opponent_mask").repeat_interleave(opponent_width, dim=-1)
            state = self.state_encoder(state_input)
            cats = raw("card_categories")
            numbers = torch.cat((self._float_tensor(raw("card_numerics")),
                                 raw("card_present")), -1)
            card_input = torch.cat((self.definition_embedding(cats[..., 0]), self.ability_embedding(cats[..., 1]),
                                    self._onehot_tensor(raw("card_category_suffix"), layout.card_categories[2:],
                                                        _packed_hpo_mlp=_packed_hpo_mlp), numbers), -1)
            mask = raw("card_mask")
            cards = activate(self.card_encoder(card_input), model.card.activation).masked_fill(~mask[..., None], 0)
            source = self._one_hot_float(cats[..., layout.membership_index],
                                         len(layout.card_categories[layout.membership_index]) + 2,
                                         _packed_hpo_mlp=_packed_hpo_mlp).masked_fill(~mask[..., None], 0)
            order = self._float_tensor(raw("card_order"))[..., None]
            actor_cards = torch.cat((cards, source, mask.float()[..., None], order), -1)
            if model.hand.kind == "direct":
                hand = torch.cat((self._onehot_tensor(raw("card_categories"), layout.card_categories,
                                                     _packed_hpo_mlp=_packed_hpo_mlp), numbers), -1)
                hand = hand.masked_fill(~mask[..., None], 0).flatten(-2)
            else:
                hand_cards = cards if batched else cards[None]
                if model.hand.kind == "attention":
                    for layer in self.hand_attention:
                        hand_cards, _ = layer(hand_cards, mask if batched else mask[None])
                latent = self.hand_encoder(hand_cards if batched else hand_cards[0]).masked_fill(~mask[..., None], 0)
                if model.hand.pooling == "sum":
                    hand = latent.sum(-2)
                elif model.hand.pooling == "mean":
                    hand = latent.sum(-2) / (mask.sum(-1).clamp_min(1)[..., None] if batched else mask.sum().clamp_min(1))
                else:
                    hand = latent.masked_fill(~mask[..., None], -torch.inf).max(-2).values
                    hand = torch.where(mask.any(-1)[..., None] if batched else mask.any(), hand, torch.zeros_like(hand))
            return state, hand, actor_cards

        def _encode_frame_operands(self, tokens: Any, raw: Any, *, batch_lengths: Any = None,
                                   fixed_event_indices: Any = None,
                                   _packed_hpo_mlp: bool = False) -> tuple[Any, Any]:
            if parallel:
                if fixed_event_indices is not None:
                    return self._encode_prepared_frame(self._prepare_packed_frame(raw, fixed_event_indices + 1))
                if batch_lengths is not None:
                    return self._encode_prepared_frame(self._prepare_packed_frame(raw, raw("event_lengths")))
                lengths = torch.full((1,), len(tokens.interval_numerics), dtype=torch.long, device=self.device)
                context, cards = self._encode_prepared_frame(
                    self._prepare_packed_frame(lambda name: raw(name).unsqueeze(0), lengths))
                return context[0], cards[0]
            batched = batch_lengths is not None or fixed_event_indices is not None
            graph = self._packed_hpo_frame_graph if _packed_hpo_mlp else None
            if graph is not None and graph.ready:
                state, hand, actor_cards = graph.run(self, raw)
            else:
                state, hand, actor_cards = self._encode_fixed_frame_operands(
                    raw, batched, _packed_hpo_mlp=_packed_hpo_mlp,
                )
            if fixed_event_indices is not None:
                if raw("interval_numerics").shape[1]:
                    event_input = torch.cat((self._float_tensor(raw("interval_numerics")),
                        raw("interval_present"), self._onehot_tensor(raw("interval_categories"), layout.event_categories)), -1)
                    with no_cudnn():
                        sequence, _ = self.event_encoder(event_input)
                    event = sequence.gather(1, fixed_event_indices[:, None, None].expand(
                        -1, 1, model.event.hidden_size)).squeeze(1)
                else:
                    event = torch.zeros((fixed_event_indices.shape[0], model.event.hidden_size), device=self.device)
            elif batched:
                event = torch.zeros((len(batch_lengths), model.event.hidden_size), device=self.device)
                positive = [index for index, length in enumerate(batch_lengths) if length]
                if positive:
                    lengths = [batch_lengths[index] for index in positive]
                    if self._hpo_final_probe:
                        # The ordinary unsorted pack transfers sort indices
                        # with a stream fence. Use the same CPU sort and
                        # scatter the sorted GRU result back only once.
                        lengths, order = torch.sort(torch.tensor(lengths, device='cpu'), descending=True)
                        positive = torch.tensor(positive, device='cpu')[order].to(self.device, non_blocking=True)
                    event_input = torch.cat((self._float_tensor(raw("interval_numerics")[positive]),
                        raw("interval_present")[positive],
                        self._onehot_tensor(raw("interval_categories")[positive], layout.event_categories,
                                            _packed_hpo_mlp=_packed_hpo_mlp)), -1)
                    packed = nn.utils.rnn.pack_padded_sequence(event_input, lengths, batch_first=True,
                        enforce_sorted=self._hpo_final_probe)
                    with no_cudnn():
                        _, hidden = self.event_encoder(packed)
                    active = positive if self._hpo_final_probe else torch.tensor(positive, device=self.device)
                    event = event.index_copy(0, active, hidden[-1])
            elif len(tokens.interval_numerics):
                event_input = torch.cat((self._float_tensor(raw("interval_numerics")),
                                         raw("interval_present"),
                                         self._onehot_tensor(raw("interval_categories"), layout.event_categories)), -1)
                with no_cudnn():
                    _, hidden = self.event_encoder(event_input[None])
                event = hidden[-1, 0]
            else:
                event = torch.zeros(model.event.hidden_size, device=self.device)
            frame = torch.cat((state, hand, event, self._float_tensor(raw("history"))), -1)
            projected = activate(self.frame_projection(frame), model.temporal.activation)
            if current_frame_mlp and model.temporal.num_layers > 1:
                projected = self.temporal_dense(projected)
            return projected, actor_cards

        def _mix_temporal_window(self, projected: Any, valid: Any = None) -> Any:
            values = projected if valid is None else projected.masked_fill(~valid[..., None], 0)
            context = activate(self.frame_projection(values.flatten(1)), model.temporal.activation)
            return self.temporal_dense(context) if model.temporal.num_layers > 1 else context

        def _mix_unpadded_history(self, projected: Any, width: int) -> Any:
            missing = width - projected.shape[-2]
            windows = functional.pad(projected, (0, 0, missing, 0)) if missing else projected
            valid = (torch.arange(width, device=projected.device)[None] >= missing).expand(windows.shape[0], -1)
            return self._mix_temporal_window(windows, valid)

        def encode_temporal(self, frames: Any, past: Any = None, offset: int = 0) -> tuple[Any, Any]:
            if window_size is not None:
                raise ContractError("finite-window mixer returns only the current endpoint")
            batched = frames.ndim == 3
            length = frames.shape[-2]
            integer(offset, 0, model.temporal.max_decisions)
            if not 0 < length or offset + length > model.temporal.max_decisions:
                raise ContractError("own-decision history limit exceeded")
            if model.model_id == "mlp":
                return frames, None
            if model.model_id == "gru":
                with no_cudnn():
                    output, hidden = self.temporal(frames if batched else frames[None], past)
                return output if batched else output[0], hidden
            x = (frames if batched else frames[None]) + self.positions[offset:offset + length][None]
            valid = torch.ones((frames.shape[0] if batched else 1, offset + length), dtype=torch.bool, device=self.device)
            caches = []
            for index, layer in enumerate(self.temporal):
                x, cache = layer(x, valid, None if past is None else past[index], offset, True)
                caches.append(cache)
            return x if batched else x[0], tuple(caches)

        def encode_history(self, frames: tuple[FrameTokens, ...] | list[FrameTokens],
                           suffix_length: int | None = None) -> tuple[Any, Any]:
            integer(len(frames), 1, model.temporal.max_decisions)
            suffix_length = len(frames) if suffix_length is None else suffix_length
            integer(suffix_length, 1, len(frames))
            for index, frame in enumerate(frames):
                validate_frame_tokens(frame, layout=layout)
                if (frame.aggregate_window != model.event.aggregate_window or frame.recipe_signature != recorded_token_signature(model, layout=layout)
                        or len(frame.interval_numerics) > model.event.max_interval):
                    raise ContractError("historical frame window/interval cap mismatch")
                if frame.event_end > model.event.max_episode:
                    raise ContractError("configured episode event cap exceeded")
                if index and ((frame.actor, frame.episode) != (frames[0].actor, frames[0].episode)
                        or frame.revision <= frames[index - 1].revision
                        or frame.event_start != frames[index - 1].event_end):
                    raise ContractError("own-decision history continuity mismatch")
            if frames[0].event_start != 0:
                raise ContractError("full own-decision history must start at first event interval")
            admitted_frames = frames if window_size is None else frames[-window_size:]
            admitted_suffix = suffix_length if window_size is None else len(admitted_frames)
            resource_estimate(model, runtime_binding, decisions=len(admitted_frames),
                              interval_events=max(len(frame.interval_numerics) for frame in admitted_frames),
                              candidates=1, suffix_decisions=admitted_suffix if torch.is_grad_enabled() else 1,
                              **layout_options)
            return self._encode_history_calculate(frames, suffix_length, self.encode_frame)

        def _encode_history_calculate(self, frames: Any, suffix_length: int, encode_frame: Any) -> tuple[Any, Any]:
            if window_size is not None:
                encoded = [encode_frame(frame) for frame in frames[-window_size:]]
                projected = torch.stack([value[0] for value in encoded])
                return self._mix_unpadded_history(projected[None], window_size)[0], encoded[-1][1]
            if current_frame_mlp:
                # Historical frames are validated above, but MLP consumes only
                # the current detailed state/hand/interval/aggregate observation.
                return encode_frame(frames[-1])
            prefix = len(frames) - suffix_length
            past = None
            if prefix and model.model_id != "mlp":
                with torch.no_grad():
                    prefix_frames = torch.stack([encode_frame(frame)[0] for frame in frames[:prefix]])
                    _, past = self.encode_temporal(prefix_frames)
            # Encode all suffix frames with gradients, including the endpoint's
            # shared cards used by the actor; no detached saved latent shortcut.
            encoded = [encode_frame(frame) for frame in frames[prefix:]]
            output, _ = self.encode_temporal(torch.stack([value[0] for value in encoded]), past, prefix)
            return output[-1], encoded[-1][1]

        def _new_temporal_storage(self) -> tuple[Any, Any]:
            if model.model_id != "transformer":
                return None, None
            shape = (model.temporal.num_layers, 1, model.temporal.num_heads,
                     model.temporal.max_decisions,
                     model.temporal.hidden_size // model.temporal.num_heads)
            return (torch.zeros(shape, dtype=torch.float32, device=self.device),
                    torch.zeros(shape, dtype=torch.float32, device=self.device))

        def new_cache(self) -> TemporalCache:
            # Admission precedes allocating either fixed-capacity buffer.
            resource_estimate(model, runtime_binding, **layout_options)
            cache = TemporalCache(id(self), tuple(parameter._version for parameter in self.parameters()))
            cache.keys, cache.values = self._new_temporal_storage()
            if window_size is not None:
                cache.frame_binding = (self.device, self.frame_projection.weight.dtype)
            return cache

        def _temporal_step(self, encoded: Any, position: int, past: Any = None,
                           keys: Any = None, values: Any = None) -> tuple[Any, Any]:
            # One scalar frame or a fixed-width group, with validated storage.
            batched = encoded.ndim == 2
            x = encoded[:, None] if batched else encoded[None, None]
            if window_size is not None:
                if past is not None:
                    x = torch.cat((past if batched else past[None], x), dim=1)
                context = self._mix_unpadded_history(x, window_size)
                if window_size == 1:
                    previous = None
                else:
                    first = max(0, x.shape[1] - window_size + 1)
                    tail = x[:, first:] if batched else x[0, first:]
                    previous = tail.clone() if first else tail
                return (context if batched else context[0]), previous
            if model.model_id == "transformer":
                x = x + self.positions[position:position + 1][None]
                for index, layer in enumerate(self.temporal):
                    x = layer.step(x, keys[index], values[index], position)
            else:
                x, past = self.encode_temporal(x, past, position)
            context = x[:, 0]
            return (context if batched else context[0]), past

        def step(self, frame: FrameTokens, cache: TemporalCache) -> tuple[Any, Any]:
            if frame.recipe_signature != recorded_token_signature(model, layout=layout):
                raise ContractError('cache frame aggregate recipe mismatch')
            if (cache.model_identity != id(self)
                    or cache.parameter_versions != tuple(parameter._version for parameter in self.parameters())
                    or window_size is not None
                    and cache.frame_binding != (self.device, self.frame_projection.weight.dtype)):
                raise ContractError("stale/foreign inference cache")
            if torch.is_grad_enabled():
                raise ContractError("inference cache requires no_grad")
            integer(cache.position, 0, model.temporal.max_decisions - 1)
            if frame.event_end > model.event.max_episode:
                raise ContractError("configured episode event cap exceeded")
            if cache.position == 0 and frame.event_start != 0:
                raise ContractError("cache must start at first own-decision interval")
            if (cache.owner is not None and ((frame.actor, frame.episode) != cache.owner
                    or frame.revision <= cache.revision or frame.event_start != cache.event_end)):
                raise ContractError("cached own-decision continuity mismatch")
            if model.model_id == "transformer" and (cache.keys is None or cache.values is None
                    or cache.keys.device != self.device or cache.values.device != self.device):
                raise ContractError("missing/foreign Transformer cache storage")
            encoded, cards = self.encode_frame(frame)
            if window_size is not None and cache.position == 0:
                cache.past = None
            context, cache.past = self._temporal_step(
                encoded, cache.position, cache.past, cache.keys, cache.values)
            cache.position += 1
            cache.owner, cache.revision, cache.event_end = (frame.actor, frame.episode), frame.revision, frame.event_end
            return context, cards

        def _candidate_features(self, tokens: CandidateTokens) -> Any:
            return self._candidate_feature_operands(lambda name: self._tensor(getattr(tokens, name),
                dtype=torch.float32 if name in ("numerics", "present") else None, device=self.device))

        def _candidate_feature_operands(self, raw: Any, *, _packed_hpo_mlp: bool = False) -> Any:
            kinds = self._one_hot_float(raw("kinds"), len(layout.action_kinds) + 2, _packed_hpo_mlp=_packed_hpo_mlp)
            targets = self._one_hot_float(raw("targets"), len(layout.targets) + 2, _packed_hpo_mlp=_packed_hpo_mlp)
            return torch.cat((kinds, targets, self._float_tensor(raw("numerics")), raw("present")), -1)

        def _references(self, tokens: CandidateTokens, start: int, end: int) -> Any:
            rows = [list(tokens.slots[tokens.offsets[index]:tokens.offsets[index + 1]]) for index in range(start, end)]
            return self._tensor([row + [18] * (model.max_positions - len(row)) for row in rows],
                                dtype=torch.long, device=self.device)

        def dense_logits(self, context: Any, cards: Any, tokens: CandidateTokens) -> Any:
            if tokens.recipe_signature != recorded_token_signature(model, layout=layout):
                raise ContractError('actor candidate aggregate recipe mismatch')
            # The reference materializes all rows. Its admission uses that full
            # width, never the production factorized chunk reservation.
            resource_estimate(model, replace(runtime_binding, candidate_chunk=len(tokens.kinds)),
                              decisions=1, interval_events=0, candidates=len(tokens.kinds), **layout_options)
            refs = self._references(tokens, 0, len(tokens.kinds))
            padded = torch.cat((cards, torch.zeros_like(cards[:1])), 0)
            dense = torch.cat((context[None].expand(len(tokens.kinds), -1), self._candidate_features(tokens),
                               padded[refs].flatten(1)), -1)
            return self.actor(dense).squeeze(-1)

        def factorized_logits(self, context: Any, cards: Any, tokens: CandidateTokens,
                              chunk_size: int | None = None, checkpoint: bool = True, *, _operands: Any = None) -> Any:
            if tokens.recipe_signature != recorded_token_signature(model, layout=layout):
                raise ContractError('actor candidate aggregate recipe mismatch')
            chunk_size = runtime_binding.candidate_chunk if chunk_size is None else chunk_size
            integer(chunk_size, 1, 65536)
            resource_estimate(model, replace(runtime_binding, candidate_chunk=chunk_size),
                              decisions=1, interval_events=0, candidates=len(tokens.kinds), **layout_options)
            first = self.actor[0]
            width = model.temporal.hidden_size
            shared = functional.linear(context, first.weight[:, :width], first.bias)
            features = (self._candidate_features(tokens) if _operands is None else
                self._candidate_feature_operands(lambda name: _operands[name][0]))
            candidate_width = features.shape[1]
            card_weights = first.weight[:, width + candidate_width:].reshape(first.out_features, model.max_positions, d["card_actor"]).permute(1, 0, 2)
            projection = torch.einsum("phd,sd->psh", card_weights, cards)
            projection = torch.cat((projection, torch.zeros_like(projection[:, :1])), 1)
            positions = torch.arange(model.max_positions, device=self.device)[None]
            numeric_weights = first.weight[:, width:width + candidate_width]

            logits = []
            for start in range(0, len(tokens.kinds), chunk_size):
                end = min(len(tokens.kinds), start + chunk_size)
                refs = (self._references(tokens, start, end) if _operands is None else _operands["references"][0,start:end])
                args = (shared, projection, features[start:end], refs, numeric_weights, positions)
                if checkpoint and torch.is_grad_enabled():
                    from torch.utils.checkpoint import checkpoint as recompute
                    logits.append(recompute(self._candidate_chunk_calculate, *args, use_reentrant=False))
                else:
                    logits.append(self._candidate_chunk_calculate(*args))
            return torch.cat(logits)

        def _candidate_chunk_calculate(self, shared_arg: Any, projection_arg: Any, feature_arg: Any,
                                       refs_arg: Any, weight_arg: Any, positions: Any) -> Any:
            x = shared_arg.unsqueeze(-2) + (
                feature_arg if weight_arg is None else functional.linear(feature_arg, weight_arg)
            )
            x = x + (projection_arg[positions, refs_arg].sum(1) if projection_arg.ndim == 3 else
                projection_arg[torch.arange(projection_arg.shape[0], device=self.device)[:, None, None], positions, refs_arg].sum(-2))
            return self.actor[1:](x).squeeze(-1)

        def distribution(self, context: Any, cards: Any, tokens: CandidateTokens,
                         mask: Any = None, *, dense: bool = False, chunk_size: int | None = None,
                         _operands: Any = None) -> tuple[Any, Any]:
            logits = (self.dense_logits(context, cards, tokens) if dense else
                      self.factorized_logits(context, cards, tokens, chunk_size, _operands=_operands))
            if mask is not None:
                if (mask.dtype != torch.bool or tuple(mask.shape) != tuple(logits.shape)
                        or (not self._hpo_final_probe and not mask.any())):
                    raise ContractError("invalid/all-masked candidate mask")
                logits = logits.masked_fill(~mask, -torch.inf)
            if not self._hpo_final_probe and (
                    not torch.isfinite(logits).any() or torch.isnan(logits).any() or torch.isposinf(logits).any()):
                raise ContractError("nonfinite actor output")
            # Exactly ONE normalization across every chunk's candidate logits.
            logprob = logits.log_softmax(-1)
            if self._hpo_final_probe:
                return logprob, None
            entropy = -(logprob.exp() * logprob.masked_fill(~torch.isfinite(logprob), 0)).sum()
            return logprob, entropy

        def value(self, context: Any) -> Any:
            return self.critic(context).squeeze(-1)

        def forward(self, frames: tuple[FrameTokens, ...] | list[FrameTokens], tokens: CandidateTokens,
                    *, suffix_length: int | None = None, dense: bool = False,
                    chunk_size: int | None = None, mask: Any = None) -> tuple[Any, Any, Any]:
            if not frames:
                raise ContractError("nonempty frame history required")
            validate_candidate_tokens(tokens, frames[-1], model.max_positions, layout=layout)
            if len(tokens.kinds) > runtime_binding.max_candidates:
                raise ContractError("candidate admission limit exceeded")
            return self._forward_calculate(frames, tokens, suffix_length=suffix_length,
                dense=dense, chunk_size=chunk_size, mask=mask, encode_history=self.encode_history)

        def _forward_owned(self, frames: Any, tokens: Any, *, suffix_length: int | None = None) -> tuple[Any, Any, Any]:
            _require_owned_endpoint(frames, tokens)
            integer(len(frames), 1, model.temporal.max_decisions)
            suffix_length = len(frames) if suffix_length is None else suffix_length
            integer(suffix_length, 1, len(frames))
            if len(tokens.kinds) > runtime_binding.max_candidates:
                raise ContractError('candidate admission limit exceeded')
            return self._forward_calculate(frames, tokens, suffix_length=suffix_length,
                dense=False, chunk_size=None, mask=None,
                encode_history=lambda rows, suffix: self._encode_history_calculate(rows, suffix, self._encode_owned_frame))

        def _learning_serial(self, window: Any, frames: Any, tokens: Any, suffix: int) -> tuple[Any, Any]:
            rows = [0] if current_frame_mlp else list(range(len(frames)))
            context, cards = self._encode_history_calculate(rows,min(suffix,len(rows)),
                lambda index: self._encode_frame_operands(frames[-1] if current_frame_mlp else frames[index],lambda name: window.operands[name][index][:window.event_lengths[index]] if name.startswith("interval_") else window.operands[name][index]))
            logs, _ = self.distribution(context,cards,tokens,_operands=window.operands)
            value = self.value(context)
            if not self._hpo_final_probe and not torch.isfinite(value):
                raise ContractError("nonfinite critic output")
            return logs[None],value[None]

        def _learning_frames(self, window: Any, indices: list[int]) -> tuple[Any, Any]:
            lengths=[window.event_lengths[index] for index in indices]
            maximum=max(lengths)
            gather = self._tensor(indices) if self._hpo_final_probe else indices
            # Trim the event-axis VIEW before advanced frame gathering or
            # one-hot/feature expansion. The admitted phase-local geometry must
            # never inherit another phase's global packed interval padding.
            def raw(name: str) -> Any:
                values=window.operands[name]
                if name.startswith('interval_'):
                    values=values[:,:maximum]
                return values[gather]
            return self._encode_frame_operands(None,raw,batch_lengths=lengths)

        def _learning_forward(self, window: Any, lengths: list[int], suffix_length: int,
                              *, shared: bool = False, _packed_hpo_mlp: bool = False) -> tuple[Any, Any]:
            """Admitted immutable learning window; no inference cache or authority."""
            if window_size is not None:
                raise ContractError("finite-window learning requires admitted predecessor indices")
            batch = len(lengths)
            if model.model_id == "mlp":
                if batch == len(window.event_lengths) == window.frame_count:
                    context, cards = self._encode_frame_operands(
                        None, window.operands.__getitem__, batch_lengths=window.event_lengths,
                        _packed_hpo_mlp=_packed_hpo_mlp,
                    )
                else:
                    context, cards = self._learning_frames(window, list(range(batch)))
            elif shared:
                encoded, all_cards = self._learning_frames(window, list(range(max(lengths))))
                output, _ = self.encode_temporal(encoded)
                endpoints = [length-1 for length in lengths]
                gather = self._tensor(endpoints) if self._hpo_final_probe else endpoints
                context, cards = output[gather], all_cards[gather]
            else:
                length = lengths[0]
                if any(other != length for other in lengths):
                    raise ContractError("batched temporal histories must have equal lengths")
                prefix = length-suffix_length
                past = None
                if prefix:
                    with torch.no_grad():
                        indices = [row*length+pos for row in range(batch) for pos in range(prefix)]
                        encoded, _ = self._learning_frames(window, indices)
                        _, past = self.encode_temporal(encoded.reshape(batch,prefix,-1))
                indices = [row*length+pos for row in range(batch) for pos in range(prefix,length)]
                encoded, all_cards = self._learning_frames(window, indices)
                output, _ = self.encode_temporal(encoded.reshape(batch,suffix_length,-1),past,prefix)
                context = output[:,-1]
                cards = all_cards.reshape(batch,suffix_length,18,-1)[:,-1]
            return self._learning_heads(window.operands, context, cards, _packed_hpo_mlp=_packed_hpo_mlp)

        def _learning_finite_window(self, window: Any, history_indices: tuple[tuple[int, ...], ...],
                                    pack_frames: Any, *, _packed_hpo_mlp: bool = False) -> tuple[Any, Any]:
            encoded, cards = [], []
            packed_indices: dict[int, int] = {}
            staged = len(window.staging.suffix_chunks) > 1
            endpoints_by_frame: dict[int, list[int]] = {}
            if staged:
                for ordinal, history in enumerate(history_indices):
                    endpoints_by_frame.setdefault(history[-1], []).append(ordinal)
            actor_order = [0] * len(history_indices) if staged else []
            gathered = 0
            for frame_indices in window.staging.suffix_chunks:
                group = pack_frames(frame_indices)
                projected, actor_cards = self._encode_frame_operands(
                    None, group.operands.__getitem__, batch_lengths=group.event_lengths,
                    _packed_hpo_mlp=_packed_hpo_mlp,
                )
                first = len(packed_indices)
                packed_indices.update((index, first + i) for i, index in enumerate(frame_indices))
                encoded.append(projected)
                if staged:
                    # Actor features are needed only for the current decision;
                    # keep duplicates in their original endpoint order.
                    selected = []
                    for local, frame_index in enumerate(frame_indices):
                        for ordinal in endpoints_by_frame.get(frame_index, ()):
                            actor_order[ordinal] = gathered
                            gathered += 1
                            selected.append(local)
                    if selected:
                        indices = self._tensor(selected)
                        cards.append(actor_cards.index_select(0, indices))
                else:
                    cards.append(actor_cards)
                del actor_cards
                window.retained.append(group)
                window.transfer_count += group.transfer_count
            assert window_size is not None
            current = [packed_indices[history[-1]] for history in history_indices]
            projected = encoded[0] if len(encoded) == 1 else torch.cat(encoded)
            actor_cards = cards[0] if len(cards) == 1 else torch.cat(cards)
            del encoded, cards
            if window_size == 1:
                rows = self._tensor(current)
                current_rows = rows
            else:
                # Zero padding is supplied by entry 0, with all real rows
                # shifted once in the CPU index plan. No GPU clamp or mask.
                indices = [packed_indices[index] + 1 if index >= 0 else 0
                           for history in history_indices for index in history]
                if not staged:
                    indices.extend(current)
                bank = self._tensor(indices)
                span = len(history_indices) * window_size
                rows, current_rows = bank[:span], bank[span:]
            if staged:
                if actor_order != list(range(len(actor_order))):
                    actor_cards = actor_cards.index_select(0, self._tensor(actor_order))
            else:
                actor_cards = actor_cards.index_select(0, current_rows)
            actor_operands = self._prepare_batched_actor(window.operands, actor_cards,
                _packed_hpo_mlp=_packed_hpo_mlp, project_single_chunk=True)
            if window_size > 1:
                projected = functional.pad(projected, (0, 0, 1, 0))
            inputs = projected.index_select(0, rows).view(len(history_indices), window_size, -1)
            context = self._mix_temporal_window(inputs)
            return self._learning_heads(window.operands, context, actor_cards,
                                        _packed_hpo_mlp=_packed_hpo_mlp, actor_operands=actor_operands)

        def _learning_streamed(self,window: Any,lengths: list[int],suffix_length: int,
                               *,shared: bool=False, _pack_frames: Any = None) -> tuple[Any,Any]:
            from gf_models.structured_learning import pack_frames

            if window_size is not None:
                raise ContractError("finite-window learning requires admitted predecessor indices")
            batch=len(lengths)
            def stage(chunks: Any,retain: bool) -> tuple[dict[int,Any],dict[int,Any]]:
                projected: dict[int,Any]={}
                cards: dict[int,Any]={}
                for indices in chunks:
                    packed = (_pack_frames(indices) if _pack_frames is not None else
                        pack_frames(self,[window.frames[index] for index in indices]))
                    encoded,actor_cards=self._learning_frames(packed,list(range(len(indices))))
                    projected.update(zip(indices,encoded.unbind(0),strict=True))
                    if retain:
                        cards.update(zip(indices,actor_cards.unbind(0),strict=True))
                        window.retained.append(packed)
                    window.transfer_count+=packed.transfer_count
                    del packed,encoded,actor_cards
                return projected,cards
            if model.model_id=='mlp':
                projected,actor_cards=stage(window.staging.suffix_chunks,True)
                context=torch.stack([projected[index] for index in range(batch)])
                cards=torch.stack([actor_cards[index] for index in range(batch)])
            elif shared:
                projected,actor_cards=stage(window.staging.suffix_chunks,True)
                output,_=self.encode_temporal(torch.stack([projected[index] for index in range(max(lengths))]))
                endpoints = [length-1 for length in lengths]
                gather = self._tensor(endpoints) if self._hpo_final_probe else endpoints
                context=output[gather]
                cards=torch.stack([actor_cards[length-1] for length in lengths])
            else:
                length=lengths[0]
                if any(value!=length for value in lengths):
                    raise ContractError('streamed temporal histories must have equal lengths')
                prefix=length-suffix_length
                past=None
                if prefix:
                    with torch.no_grad():
                        projected,_=stage(window.staging.prefix_chunks,False)
                        encoded=torch.stack([projected[row*length+position] for row in range(batch) for position in range(prefix)])
                        prefix_output,past=self.encode_temporal(encoded.reshape(batch,prefix,-1))
                        del projected,encoded,prefix_output
                projected,actor_cards=stage(window.staging.suffix_chunks,True)
                encoded=torch.stack([projected[row*length+position] for row in range(batch) for position in range(prefix,length)])
                output,_=self.encode_temporal(encoded.reshape(batch,suffix_length,-1),past,prefix)
                context=output[:,-1]
                cards=torch.stack([actor_cards[row*length+length-1] for row in range(batch)])
            return self._learning_heads(window.operands,context,cards)

        def _prepare_batched_actor(self, raw: Any, cards: Any, *, _packed_hpo_mlp: bool = False,
                                   project_single_chunk: bool = False) -> tuple[Any, Any, Any, Any]:
            """Context-independent inputs for a single pass over the legal candidates."""
            first = self.actor[0]
            width = model.temporal.hidden_size
            features = self._candidate_feature_operands(lambda name: raw[name], _packed_hpo_mlp=_packed_hpo_mlp)
            candidate_width = features.shape[-1]
            weights = first.weight[:,width+candidate_width:].reshape(first.out_features,
                model.max_positions,d["card_actor"]).permute(1,0,2)
            projection = torch.einsum("phd,bsd->bpsh",weights,cards)
            projection = torch.cat((projection,torch.zeros_like(projection[:,:,:1])),2)
            positions = torch.arange(model.max_positions,device=self.device)[None]
            numeric_weights = first.weight[:,width:width+candidate_width]
            if project_single_chunk and features.shape[1] <= runtime_binding.candidate_chunk:
                features = functional.linear(features, numeric_weights)
                numeric_weights = None
            return features, projection, numeric_weights, positions

        def _batched_logits(self, raw: Any, context: Any, cards: Any, *, _packed_hpo_mlp: bool = False,
                            actor_operands: tuple[Any, Any, Any, Any] | None = None) -> Any:
            first = self.actor[0]
            width = model.temporal.hidden_size
            shared_context = functional.linear(context,first.weight[:,:width],first.bias)
            if actor_operands is None:
                actor_operands = self._prepare_batched_actor(raw, cards, _packed_hpo_mlp=_packed_hpo_mlp)
            features, projection, numeric_weights, positions = actor_operands
            chunk_size = runtime_binding.candidate_chunk
            candidate_count = features.shape[1]
            checkpoint_chunks = torch.is_grad_enabled() and (
                not _packed_hpo_mlp or candidate_count > chunk_size
            )
            logits = []
            for start in range(0, candidate_count, chunk_size):
                end = min(candidate_count, start + chunk_size)
                args = (shared_context,projection,features[:,start:end],raw["references"][:,start:end],numeric_weights,positions)
                if checkpoint_chunks:
                    from torch.utils.checkpoint import checkpoint as recompute
                    logits.append(recompute(self._candidate_chunk_calculate,*args,use_reentrant=False))
                else:
                    logits.append(self._candidate_chunk_calculate(*args))
            return torch.cat(logits,1)

        def _learning_heads(self, raw: Any, context: Any, cards: Any, *,
                            _packed_hpo_mlp: bool = False,
                            actor_operands: tuple[Any, Any, Any, Any] | None = None) -> tuple[Any, Any]:
            values = self.value(context) if actor_operands is not None else None
            scores = self._batched_logits(raw, context, cards, _packed_hpo_mlp=_packed_hpo_mlp,
                                          actor_operands=actor_operands)
            if parallel or self._hpo_final_probe:
                absent = ~raw["mask"]
                scores = scores.masked_fill(absent, -torch.inf)
                # The range check avoids both a variable-size gather and
                # isfinite's dense floating-point absolute-value temporary.
                actor_ok = scores.lt(torch.inf).logical_and_(scores.gt(-torch.inf)).logical_or_(absent).all()
                del absent
                if values is None:
                    values = self.value(context)
                if self._hpo_final_probe:
                    # Keep invalid values on-device. The probe omits KL and
                    # clip fraction if any group marks an invalid endpoint.
                    return scores.log_softmax(-1), values.masked_fill(~actor_ok, torch.nan)
                critic_ok = torch.isfinite(values).all()
                if not (actor_ok & critic_ok).item():
                    if not actor_ok.item():
                        raise ContractError("nonfinite actor output")
                    raise ContractError("nonfinite critic output")
                return scores.log_softmax(-1), values
            scores = scores.masked_fill(~raw["mask"], -torch.inf)
            if not torch.isfinite(scores[raw["mask"]]).all():
                raise ContractError("nonfinite actor output")
            logs = scores.log_softmax(-1)
            if values is None:
                values = self.value(context)
            if not torch.isfinite(values).all():
                raise ContractError("nonfinite critic output")
            return logs,values

        def _forward_calculate(self, frames: Any, tokens: Any, *, suffix_length: Any,
                               dense: bool, chunk_size: Any, mask: Any, encode_history: Any) -> tuple[Any, Any, Any]:
            # Admit the effective scoring allocation and the full endpoint as
            # one envelope before encoding. Separate history/chunk checks can
            # each fit while their combined retained allocations exceed budget.
            effective_chunk = (len(tokens.kinds) if dense else runtime_binding.candidate_chunk
                               if chunk_size is None else chunk_size)
            effective_binding = replace(runtime_binding, candidate_chunk=effective_chunk)
            admitted_frames = frames if window_size is None else frames[-window_size:]
            admitted_suffix = (len(frames) if suffix_length is None else suffix_length
                               ) if window_size is None else len(admitted_frames)
            resource_estimate(model, effective_binding, decisions=len(admitted_frames),
                              interval_events=max(len(frame.interval_numerics) for frame in admitted_frames),
                              candidates=len(tokens.kinds),
                              suffix_decisions=admitted_suffix if torch.is_grad_enabled() else 1,
                              **layout_options)
            context, cards = encode_history(frames, suffix_length)
            logprob, entropy = self.distribution(context, cards, tokens, mask, dense=dense, chunk_size=chunk_size)
            value = self.value(context)
            if not self._hpo_final_probe and not torch.isfinite(value):
                raise ContractError("nonfinite critic output")
            return logprob, value, entropy

    original_rng = torch.get_rng_state()
    try:
        torch.random.default_generator.manual_seed(seed)
        network = ActorCritic()
        for name, module in network.named_modules():
            if isinstance(module, nn.GRU):
                for parameter_name, parameter in module.named_parameters():
                    if parameter_name.startswith("weight"):
                        for gate in parameter.chunk(3, 0):
                            nn.init.orthogonal_(gate, 1.)
                    else:
                        nn.init.zeros_(parameter)
            elif isinstance(module, nn.Embedding):
                # PAD is zero and carries no category fact. Orthogonalize the
                # trainable rows themselves, so removing PAD does not change gain.
                nn.init.orthogonal_(module.weight[1:], 1.)
                with torch.no_grad():
                    module.weight[0].zero_()
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                if module is network.actor[-1]:
                    gain = .01
                elif module is network.critic[-1] or name.rsplit(".", 1)[-1] in (
                        "query", "key", "value", "output", "feedforward2"):
                    gain = 1.
                else:
                    component = (model.state if name.startswith("state_encoder") else
                                 model.card if name == "card_encoder" else
                                 model.hand if name.startswith("hand_") else
                                 model.heads if name.startswith(("actor", "critic")) else model.temporal)
                    gain = 5 / 3 if component.activation == "tanh" else math.sqrt(2)
                nn.init.orthogonal_(module.weight, gain)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        actual_shapes = {name: tuple(parameter.shape) for name, parameter in network.named_parameters()}
        if actual_shapes != parameter_shapes(model, layout=layout):
            raise ContractError("preallocation parameter shape proof mismatch")
        return network.to(runtime_binding.device)
    finally:
        torch.set_rng_state(original_rng)
