"""Pure structured HPO model construction, normalization and activation semantics."""
from __future__ import annotations

from dataclasses import asdict, replace
from math import prod, sqrt
from typing import Any

from gf_common.domain import ContractError, Json, closed, integer
from gf_common.rust_player import (
    PARALLEL_WINDOW_MLP,
    POSITION_FEATURE_POOLING,
)
from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT, StructuredLayout
from gf_models.structured_config import (
    MAX_TENSOR_BYTES,
    PACKED_CATEGORY_BITS,
    CardConfigV2,
    EventConfigV3,
    EventConfigV5,
    HandConfigV2,
    HeadConfigV2,
    ModelConfigV3,
    ModelConfigV4,
    ModelConfigV5,
    ResourceConfigV2,
    StateConfigV2,
    TemporalConfigV2,
    TemporalConfigV4,
    TemporalConfigV5,
    _widths,
    parameter_shapes,
    validate_config,
)


def activation_gain(activation: str) -> float:
    if type(activation) is not str or activation not in ("relu", "tanh"):
        raise ContractError("model4 activation must be relu or tanh")
    return sqrt(2) if activation == "relu" else 5 / 3


def model_defaults_v4(model_id: str = "mlp") -> ModelConfigV4:
    if type(model_id) is not str or model_id not in ("mlp", "gru", "transformer"):
        raise ContractError("model4 requires a neural model kind")
    return ModelConfigV4(model_id=model_id, temporal=TemporalConfigV4(
        kind=model_id, num_layers=2 if model_id == "transformer" else 1))


def model_defaults_v5(model_id: str = "mlp") -> ModelConfigV5:
    if type(model_id) is not str or model_id != "mlp":
        raise ContractError("model5 requires the MLP model family")
    return ModelConfigV5()


def normalize_model_v4[T: ModelConfigV4](model: T) -> T:
    """Discard inactive settings only after their closed types/ranges were checked."""
    state = StateConfigV2(kind="identity") if model.state.kind == "identity" else model.state
    hand = model.hand
    if hand.kind == "direct":
        hand = HandConfigV2(kind="direct")
    elif hand.kind == "deepsets":
        hand = replace(hand, attention_layers=2, attention_heads=4, attention_feedforward=128)
    temporal = model.temporal
    if temporal.kind != "transformer":
        temporal = replace(temporal, num_heads=4, feedforward_size=256)
    return replace(model, state=state, hand=hand, temporal=temporal)


def _component_types(modern: bool) -> tuple[tuple[str, type[Any]], ...]:
    return (("state", StateConfigV2), ("card", CardConfigV2), ("hand", HandConfigV2),
            ("event", EventConfigV5 if modern else EventConfigV3),
            ("temporal", TemporalConfigV5 if modern else TemporalConfigV4),
            ("heads", HeadConfigV2), ("resources", ResourceConfigV2))


def _check_fields(model: ModelConfigV4, layout: StructuredLayout, *, modern: bool = False) -> None:
    if (type(model) is not (ModelConfigV5 if modern else ModelConfigV4)
            or layout is not CORRECTED_CARD_INSTANCE_LAYOUT
            or model.version != ("5" if modern else "4") or model.input_recipe != layout.input_recipe
            or model.initialization != "orthogonal-activation-aware-v1"
            or type(model.dropout) is not int or model.dropout != 0 or model.precision != "ieee-fp32"):
        raise ContractError("explicit corrected structured HPO recipe/layout required")
    for name, cls in _component_types(modern):
        if type(getattr(model, name)) is not cls:
            raise ContractError("closed typed structured HPO component required")
    for component in (model.state, model.card, model.hand, model.temporal, model.heads):
        activation_gain(component.activation)
    for widths in (model.state.hidden_sizes, model.hand.hidden_sizes,
                   model.heads.actor_hidden_sizes, model.heads.critic_hidden_sizes):
        _widths(widths)
    for width in (model.state.output_size, model.card.definition_embedding, model.card.ability_embedding,
                  model.card.output_size, model.hand.latent_size, model.hand.attention_feedforward,
                  model.temporal.hidden_size, model.temporal.feedforward_size):
        integer(width, 1, 1024)
    integer(model.hand.attention_layers, 1, 4)
    integer(model.hand.attention_heads, 1, 16)
    integer(model.temporal.num_heads, 1, 16)
    integer(model.temporal.num_layers, 1, 4)
    integer(model.temporal.max_decisions, 1024, 1024)
    integer(model.event.max_episode, 1, 2**31 - 1)
    if model.hand.pooling not in ("sum", "mean", "max"):
        raise ContractError("unsupported hand pooling")
    if isinstance(model, ModelConfigV5):
        if model.model_id != "mlp" or model.temporal.kind != PARALLEL_WINDOW_MLP:
            raise ContractError("Model5 requires parallel-window-mlp")
        if type(model.temporal.window_size) is not int or model.temporal.window_size not in (1, 4, 8, 16, 32):
            raise ContractError("unsupported model5 temporal window")
        if model.event.kind != POSITION_FEATURE_POOLING:
            raise ContractError("parallel Model5 requires position-feature-pooling")
        if (model.state.kind != "identity" or model.hand.kind != "direct"
                or (model.card.definition_embedding, model.card.ability_embedding) != (32, 16)):
            raise ContractError("noncanonical parallel Model5 input components")
        if any(len(values) + 2 > 1 << PACKED_CATEGORY_BITS
               for family in (layout.state_categories, layout.card_categories, layout.event_categories)
               for values in family):
            raise ContractError("parallel Model5 categorical vocabulary exceeds its fixed encoding")
        integer(model.event.hidden_size, 32, 32)
        integer(model.event.num_layers, 1, 1)


def _legacy_validation_proxy(model: ModelConfigV4) -> ModelConfigV3:
    fields: dict[str, Any] = {name: getattr(model, name) for name in ModelConfigV3.__dataclass_fields__}
    fields.update(version="3", initialization="orthogonal-structured-v1")
    for name in ("state", "card", "hand", "heads"):
        fields[name] = replace(fields[name], activation="relu")
    temporal = asdict(model.temporal)
    temporal["activation"] = "relu"
    if isinstance(model, ModelConfigV5):
        event = asdict(model.event)
        del event["kind"], temporal["window_size"]
        fields["event"] = EventConfigV3(**event)
        temporal["kind"] = "mlp"
    if temporal["kind"] == "mlp":
        temporal["num_layers"] = 1
    fields["temporal"] = TemporalConfigV2(**temporal)
    return ModelConfigV3(**fields)


def validate_model_v4(model: ModelConfigV4, *, layout: StructuredLayout) -> None:
    _validate_model(model, layout=layout, modern=False)


def validate_model_v5(model: ModelConfigV5, *, layout: StructuredLayout) -> None:
    _validate_model(model, layout=layout, modern=True)


def validate_hpo_model(model: ModelConfigV4, *, layout: StructuredLayout) -> None:
    if isinstance(model, ModelConfigV5):
        validate_model_v5(model, layout=layout)
    else:
        validate_model_v4(model, layout=layout)


def _validate_model(model: ModelConfigV4, *, layout: StructuredLayout, modern: bool) -> None:
    _check_fields(model, layout, modern=modern)
    if normalize_model_v4(model) != model:
        raise ContractError("structured HPO requires normalized inactive fields")
    # Reuse all unchanged component/layout guards without widening Model3.
    proxy = _legacy_validation_proxy(model)
    if modern:
        # The legacy proxy has a GRU and no mixer. Evaluate ceiling and named
        # parameter limits with the actual Model5 shape proof below.
        integer(model.resources.max_parameters, 1, 100_000_000)
        integer(model.resources.max_tensor_bytes, 1, MAX_TENSOR_BYTES)
        proxy = replace(proxy, resources=replace(proxy.resources, max_parameters=100_000_000,
                                                 max_tensor_bytes=MAX_TENSOR_BYTES))
    validate_config(proxy, layout=layout)
    shapes = parameter_shapes(model, layout=layout)
    if sum(prod(shape) for shape in shapes.values()) > model.resources.max_parameters:
        raise ContractError("structured HPO parameter limit exceeded")
    if any(prod(shape) * 4 > model.resources.max_tensor_bytes for shape in shapes.values()):
        raise ContractError("structured HPO parameter tensor exceeds configured limit")


def model_config_v4(value: Json, *, layout: StructuredLayout) -> ModelConfigV4:
    return _parse_model(value, ModelConfigV4, layout=layout)


def model_config_v5(value: Json, *, layout: StructuredLayout) -> ModelConfigV5:
    return _parse_model(value, ModelConfigV5, layout=layout)


def hpo_model_config(value: Json, *, layout: StructuredLayout) -> ModelConfigV4:
    if isinstance(value, dict) and value.get("version") == "5":
        return model_config_v5(value, layout=layout)
    return model_config_v4(value, layout=layout)


def _parse_model[T: ModelConfigV4](value: Json, cls: type[T], *, layout: StructuredLayout) -> T:
    modern = cls is ModelConfigV5
    closed(value, set(asdict(cls())))
    converted = dict(value)
    for name, component in _component_types(modern):
        fields = dict(closed(value[name], set(asdict(component()))))
        for key in ("hidden_sizes", "actor_hidden_sizes", "critic_hidden_sizes"):
            if key in fields:
                if type(fields[key]) not in (list, tuple):
                    raise ContractError("model4 hidden widths must be an array")
                fields[key] = tuple(fields[key])
        converted[name] = component(**fields)
    model = cls(**converted)
    _check_fields(model, layout, modern=modern)
    normalized = normalize_model_v4(model)
    _validate_model(normalized, layout=layout, modern=modern)
    return normalized
