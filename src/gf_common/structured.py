"""Participant-owned structured records. No engine, transport, array or model I/O.

Action tables describe typed syntax and own references, never game legality.
The append chain authenticates continuity within one participant/episode owner;
it is an integrity check, not evidence of a server-authenticated history.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

from gf_common import card_instance_validation as card_v2
from gf_common import structured_layout as layouts
from gf_common.action_contract import (
    ActionContract,
    parse_action_contract,
    validate_game_references,
    validate_record_purpose,
)
from gf_common.card_instance import (
    ActionConfigV3,
    CardInstanceContract,
)
from gf_common.domain import ContractError, DecisionInput, Json, canonical, closed, digest, integer
from gf_common.structured_layout import (
    CARD_INSTANCE_LAYOUT,
    CORRECTED_CARD_INSTANCE_LAYOUT,
    GENERATOR_V2,
    LEGACY_LAYOUT,
    StructuredLayout,
    is_card_instance_layout,
    layout_for_contract,
    require_layout,
)
from gf_common.validation import validate_events, validate_worker_input

ACTION_KINDS = layouts.ACTION_KINDS
INPUT_RECIPE = layouts.INPUT_RECIPE
TARGETS = layouts.TARGETS

NUMERIC_FIELDS = ("hp", "mp", "money", "accept")


def layout_for_actions(actions: ActionConfigV2 | ActionConfigV3) -> StructuredLayout:
    if type(actions) not in (ActionConfigV2, ActionConfigV3):
        raise ContractError("closed structured action settings required")
    layout = layout_for_contract(actions.action_contract)
    if (actions.version != ("2" if layout is LEGACY_LAYOUT else "3")
            or actions.generator != layout.generator):
        raise ContractError("mixed structured action layout")
    return layout


def _defense_v3_contract(
    action_contract: ActionContract | CardInstanceContract | None,
) -> CardInstanceContract | None:
    if type(action_contract) is CardInstanceContract and action_contract.requires_direct_defense:
        return action_contract
    return None


def _raw_action_contract(
    layout: StructuredLayout, action_contract: ActionContract | CardInstanceContract | None = None,
) -> ActionContract | CardInstanceContract:
    require_layout(layout)
    if action_contract is not None and layout_for_contract(action_contract) is not layout:
        raise ContractError("raw action contract/layout mismatch")
    # Historical profiles used the layout's original hash preimage.
    return _defense_v3_contract(action_contract) or layout.action_contract


def _validate_events(
    events: list[Json], layout: StructuredLayout, action_contract: ActionContract | CardInstanceContract,
    viewer: int,
) -> None:
    require_layout(layout)
    if layout is LEGACY_LAYOUT:
        validate_events(events)
    else:
        card_v2.validate_events(events, corrected=layout is CORRECTED_CARD_INSTANCE_LAYOUT,
                                action_contract=_defense_v3_contract(action_contract), viewer=viewer)


def _validate_input(
    value: DecisionInput, layout: StructuredLayout, action_contract: ActionContract | CardInstanceContract,
) -> DecisionInput:
    if layout is LEGACY_LAYOUT:
        return validate_worker_input(value, True)
    return card_v2.own_visible_input(value, action_contract=_defense_v3_contract(action_contract))


def _validate_purpose(purpose: str, contract: ActionContract | CardInstanceContract) -> None:
    if layout_for_contract(contract) is LEGACY_LAYOUT:
        assert type(contract) is ActionContract
        validate_record_purpose(purpose, contract)
    elif type(purpose) is not str or purpose not in ("component", "qualified_game"):
        raise ContractError("explicit component or qualified_game purpose required")


def _bytes(value: Any) -> bytes:
    return canonical(value).encode("utf-8")


def _hash(value: Any) -> None:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ContractError("invalid SHA256 digest")


def _owner(actor: int, episode: str) -> None:
    integer(actor, 1, 2)
    if not isinstance(episode, str) or not episode:
        raise ContractError("episode identity required")


@dataclass(frozen=True)
class ActionConfigV2:
    action_contract: ActionContract = field(kw_only=True)
    version: str = "2"
    generator: str = GENERATOR_V2
    use_action_options: bool = True
    targets: tuple[str, ...] = ("opponent", "self")
    max_sequence_length: int = 18
    max_candidates: int = 32768
    max_expansions: int = 262144
    max_temporary_candidates: int = 262144
    count_states: int = 16384
    count_milliseconds: int = 50
    search_milliseconds: int = 1000
    channel_weights: tuple[int, ...] = (1, 1, 1, 1, 1, 1, 1)

    def __post_init__(self) -> None:
        if type(self.action_contract) is not ActionContract:
            raise ContractError("explicit closed action contract required")
        if self.version != "2" or self.generator != GENERATOR_V2:
            raise ContractError("unsupported structured action recipe")
        if type(self.use_action_options) is not bool or not self.use_action_options:
            raise ContractError("structured v2 requires acting-player atomic hints")
        if (type(self.targets) is not tuple or not self.targets or len(set(self.targets)) != len(self.targets)
                or set(self.targets) - {"self", "opponent"}):
            raise ContractError("invalid structured target configuration")
        for name, maximum in (("max_sequence_length", 128), ("max_candidates", 65536),
                              ("max_expansions", 2**31 - 1),
                              ("max_temporary_candidates", 2**31 - 1),
                              ("count_states", 2**31 - 1), ("count_milliseconds", 1000),
                              ("search_milliseconds", 10000)):
            integer(getattr(self, name), 1, maximum)
        if not isinstance(self.channel_weights, tuple) or len(self.channel_weights) != 7:
            raise ContractError("seven channel weights required")
        for weight in self.channel_weights:
            integer(weight, 1, 2**31 - 1)


def action_config_v2(value: Json) -> ActionConfigV2:
    closed(value, set(ActionConfigV2.__dataclass_fields__))
    if not isinstance(value["channel_weights"], (list, tuple)):
        raise ContractError("channel weights array required")
    if not isinstance(value["targets"], (list, tuple)):
        raise ContractError("target array required")
    return ActionConfigV2(**{**value, "action_contract": parse_action_contract(value["action_contract"]),
                             "channel_weights": tuple(value["channel_weights"]), "targets": tuple(value["targets"])})


@dataclass(frozen=True)
class EventBoundary:
    end: int
    prefix_hash: str

    def __post_init__(self) -> None:
        integer(self.end, 0, 2**31 - 1)
        _hash(self.prefix_hash)


class _NonPlainJSON(ValueError):
    pass


def _snapshot_json(value: Any) -> Any:
    """Detach built-in containers while preserving their validation types."""
    if type(value) is dict:
        snapshot = {}
        for key, item in value.items():
            if type(key) is not str:
                raise _NonPlainJSON
            snapshot[key] = _snapshot_json(item)
        return snapshot
    if type(value) is list:
        return [_snapshot_json(item) for item in value]
    if type(value) is tuple:
        return tuple(_snapshot_json(item) for item in value)
    if value is None or type(value) in (str, int, bool, float):
        return value
    raise _NonPlainJSON


@dataclass(frozen=True, init=False)
class EventDelta:
    actor: int
    episode: str
    start: int
    previous_hash: str
    _events: tuple[bytes, ...] = field(repr=False)
    _locally_validated = False

    @property
    def layout(self) -> StructuredLayout:
        return LEGACY_LAYOUT

    @property
    def raw_action_contract(self) -> ActionContract | CardInstanceContract:
        return self.layout.action_contract

    def __init__(self, actor: int, episode: str, start: int, previous_hash: str,
                 events: tuple[Json, ...] | list[Json]) -> None:
        _owner(actor, episode)
        integer(start, 0, 2**31 - 1)
        _hash(previous_hash)
        if not isinstance(events, (list, tuple)):
            raise ContractError("event array required")
        rows = list(events)
        try:
            rows = [_snapshot_json(event) for event in rows]
            owned = True
        except (_NonPlainJSON, RecursionError):
            # Continue to accept ordinary Python container subclasses under
            # the original validator, but their behavior cannot prove the
            # contents of the encoded bytes until a strict view reads them.
            owned = False
        _validate_events(rows, self.layout, self.raw_action_contract, actor)
        for key, value in (("actor", actor), ("episode", episode), ("start", start),
                           ("previous_hash", previous_hash),
                           ("_events", tuple(_bytes(event) for event in rows)),
                           ("_locally_validated", owned)):
            object.__setattr__(self, key, value)

    @property
    def events(self) -> tuple[Json, ...]:
        return tuple(json.loads(event) for event in self._events)


def _initial(
    actor: int, episode: str, layout: StructuredLayout, action_contract: ActionContract | CardInstanceContract,
) -> str:
    require_layout(layout)
    binding: list[Any] = [layout.input_recipe, "event-bank", actor, episode]
    if layout is CORRECTED_CARD_INSTANCE_LAYOUT:
        binding.append(asdict(action_contract))
    return digest(binding)


def _next(previous: str, event: bytes) -> str:
    return hashlib.sha256(bytes.fromhex(previous) + event).hexdigest()


@dataclass(frozen=True)
class EventBankView:
    actor: int
    episode: str
    _events: tuple[bytes, ...] = field(repr=False)
    _prefixes: tuple[str, ...] = field(repr=False)
    _locally_validated = False

    @property
    def layout(self) -> StructuredLayout:
        return LEGACY_LAYOUT

    @property
    def raw_action_contract(self) -> ActionContract | CardInstanceContract:
        return self.layout.action_contract

    def __post_init__(self) -> None:
        _owner(self.actor, self.episode)
        if (not isinstance(self._events, tuple) or not isinstance(self._prefixes, tuple)
                or len(self._events) > 2**31 - 1 or len(self._prefixes) != len(self._events) + 1
                or self._prefixes[0] != _initial(self.actor, self.episode, self.layout, self.raw_action_contract)):
            raise ContractError("invalid bank view")
        previous = self._prefixes[0]
        for raw, expected in zip(self._events, self._prefixes[1:], strict=True):
            if type(raw) is not bytes:
                raise ContractError("bank events must be owned bytes")
            event = json.loads(raw)
            _validate_events([event], self.layout, self.raw_action_contract, self.actor)
            if _bytes(event) != raw or _next(previous, raw) != expected:
                raise ContractError("event prefix hash mismatch")
            previous = expected

    @property
    def boundary(self) -> EventBoundary:
        return EventBoundary(len(self._events), self._prefixes[-1])

    def events(self, start: int = 0, end: int | None = None) -> tuple[Json, ...]:
        end = len(self._events) if end is None else end
        integer(start, 0, len(self._events))
        integer(end, start, len(self._events))
        return tuple(json.loads(event) for event in self._events[start:end])

    def prefix(self, boundary: EventBoundary) -> EventBankView:
        integer(boundary.end, 0, len(self._events))
        if self._prefixes[boundary.end] != boundary.prefix_hash:
            raise ContractError("bank boundary mismatch")
        owned = self._locally_validated and type(self) in (
            EventBankView, _CardInstanceEventBankView, _CorrectedCardInstanceEventBankView, _DefenseV3EventBankView,
        )
        return _bank_view(self.actor, self.episode, self._events[:boundary.end],
                          self._prefixes[:boundary.end + 1], self.layout, self.raw_action_contract, owned=owned)


class EventBank:
    def __init__(self, actor: int, episode: str, max_events: int = 262144, *,
                 layout: StructuredLayout = LEGACY_LAYOUT,
                 action_contract: ActionContract | CardInstanceContract | None = None) -> None:
        _owner(actor, episode)
        integer(max_events, 1, 2**31 - 1)
        self._layout = require_layout(layout)
        self._action_contract = _raw_action_contract(layout, action_contract)
        self._actor, self._episode, self._max_events = actor, episode, max_events
        self._events: list[bytes] = []
        self._prefixes = [_initial(actor, episode, layout, self._action_contract)]
        self._trusted_end = 0
        self._last_frame: DecisionFrame | None = None

    @property
    def layout(self) -> StructuredLayout:
        return self._layout

    @property
    def raw_action_contract(self) -> ActionContract | CardInstanceContract:
        return self._action_contract

    @property
    def actor(self) -> int:
        return self._actor

    @property
    def episode(self) -> str:
        return self._episode

    @property
    def max_events(self) -> int:
        return self._max_events

    @property
    def boundary(self) -> EventBoundary:
        return EventBoundary(len(self._events), self._prefixes[-1])

    def append(self, delta: EventDelta) -> EventBoundary:
        start = len(self._events)
        if (delta.layout is not self.layout or delta.raw_action_contract != self.raw_action_contract
                or (delta.actor, delta.episode) != (self.actor, self.episode)
                or delta.start != start or delta.previous_hash != self._prefixes[-1]):
            raise ContractError("event delta owner/continuity mismatch")
        if start + len(delta._events) > self.max_events:
            raise ContractError("episode event cap exceeded")
        for event in delta._events:
            self._prefixes.append(_next(self._prefixes[-1], event))
            self._events.append(event)
        if self._trusted_end == start and type(delta) in (
            EventDelta, _CardInstanceEventDelta, _CorrectedCardInstanceEventDelta, _DefenseV3EventDelta,
        ) and delta._locally_validated:
            self._trusted_end = len(self._events)
        return self.boundary

    def _require_frame_prefix(self, frame: DecisionFrame | _VerifiedJournalFrame) -> None:
        # The live writer has appended the validated delta and matched the end boundary.
        if (self.layout is not frame.layout or self.raw_action_contract != frame.raw_action_contract
                or (self.actor, self.episode) != (frame.actor, frame.episode)):
            raise ContractError("foreign event viewer/episode")
        if self._prefixes[frame.interval_start] != frame.interval_start_hash:
            raise ContractError("interval prefix mismatch")

    def view(self, boundary: EventBoundary | None = None) -> EventBankView:
        boundary = self.boundary if boundary is None else boundary
        integer(boundary.end, 0, len(self._events))
        if self._prefixes[boundary.end] != boundary.prefix_hash:
            raise ContractError("bank boundary mismatch")
        return _bank_view(self.actor, self.episode, tuple(self._events[:boundary.end]),
                          tuple(self._prefixes[:boundary.end + 1]), self.layout, self.raw_action_contract,
                          owned=type(self) is EventBank and boundary.end <= self._trusted_end)


@dataclass(frozen=True)
class _VerifiedJournalFrame:
    """Writer-only metadata and canonical payload from the original native frame."""

    actor: int
    episode: str
    revision: int
    interval_start: int
    boundary: EventBoundary
    interval_start_hash: str
    payload: bytes = field(repr=False)
    frame_hash: str
    action_contract: CardInstanceContract | None = field(default=None, kw_only=True)

    @property
    def layout(self) -> StructuredLayout:
        return CORRECTED_CARD_INSTANCE_LAYOUT

    @property
    def raw_action_contract(self) -> ActionContract | CardInstanceContract:
        return _defense_v3_contract(self.action_contract) or self.layout.action_contract

    @property
    def raw(self) -> Json:
        return json.loads(self.payload)


@dataclass(frozen=True)
class DecisionFrame:
    actor: int
    episode: str
    revision: int
    interval_start: int
    boundary: EventBoundary
    interval_start_hash: str
    payload: bytes = field(repr=False)
    frame_hash: str

    @property
    def layout(self) -> StructuredLayout:
        return LEGACY_LAYOUT

    @property
    def raw_action_contract(self) -> ActionContract | CardInstanceContract:
        return self.layout.action_contract

    def matches_action_contract(self, action_contract: ActionContract | CardInstanceContract) -> bool:
        return (self.layout is layout_for_contract(action_contract)
                and self.raw_action_contract == (_defense_v3_contract(action_contract) or self.layout.action_contract))

    def __post_init__(self) -> None:
        self._validate_header()
        _hash(self.frame_hash)
        self._validate_payload()
        if self.frame_hash != self._compute_hash():
            raise ContractError("frame hash mismatch")

    def _validate_header(self) -> None:
        _owner(self.actor, self.episode)
        integer(self.revision)
        integer(self.interval_start, 0, self.boundary.end)
        self._validate_interval()
        _hash(self.interval_start_hash)

    def _validate_payload(self) -> None:
        if type(self.payload) is not bytes:
            raise ContractError("frame payload must be owned bytes")
        value = json.loads(self.payload)
        closed(value, {"observation", "typed_metadata", "catalog", "action_options", "history_end"})
        rebuilt = _validate_input(DecisionInput(value["observation"], (), value["history_end"],
                                                     tuple(value["typed_metadata"]), value["catalog"],
                                                     value["action_options"]), self.layout, self.raw_action_contract)
        self._validate_input_shape(rebuilt)
        if self.payload != _bytes(value):
            raise ContractError("frame actor/revision/shape mismatch")

    def _validate_interval(self) -> None:
        if self.boundary.end - self.interval_start > 65536:
            raise ContractError("event interval cap exceeded")

    def _validate_input_shape(self, rebuilt: DecisionInput) -> None:
        own = rebuilt.observation["own"]
        if (rebuilt.observation["viewer_player_id"] != self.actor
                or rebuilt.observation["current_player"] != self.actor
                or not rebuilt.observation["actionable"]
                or rebuilt.observation["state_revision"] != self.revision
                or (len(own["hand"]) + len(own["learned_miracles"]) if self.layout is LEGACY_LAYOUT else len(own["cards"])) > 18
                or len(rebuilt.observation["opponent"]["learned_miracles"]) > 18):
            raise ContractError("frame actor/revision/shape mismatch")
        if any(key != definition["definition_id"] for key, definition in rebuilt.catalog.items()):
            raise ContractError("perceived catalog key/definition mismatch")
        hand_ids = ([card["instance_id"] for card in own["hand"]] if self.layout is LEGACY_LAYOUT else [card["card_ref"] for card in own["cards"]])
        learned_ids = own["learned_miracles"] if self.layout is LEGACY_LAYOUT else []
        # Slot identity must be an unambiguous physical source+ID mapping.
        # Distinct hand instances sharing a definition remain separate; a hand
        # miracle and its learned definition are also different sources.
        if len(set(hand_ids)) != len(hand_ids) or len(set(learned_ids)) != len(learned_ids):
            raise ContractError("structured frame contains ambiguous duplicate physical references")
        if (rebuilt.observation["own"]["status"]["fog"]
                and set(rebuilt.observation["opponent"]) - {"player_id", "learned_miracles", "ascended"}):
            raise ContractError("Fog opponent visibility mismatch")

    def _binding_fields(self) -> Json:
        binding = {"actor": self.actor, "episode": self.episode, "revision": self.revision,
                "interval_start": self.interval_start, "interval_start_hash": self.interval_start_hash,
                "boundary": asdict(self.boundary)}
        if is_card_instance_layout(self.layout):
            binding.update(input_recipe=self.layout.input_recipe, policy_input_version=self.layout.policy_input_version)
        if self.layout is CORRECTED_CARD_INSTANCE_LAYOUT:
            binding["action_contract"] = asdict(self.raw_action_contract)
        return binding

    def _binding(self) -> Json:
        return {**self._binding_fields(), "payload": self.raw}

    def _compute_hash(self) -> str:
        # Insert the owned canonical payload at its position in the sorted
        # binding object. Both sides always contain fields (actor and revision).
        fields = self._binding_fields()
        before = _bytes({key: value for key, value in fields.items() if key < "payload"})
        after = _bytes({key: value for key, value in fields.items() if key > "payload"})
        hasher = hashlib.sha256(before[:-1] + b',"payload":')
        hasher.update(self.payload)
        hasher.update(b"," + after[1:])
        return hasher.hexdigest()

    @property
    def observation(self) -> Json:
        return json.loads(self.payload)["observation"]

    @property
    def raw(self) -> Json:
        return json.loads(self.payload)

    @property
    def references(self) -> tuple[Any, ...]:
        own = self.observation["own"]
        if is_card_instance_layout(self.layout):
            return tuple(card["card_ref"] for card in own["cards"])
        return tuple([{"source": "hand_artifact", "instance_id": card["instance_id"]}
                      for card in own["hand"]]
                     + [{"source": "learned_miracle", "definition_id": name}
                        for name in own["learned_miracles"]])

    def bank_view(self, bank: EventBankView) -> EventBankView:
        if (bank.layout is not self.layout or bank.raw_action_contract != self.raw_action_contract
                or (bank.actor, bank.episode) != (self.actor, self.episode)):
            raise ContractError("foreign event viewer/episode")
        view = bank.prefix(self.boundary)
        if view._prefixes[self.interval_start] != self.interval_start_hash:
            raise ContractError("interval prefix mismatch")
        return view

    @classmethod
    def from_input(cls, value: DecisionInput, bank: EventBank,
                   interval_start: int, *, layout: StructuredLayout = LEGACY_LAYOUT) -> DecisionFrame:
        require_layout(layout)
        if bank.layout is not layout:
            raise ContractError("frame/input bank layout mismatch")
        owned = False
        if type(value) is DecisionInput:
            try:
                value = DecisionInput(_snapshot_json(value.observation), _snapshot_json(value.events),
                                      _snapshot_json(value.history_end), _snapshot_json(value.typed_metadata),
                                      _snapshot_json(value.catalog), _snapshot_json(value.action_options))
                owned = True
            except (_NonPlainJSON, RecursionError):
                pass
        value = _validate_input(value, layout, bank.raw_action_contract)
        obs = value.observation
        if obs["viewer_player_id"] != bank.actor:
            raise ContractError("foreign input viewer")
        if tuple(_bytes(e) for e in value.events) != tuple(bank._events):
            raise ContractError("complete input history does not match bank")
        previous = bank._last_frame
        if interval_start != (0 if previous is None else previous.boundary.end):
            raise ContractError("decision interval continuity mismatch")
        if previous is not None and obs["state_revision"] <= previous.revision:
            raise ContractError("decision revision must advance")
        boundary = bank.boundary
        integer(interval_start, 0, boundary.end)
        action_contract = bank.raw_action_contract
        frame = object.__new__(_frame_type(layout, action_contract))
        for key, item in (("actor", bank.actor), ("episode", bank.episode), ("revision", obs["state_revision"]),
                          ("interval_start", interval_start), ("boundary", boundary),
                          ("interval_start_hash", bank._prefixes[interval_start])):
            object.__setattr__(frame, key, item)
        if type(frame) is _DefenseV3DecisionFrame:
            object.__setattr__(frame, "action_contract", action_contract)
        if type(bank) is EventBank and type(frame.episode) is str:
            frame._validate_interval()
        else:
            frame._validate_header()
        object.__setattr__(frame, "payload", _bytes({
            "observation": obs, "history_end": value.history_end, "typed_metadata": value.typed_metadata,
            "catalog": value.catalog, "action_options": value.action_options,
        }))
        if owned:
            frame._validate_input_shape(value)
        else:
            # Encoding Python subclasses can yield different data from the
            # values returned via their mapping, sequence, or equality hooks.
            frame._validate_payload()
        object.__setattr__(frame, "frame_hash", frame._compute_hash())
        bank._last_frame = frame
        return frame


@dataclass(frozen=True, init=False)
class _CardInstanceEventDelta(EventDelta):
    @property
    def layout(self) -> StructuredLayout:
        return CARD_INSTANCE_LAYOUT


@dataclass(frozen=True)
class _CardInstanceEventBankView(EventBankView):
    @property
    def layout(self) -> StructuredLayout:
        return CARD_INSTANCE_LAYOUT


@dataclass(frozen=True)
class _CardInstanceDecisionFrame(DecisionFrame):
    @property
    def layout(self) -> StructuredLayout:
        return CARD_INSTANCE_LAYOUT


@dataclass(frozen=True, init=False)
class _CorrectedCardInstanceEventDelta(EventDelta):
    @property
    def layout(self) -> StructuredLayout:
        return CORRECTED_CARD_INSTANCE_LAYOUT


@dataclass(frozen=True)
class _CorrectedCardInstanceEventBankView(EventBankView):
    @property
    def layout(self) -> StructuredLayout:
        return CORRECTED_CARD_INSTANCE_LAYOUT


@dataclass(frozen=True)
class _CorrectedCardInstanceDecisionFrame(DecisionFrame):
    @property
    def layout(self) -> StructuredLayout:
        return CORRECTED_CARD_INSTANCE_LAYOUT


@dataclass(frozen=True, init=False)
class _DefenseV3EventDelta(_CorrectedCardInstanceEventDelta):
    action_contract: CardInstanceContract = field(kw_only=True)

    def __init__(self, actor: int, episode: str, start: int, previous_hash: str,
                 events: tuple[Json, ...] | list[Json], *, action_contract: CardInstanceContract) -> None:
        object.__setattr__(self, "action_contract", action_contract)
        super().__init__(actor, episode, start, previous_hash, events)

    @property
    def raw_action_contract(self) -> CardInstanceContract:
        return self.action_contract


@dataclass(frozen=True)
class _DefenseV3EventBankView(_CorrectedCardInstanceEventBankView):
    action_contract: CardInstanceContract = field(kw_only=True)

    @property
    def raw_action_contract(self) -> CardInstanceContract:
        return self.action_contract


@dataclass(frozen=True)
class _DefenseV3DecisionFrame(_CorrectedCardInstanceDecisionFrame):
    action_contract: CardInstanceContract = field(kw_only=True)

    @property
    def raw_action_contract(self) -> CardInstanceContract:
        return self.action_contract


def _bank_view(
    actor: int, episode: str, events: tuple[bytes, ...], prefixes: tuple[str, ...],
    layout: StructuredLayout, action_contract: ActionContract | CardInstanceContract, *, owned: bool,
) -> EventBankView:
    defense_v3 = _defense_v3_contract(action_contract)
    view_type = (EventBankView if layout is LEGACY_LAYOUT else
                 _CardInstanceEventBankView if layout is CARD_INSTANCE_LAYOUT else _CorrectedCardInstanceEventBankView)
    if not owned:
        if defense_v3 is not None:
            return _DefenseV3EventBankView(actor, episode, events, prefixes, action_contract=defense_v3)
        return view_type(actor, episode, events, prefixes)
    # Only immutable slices of an append-verified chain reach this branch.
    view = object.__new__(_DefenseV3EventBankView if defense_v3 is not None else view_type)
    for key, item in (("actor", actor), ("episode", episode), ("_events", events),
                      ("_prefixes", prefixes), ("_locally_validated", True)):
        object.__setattr__(view, key, item)
    if defense_v3 is not None:
        object.__setattr__(view, "action_contract", defense_v3)
    return view


def _frame_type(layout: StructuredLayout, action_contract: ActionContract | CardInstanceContract) -> type[DecisionFrame]:
    require_layout(layout)
    if _defense_v3_contract(action_contract) is not None:
        return _DefenseV3DecisionFrame
    if layout is LEGACY_LAYOUT:
        return DecisionFrame
    return _CardInstanceDecisionFrame if layout is CARD_INSTANCE_LAYOUT else _CorrectedCardInstanceDecisionFrame


def _new_frame(
    actor: int, episode: str, revision: int, interval_start: int, boundary: EventBoundary,
    interval_start_hash: str, payload: bytes, frame_hash: str, *, layout: StructuredLayout,
    action_contract: ActionContract | CardInstanceContract,
) -> DecisionFrame:
    args = actor, episode, revision, interval_start, boundary, interval_start_hash, payload, frame_hash
    frame_type = _frame_type(layout, action_contract)
    if frame_type is _DefenseV3DecisionFrame:
        assert type(action_contract) is CardInstanceContract
        return _DefenseV3DecisionFrame(*args, action_contract=action_contract)
    return frame_type(*args)


def event_delta(actor: int, episode: str, start: int, previous_hash: str,
                events: tuple[Json, ...] | list[Json], *, layout: StructuredLayout = LEGACY_LAYOUT,
                action_contract: ActionContract | CardInstanceContract | None = None) -> EventDelta:
    defense_v3 = _defense_v3_contract(_raw_action_contract(layout, action_contract))
    if defense_v3 is not None:
        return _DefenseV3EventDelta(actor, episode, start, previous_hash, events, action_contract=defense_v3)
    delta_type = (EventDelta if layout is LEGACY_LAYOUT else
                  _CardInstanceEventDelta if layout is CARD_INSTANCE_LAYOUT else _CorrectedCardInstanceEventDelta)
    return delta_type(actor, episode, start, previous_hash, events)


@dataclass(frozen=True)
class CandidateTable:
    action_contract: ActionContract | CardInstanceContract = field(kw_only=True)
    purpose: str = field(kw_only=True)
    synthetic_capacity: bool = field(kw_only=True)
    frame_hash: str
    kinds: tuple[str, ...]
    targets: tuple[str, ...]
    numerics: tuple[tuple[int, ...], ...]
    presence: tuple[tuple[bool, ...], ...]
    offsets: tuple[int, ...]
    slots: tuple[int, ...]
    table_hash: str

    @property
    def layout(self) -> StructuredLayout:
        return layout_for_contract(self.action_contract)

    def __post_init__(self) -> None:
        _hash(self.table_hash)
        self._validate_columns()
        if digest(self._content()) != self.table_hash:
            raise ContractError("candidate table hash mismatch")

    def _validate_columns(self) -> None:
        _validate_purpose(self.purpose, self.action_contract)
        if type(self.synthetic_capacity) is not bool or self.synthetic_capacity and self.purpose != "component":
            raise ContractError("synthetic capacity requires explicit boolean component classification")
        _hash(self.frame_hash)
        count = len(self.kinds)
        if not 1 <= count <= 65536 or any(type(v) is not tuple for v in
                (self.kinds, self.targets, self.numerics, self.presence, self.offsets, self.slots)):
            raise ContractError("invalid compact candidate columns")
        if not (len(self.targets) == len(self.numerics) == len(self.presence) == count
                and len(self.offsets) == count + 1 and self.offsets[0] == 0
                and self.offsets[-1] == len(self.slots)):
            raise ContractError("candidate shape/offset mismatch")
        layout = self.layout
        for index, kind in enumerate(self.kinds):
            if kind not in layout.action_kinds or self.targets[index] not in layout.targets:
                raise ContractError("unknown action kind/relative target")
            if is_card_instance_layout(layout):
                targeted = kind in ("play_sequence", "sell", "buy")
                if (targeted and self.targets[index] not in ("self", "opponent")
                        or not targeted and self.targets[index] != "omitted"):
                    raise ContractError("card-instance target presence mismatch")
            integer(self.offsets[index], 0, len(self.slots))
            integer(self.offsets[index + 1], self.offsets[index],
                    min(len(self.slots), self.offsets[index] + 128))
            if (type(self.numerics[index]) is not tuple or type(self.presence[index]) is not tuple
                    or len(self.numerics[index]) != 4 or len(self.presence[index]) != 4):
                raise ContractError("invalid candidate numeric row")
            for number, present in zip(self.numerics[index], self.presence[index], strict=True):
                integer(number, -(2**31), 2**32 - 1)
                if type(present) is not bool or (not present and number != 0):
                    raise ContractError("invalid numeric presence")
        if self.synthetic_capacity:
            for slot in self.slots:
                integer(slot, 0, 17)
        else:
            validate_game_references(self.slots[start:end] for start, end in zip(self.offsets[:-1], self.offsets[1:], strict=True))

    def _content(self) -> Json:
        # Hash the validated immutable columns using the original canonical fields.
        return {
            "action_contract": asdict(self.action_contract),
            "purpose": self.purpose,
            "synthetic_capacity": self.synthetic_capacity,
            "frame_hash": self.frame_hash,
            "kinds": self.kinds,
            "targets": self.targets,
            "numerics": self.numerics,
            "presence": self.presence,
            "offsets": self.offsets,
            "slots": self.slots,
        }

    @classmethod
    def _from_columns(
        cls, frame_hash: str, kinds: tuple[str, ...], targets: tuple[str, ...],
        numerics: tuple[tuple[int, ...], ...], presence: tuple[tuple[bool, ...], ...],
        offsets: tuple[int, ...], slots: tuple[int, ...], *, action_contract: ActionContract | CardInstanceContract,
        purpose: str, synthetic_capacity: bool,
    ) -> CandidateTable:
        # Only the producers call this constructor. Derive the digest from
        # the final immutable columns.
        table = object.__new__(CandidateTable)
        for key, item in (("action_contract", action_contract), ("purpose", purpose),
                          ("synthetic_capacity", synthetic_capacity), ("frame_hash", frame_hash),
                          ("kinds", kinds), ("targets", targets), ("numerics", numerics),
                          ("presence", presence), ("offsets", offsets), ("slots", slots)):
            object.__setattr__(table, key, item)
        table._validate_columns()
        table_hash = digest(table._content())
        if cls is not CandidateTable:
            # Honor caller-defined constructors outside the built-in producer path.
            return cls(frame_hash=frame_hash, kinds=kinds, targets=targets, numerics=numerics, presence=presence,
                       offsets=offsets, slots=slots, table_hash=table_hash, action_contract=action_contract,
                       purpose=purpose, synthetic_capacity=synthetic_capacity)
        object.__setattr__(table, "table_hash", table_hash)
        return table

    @classmethod
    def from_actions(cls, frame: DecisionFrame, actions: tuple[Json, ...] | list[Json],
                     max_positions: int = 128, *, action_contract: ActionContract | CardInstanceContract, purpose: str,
                     synthetic_capacity: bool) -> CandidateTable:
        _validate_purpose(purpose, action_contract)
        if not frame.matches_action_contract(action_contract):
            raise ContractError("candidate contract/frame layout mismatch")
        integer(max_positions, 1, 128)
        context = _ActionContext.from_frame(frame)
        kinds: list[str] = []
        targets: list[str] = []
        numerics: list[tuple[int, ...]] = []
        presence: list[tuple[bool, ...]] = []
        offsets = [0]
        slots: list[int] = []
        needs_roundtrip = (cls is not CandidateTable or type(actions) not in (tuple, list)
                           or type(frame) not in (DecisionFrame, _CardInstanceDecisionFrame,
                                                  _CorrectedCardInstanceDecisionFrame, _DefenseV3DecisionFrame))
        for action in actions:
            try:
                action = _snapshot_json(action)
            except (_NonPlainJSON, RecursionError):
                needs_roundtrip = True
                if isinstance(action, dict):
                    action = dict(action)
            _validate_action_context(action, context, synthetic=synthetic_capacity, slots=slots,
                                     max_positions=max_positions)
            kinds.append(action["type"])
            target = ("omitted" if "target" not in action else "null" if action["target"] is None
                      else "self" if action["target"] == frame.actor else "opponent")
            targets.append(target)
            numerics.append(tuple(int(action.get(key, 0)) for key in NUMERIC_FIELDS))
            presence.append(tuple(key in action for key in NUMERIC_FIELDS))
            offsets.append(len(slots))
        result = cls._from_columns(frame.frame_hash, tuple(kinds), tuple(targets), tuple(numerics), tuple(presence),
                                   tuple(offsets), tuple(slots), action_contract=action_contract, purpose=purpose,
                                   synthetic_capacity=synthetic_capacity)
        if needs_roundtrip:
            result._validate_context(context)
        return result

    def validate(self, frame: DecisionFrame) -> None:
        if not frame.matches_action_contract(self.action_contract) or self.frame_hash != frame.frame_hash:
            raise ContractError("candidate frame mismatch")
        self._validate_context(_ActionContext.from_frame(frame))

    def _validate_context(self, context: _ActionContext) -> None:
        if any(slot >= len(context.references) for slot in self.slots):
            raise ContractError("candidate slot not in original own view")
        layout = self.layout
        for index in range(len(self.kinds)):
            action = self._to_action(index, context.actor, context.references, layout)
            _validate_action_context(action, context, synthetic=self.synthetic_capacity)
            if (tuple(int(action.get(key, 0)) for key in NUMERIC_FIELDS) != self.numerics[index]
                    or tuple(key in action for key in NUMERIC_FIELDS) != self.presence[index]):
                raise ContractError("noncanonical candidate numeric encoding")

    def to_action(self, index: int, original_frame: DecisionFrame, *, validate: bool = True) -> Json:
        layout = self.layout
        if is_card_instance_layout(layout) and self.synthetic_capacity:
            raise ContractError("synthetic card-instance table cannot reconstruct a submit-ready Action")
        if not original_frame.matches_action_contract(self.action_contract) or original_frame.frame_hash != self.frame_hash:
            raise ContractError("selection original frame mismatch")
        context = _ActionContext.from_frame(original_frame)
        action = self._to_action(index, context.actor, context.references, layout)
        if validate or is_card_instance_layout(layout):
            _validate_action_context(action, context)
        return action

    def _to_action(self, index: int, actor: int, refs: tuple[Any, ...], layout: StructuredLayout) -> Json:
        integer(index, 0, len(self.kinds) - 1)
        row = self.slots[self.offsets[index]:self.offsets[index + 1]]
        if any(slot >= len(refs) for slot in row):
            raise ContractError("foreign candidate reference")
        elements = [refs[slot] for slot in row]
        kind = self.kinds[index]
        action: Json = {"type": kind}
        if is_card_instance_layout(layout):
            if kind in ("play_sequence", "respond"):
                action["ordered_card_refs"] = elements
            elif kind in ("discard", "sacrifice"):
                action["card_refs"] = elements
            elif kind in ("exchange", "sell", "buy", "invoke_phenomenon"):
                if len(elements) != (2 if kind == "sell" else 1):
                    raise ContractError("invalid v2 action reference count")
                action["card_ref"] = elements[0]
                if kind == "sell":
                    action["sold_card_ref"] = elements[1]
            elif elements:
                raise ContractError("unexpected action references")
        elif kind in ("play_sequence", "respond_sequence"):
            action["ordered_elements" if kind == "play_sequence" else "ordered_defenses"] = elements
        elif kind in ("respond", "discard", "sacrifice"):
            if any(ref["source"] != "hand_artifact" for ref in elements):
                raise ContractError("action requires hand references")
            action["ordered_defenses" if kind == "respond" else "instance_ids"] = [e["instance_id"] for e in elements]
        elif kind in ("exchange", "buy", "sell"):
            if len(elements) != (2 if kind == "sell" else 1) or any(e["source"] != "hand_artifact" for e in elements):
                raise ContractError("invalid trade carrier references")
            action["artifact"] = elements[0]["instance_id"]
            if kind == "sell":
                action["sold_artifact"] = elements[1]["instance_id"]
        elif elements:
            raise ContractError("unexpected action references")
        target = self.targets[index]
        if target != "omitted":
            action["target"] = None if target == "null" else actor if target == "self" else 3 - actor
        for key, number, present in zip(NUMERIC_FIELDS, self.numerics[index], self.presence[index], strict=True):
            if present:
                if key == "accept" and number not in (0, 1):
                    raise ContractError("noncanonical buy acceptance encoding")
                action[key] = bool(number) if key == "accept" else number
        return action


def _action_refs(action: Json, layout: StructuredLayout = LEGACY_LAYOUT) -> list[Any]:
    kind = action["type"]
    if is_card_instance_layout(layout):
        if kind in ("play_sequence", "respond"):
            return action["ordered_card_refs"]
        if kind in ("discard", "sacrifice"):
            return action["card_refs"]
        if kind in ("exchange", "buy", "invoke_phenomenon"):
            return [action["card_ref"]]
        return [action["card_ref"], action["sold_card_ref"]] if kind == "sell" else []
    if kind in ("play_sequence", "respond_sequence"):
        elements = action["ordered_elements" if kind == "play_sequence" else "ordered_defenses"]
        if not isinstance(elements, list):
            raise ContractError("ordered element list required")
        return elements
    keys = ("artifact", "sold_artifact") if kind == "sell" else ("artifact",) if kind in ("buy", "exchange") else ()
    ids = ([action[key] for key in keys] if keys else
           action.get("instance_ids", action.get("ordered_defenses", [])))
    if not isinstance(ids, list):
        raise ContractError("ordered reference list required")
    return [{"source": "hand_artifact", "instance_id": item} for item in ids]


@dataclass(frozen=True)
class _ActionContext:
    actor: int
    references: tuple[Any, ...]
    reference_slots: dict[str, int]
    descriptors: Json
    layout: StructuredLayout

    @classmethod
    def from_frame(cls, frame: DecisionFrame) -> _ActionContext:
        # One call-local owned decode. Never retained across participants or
        # frames, and never exposed as mutable policy/global cache state.
        raw = frame.raw
        own = raw["observation"]["own"]
        references: tuple[Any, ...]
        if is_card_instance_layout(frame.layout):
            # The frame already checked that CardInstance references are opaque strings.
            references = tuple(card["card_ref"] for card in own["cards"])
            keys = references
        else:
            references = tuple(
                [{"source": "hand_artifact", "instance_id": card["instance_id"]} for card in own["hand"]]
                + [{"source": "learned_miracle", "definition_id": name} for name in own["learned_miracles"]]
            )
            keys = tuple(canonical(ref) for ref in references)
        return cls(frame.actor, references, {key: slot for slot, key in enumerate(keys)},
                   {item["type"]: item for item in raw["typed_metadata"]}, frame.layout)


def _validate_action_context(
    action: Json, context: _ActionContext, *, synthetic: bool = False, slots: list[int] | None = None,
    max_positions: int | None = None,
) -> None:
    descriptors = context.descriptors
    if not isinstance(action, dict) or action.get("type") not in descriptors:
        raise ContractError("action kind not in typed metadata")
    desc = descriptors[action["type"]]
    closed(action, {"type"} | set(desc["required_fields"]), set(desc["optional_fields"]))
    card_instance = is_card_instance_layout(context.layout)
    if card_instance:
        if synthetic:
            card_v2.dataset_action(action, action_schema_version="2")
        else:
            card_v2.check_action(action)
    for field_name in ("ordered_elements", "ordered_defenses", "instance_ids"):
        if field_name in action and not isinstance(action[field_name], list):
            raise ContractError("ordered action array required")
    refs = _action_refs(action, context.layout)
    if max_positions is not None and len(refs) > max_positions:
        raise ContractError("candidate exceeds position capacity")
    for ref in refs:
        slot = context.reference_slots.get(ref if card_instance else canonical(ref))
        if slot is None:
            raise ContractError("action reference not owned")
        if slots is not None:
            slots.append(slot)
    if "target" in action and action["target"] is not None:
        integer(action["target"], 1, 2)
    if "target" in desc["required_fields"] and action["target"] is None:
        raise ContractError("required target cannot be null")
    for key in ("hp", "mp", "money"):
        if key in action:
            integer(action[key], -(2**31) if key == "hp" else 0,
                    2**31 - 1 if key == "hp" else 2**32 - 1)
    if "accept" in action and type(action["accept"]) is not bool:
        raise ContractError("buy acceptance must be boolean")


@dataclass(frozen=True)
class Selection:
    table_hash: str
    index: int
    policy_version: str
    logprob: float | None = None
    value: float | None = None

    def __post_init__(self) -> None:
        _hash(self.table_hash)
        integer(self.index, 0, 65535)
        if not isinstance(self.policy_version, str) or not self.policy_version:
            raise ContractError("policy identity required")
        for number in (self.logprob, self.value):
            if number is None:
                continue
            if type(number) not in (int, float) or not math.isfinite(number):
                raise ContractError("nonfinite selection output")
        if self.logprob is not None and self.logprob > 0:
            raise ContractError("positive log probability")

    def validate(self, table: CandidateTable, frame: DecisionFrame) -> Json:
        if self.table_hash != table.table_hash:
            raise ContractError("selection table mismatch")
        table.validate(frame)
        return table.to_action(self.index, frame)
