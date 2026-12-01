"""Trusted producers derive hashes once and strict readers verify them."""

import hashlib
import random
from dataclasses import asdict, fields, replace
from types import SimpleNamespace

import pytest

from gf_common import card_instance_validation, structured
from gf_common.action_contract import engineering_contract
from gf_common.card_instance import (
    ActionConfigV3,
    card_instance_contract,
    corrected_card_instance_contract,
    defense_v3_card_instance_contract,
    is_corrected_contract,
)
from gf_common.card_instance_rules import card_instance_rules
from gf_common.diverse_actions import (
    NumericCosts,
    PublicCandidateGeneratorV2,
    PublicCandidateGeneratorV3,
)
from gf_common.domain import ContractError, canonical
from gf_common.structured import (
    ActionConfigV2,
    CandidateTable,
    DecisionFrame,
    EventBank,
    event_delta,
)
from gf_common.structured_layout import (
    CORRECTED_CARD_INSTANCE_LAYOUT,
    LEGACY_LAYOUT,
    layout_for_contract,
)
from gf_common.structured_wire import (
    frame_dict,
    parse_frame,
    parse_report,
    parse_report_v3,
    parse_table,
)
from tests.card_instance_action_support import inputs
from tests.test_simulator_defense_v3 import original_v3

CARD_INSTANCE_PROFILES = (
    pytest.param(card_instance_contract, id="original"),
    pytest.param(corrected_card_instance_contract, id="corrected"),
    pytest.param(defense_v3_card_instance_contract, id="defense-v3"),
)


@pytest.fixture(params=(pytest.param(engineering_contract, id="legacy"), *CARD_INSTANCE_PROFILES))
def decision(request, make_input):
    contract = request.param()
    layout = layout_for_contract(contract)
    if layout is LEGACY_LAYOUT:
        value = make_input(hand=("bronze-club",), learned=("fireball",))
    else:
        value = inputs([("bronze-club", None), ("fireball", "learned")])
        if contract.requires_direct_defense:
            value = original_v3(value)
    value = replace(value, events=({"type": "action_accepted", "player": 1},))
    bank = EventBank(1, '判断 "payload":{}', layout=layout, action_contract=contract)
    bank.append(event_delta(1, bank.episode, 0, bank.boundary.prefix_hash, value.events,
                            layout=layout, action_contract=contract))
    return value, bank, contract


@pytest.fixture
def sha_preimages(monkeypatch):
    preimages = []
    sha256 = hashlib.sha256

    class TrackedHash:
        def __init__(self, data=b"", **kwargs):
            self.preimage = bytearray(data)
            self.hasher = sha256(data, **kwargs)

        def update(self, data):
            self.preimage.extend(data)
            self.hasher.update(data)

        def hexdigest(self):
            preimages.append(bytes(self.preimage))
            return self.hasher.hexdigest()

    monkeypatch.setattr(hashlib, "sha256", TrackedHash)
    return preimages, sha256


def test_frame_producer_matches_independent_binding_once(decision, sha_preimages, monkeypatch):
    value, bank, contract = decision
    preimages, sha256 = sha_preimages
    validate_input = structured._validate_input
    validations = []

    def tracked(*args):
        validations.append(1)
        return validate_input(*args)

    monkeypatch.setattr(structured, "_validate_input", tracked)
    frame = DecisionFrame.from_input(value, bank, 0, layout=bank.layout)
    wire = frame_dict(frame, layout=bank.layout, action_contract=contract)
    binding = {key: item for key, item in wire.items() if key != "frame_hash"}
    if bank.layout is not LEGACY_LAYOUT:
        binding.update(input_recipe=bank.layout.input_recipe,
                       policy_input_version=bank.layout.policy_input_version)
    if bank.layout is CORRECTED_CARD_INSTANCE_LAYOUT:
        binding["action_contract"] = asdict(frame.raw_action_contract)
    expected = canonical(binding).encode()
    assert preimages.count(expected) == 1
    assert len(validations) == 1
    assert frame.frame_hash == sha256(expected).hexdigest()
    assert frame._binding() == binding

    original = frame.raw
    value.observation["own"]["hp"] = -13
    value.action_options["action_options"]["valid_targets"].clear()
    next(iter(value.catalog.values()))["definition_id"] = "mutated"
    value.typed_metadata[0]["required_fields"]["injected"] = {}
    assert frame.raw == original
    assert frame.payload == canonical(original).encode()
    assert frame.bank_view(bank.view()).events() == value.events

    preimages.clear()
    assert parse_frame(wire, layout=bank.layout, action_contract=contract) == frame
    assert preimages.count(expected) == 1
    assert replace(frame) == frame
    frame_fields = {field.name: getattr(frame, field.name) for field in fields(frame)}
    with pytest.raises(ContractError, match="frame hash mismatch"):
        type(frame)(**(frame_fields | {"frame_hash": "0" * 64}))
    with pytest.raises(ContractError, match="frame hash mismatch"):
        replace(frame, frame_hash="0" * 64)
    with pytest.raises(ContractError, match="frame hash mismatch"):
        parse_frame(wire | {"frame_hash": "0" * 64}, layout=bank.layout, action_contract=contract)
    with pytest.raises(ContractError, match="shape mismatch"):
        replace(frame, payload=b" " + frame.payload)


def test_candidate_producers_match_independent_binding_once(decision, sha_preimages, monkeypatch):
    value, bank, contract = decision
    frame = DecisionFrame.from_input(value, bank, 0, layout=bank.layout)
    preimages, sha256 = sha_preimages
    calls = []
    validate_action = structured._validate_action_context

    def tracked(*args, **kwargs):
        calls.append(1)
        return validate_action(*args, **kwargs)

    monkeypatch.setattr(structured, "_validate_action_context", tracked)
    if bank.layout is LEGACY_LAYOUT:
        generator = PublicCandidateGeneratorV2(ActionConfigV2(action_contract=contract), clock=lambda: 0.)
    else:
        generator = PublicCandidateGeneratorV3(ActionConfigV3(action_contract=contract), rules=card_instance_rules(),
                                               clock=lambda: 0.)
    purposes = (("component", generator.generate),)
    if is_corrected_contract(contract):
        purposes += (("qualified_game", generator.generate_game),)

    for purpose, generate in purposes:
        preimages.clear()
        result = generate(frame, bank.view(), random.Random(17), NumericCosts())
        table = result.table
        wire = asdict(table)
        expected = canonical({key: item for key, item in wire.items() if key != "table_hash"}).encode()
        assert preimages.count(expected) == 1
        assert table.table_hash == result.report.table_hash == sha256(expected).hexdigest()

        actions = [table.to_action(index, frame) for index in range(len(table.kinds))]
        calls.clear()
        preimages.clear()
        options = {"action_contract": contract, "purpose": purpose, "synthetic_capacity": False}
        made = CandidateTable.from_actions(frame, actions, **options)
        assert calls == [1] * len(actions)
        assert preimages.count(expected) == 1
        assert made == table
        actions[0]["type"] = "mutated"
        for action in actions:
            for field in ("ordered_elements", "ordered_card_refs", "instance_ids", "card_refs"):
                if field in action:
                    action[field].clear()
        assert asdict(made) == wire

        preimages.clear()
        assert parse_table(wire, layout=bank.layout, **options) == table
        assert preimages.count(expected) == 1
        assert replace(table) == table
        with pytest.raises(ContractError, match="candidate table hash mismatch"):
            type(table)(**(wire | options | {"table_hash": "0" * 64}))
        with pytest.raises(ContractError, match="candidate table hash mismatch"):
            replace(table, table_hash="0" * 64)
        with pytest.raises(ContractError, match="candidate table hash mismatch"):
            parse_table(wire | {"table_hash": "0" * 64}, layout=bank.layout, **options)


def test_owned_event_views_reuse_the_append_chain(decision, sha_preimages):
    value, bank, contract = decision
    preimages, sha256 = sha_preimages
    first_event = value.events[0]
    first = bank.boundary
    early = bank.view()
    assert preimages == []

    second_event = {"type": "action_accepted", "player": 2}
    expected = bytes.fromhex(first.prefix_hash) + canonical(second_event).encode()
    delta = event_delta(1, bank.episode, first.end, first.prefix_hash, [second_event],
                        layout=bank.layout, action_contract=contract)
    second = bank.append(delta)
    assert preimages == [expected]
    assert second.prefix_hash == sha256(expected).hexdigest()
    second_event["player"] = 42

    preimages.clear()
    full = bank.view()
    assert full.events() == (first_event, {"type": "action_accepted", "player": 2})
    assert full.prefix(first) == bank.view(first) == early
    assert early.events() == (first_event,)
    assert preimages == []
    with pytest.raises(ContractError, match="boundary mismatch"):
        full.prefix(replace(first, prefix_hash="0" * 64))
    assert replace(full) == full
    assert preimages.count(expected) == 1
    with pytest.raises(ContractError, match="event prefix hash mismatch"):
        replace(full, _prefixes=(*full._prefixes[:-1], "0" * 64))

    foreign = EventBank(2, bank.episode, layout=bank.layout, action_contract=contract)
    with pytest.raises(ContractError, match="continuity mismatch"):
        foreign.append(delta)
    with pytest.raises(ContractError, match="boundary mismatch"):
        bank.view(foreign.boundary)

    # Append has historically allowed a duck-typed delta. That cannot make
    # unvalidated event bytes eligible for a trusted view of the new boundary.
    bank.append(SimpleNamespace(layout=bank.layout, raw_action_contract=bank.raw_action_contract,
                                actor=bank.actor, episode=bank.episode, start=second.end,
                                previous_hash=second.prefix_hash, _events=(b'{"type":"hidden"}',)))
    with pytest.raises(ContractError, match="unknown player event"):
        bank.view()
    assert bank.view(second) == full


def test_exact_delta_with_custom_event_encoding_still_requires_strict_view(decision):
    _, bank, contract = decision

    class EncodedDifferently(dict):
        validations = 0

        def items(self):
            self.validations += 1
            return super().items() if self.validations == 1 else {"type": "hidden"}.items()

    start = bank.boundary
    delta = event_delta(1, bank.episode, start.end, start.prefix_hash,
                        [EncodedDifferently(type="action_accepted", player=1)],
                        layout=bank.layout, action_contract=contract)
    assert delta.events == ({"type": "hidden"},)
    bank.append(delta)
    with pytest.raises(ContractError, match="unknown player event"):
        bank.view()


def test_search_report_reuses_digests_bound_to_actual_costs_and_rules(decision, sha_preimages):
    value, bank, contract = decision
    frame = DecisionFrame.from_input(value, bank, 0, layout=bank.layout)
    bank_view = bank.view()
    preimages, sha256 = sha_preimages
    costs = NumericCosts()
    expected_costs = canonical(asdict(costs)).encode()
    expected_rules = None
    if bank.layout is LEGACY_LAYOUT:
        generator = PublicCandidateGeneratorV2(ActionConfigV2(action_contract=contract), clock=lambda: 0.)
    else:
        rules = card_instance_rules()
        config = ActionConfigV3(action_contract=contract)
        expected_rules = canonical({"generator_version": config.generator, "input_recipe": contract.input_recipe,
                                    "action_contract": asdict(contract), "rules": asdict(rules)}).encode()
        generator = PublicCandidateGeneratorV3(config, rules=rules, clock=lambda: 0.)

    report = generator.generate(frame, bank_view, random.Random(17), costs).report
    assert generator.generate(frame, bank_view, random.Random(17), costs).report == report
    assert preimages.count(expected_costs) == 1
    assert report.numeric_costs_hash == sha256(expected_costs).hexdigest()
    if expected_rules is not None:
        assert preimages.count(expected_rules) <= 1
        assert report.rule_signature == sha256(expected_rules).hexdigest()
        with pytest.raises(ContractError, match="rule signature mismatch"):
            replace(report, rule_signature="0" * 64)
    with pytest.raises(ContractError, match="numeric cost binding mismatch"):
        replace(report, numeric_costs=replace(costs, candidate_chunk=17))

    preimages.clear()
    raw = asdict(report)
    if expected_rules is None:
        assert parse_report(raw, action_contract=contract) == report
    else:
        assert parse_report_v3(raw, action_contract=contract, rules=rules) == report
    assert preimages.count(expected_costs) == 1


def test_frame_rejects_custom_observation_encoding_with_hidden_fields(decision):
    value, bank, _ = decision

    class HiddenObservation(dict):
        def items(self):
            return (dict.copy(self) | {"hidden_extra": True}).items()

    with pytest.raises(ContractError, match="invalid fields"):
        DecisionFrame.from_input(replace(value, observation=HiddenObservation(value.observation)),
                                 bank, 0, layout=bank.layout)
    assert bank._last_frame is None


def test_frame_rejects_custom_action_options_encoding_with_foreign_fields(decision):
    value, bank, _ = decision

    class HiddenOptions(dict):
        def items(self):
            return (dict.copy(self) | {"hidden_extra": True}).items()

    value.action_options["action_options"] = HiddenOptions(value.action_options["action_options"])
    with pytest.raises(ContractError, match="invalid fields"):
        DecisionFrame.from_input(value, bank, 0, layout=bank.layout)
    assert bank._last_frame is None


@pytest.mark.parametrize("decision", CARD_INSTANCE_PROFILES, indirect=True)
def test_frame_validates_encoded_card_instance_catalog(decision):
    value, bank, _ = decision

    class DifferentOnSecondEncode(dict):
        calls = 0

        def items(self):
            self.calls += 1
            return (dict.copy(self) | ({"attack": 9999} if self.calls > 1 else {})).items()

    value.catalog["bronze-club"] = DifferentOnSecondEncode(value.catalog["bronze-club"])
    with pytest.raises(ContractError, match="perceived definition differs"):
        DecisionFrame.from_input(value, bank, 0, layout=bank.layout)
    assert bank._last_frame is None


@pytest.mark.parametrize("decision", CARD_INSTANCE_PROFILES, indirect=True)
def test_plain_input_is_detached_before_catalog_validation(decision, monkeypatch):
    value, bank, _ = decision
    original = value.catalog["bronze-club"]
    attack = original["attack"]
    digest = card_instance_validation.digest

    def change_caller_copy(definition):
        result = digest(definition)
        if definition["definition_id"] == "bronze-club":
            original["attack"] = 9999
        return result

    monkeypatch.setattr(card_instance_validation, "digest", change_caller_copy)
    frame = DecisionFrame.from_input(value, bank, 0, layout=bank.layout)
    assert original["attack"] == 9999
    assert frame.raw["catalog"]["bronze-club"]["attack"] == attack
    assert replace(frame) == frame


def test_custom_bank_must_pass_owner_and_prefix_validation(make_input):
    class InvalidEpisodeBank(EventBank):
        @property
        def episode(self):
            return ""

    class InvalidPrefixBank(EventBank):
        def __init__(self):
            super().__init__(1, "custom")
            self.valid_boundary = super().boundary
            self._prefixes[0] = "malformed"

        @property
        def boundary(self):
            return self.valid_boundary

    for bank, error in ((InvalidEpisodeBank(1, "custom"), "episode identity"),
                        (InvalidPrefixBank(), "invalid SHA256 digest")):
        with pytest.raises(ContractError, match=error):
            DecisionFrame.from_input(make_input(), bank, 0)
        assert bank._last_frame is None


def test_custom_frames_and_actions_keep_roundtrip_validation(make_input, monkeypatch):
    class CustomFrame(DecisionFrame):
        pass

    class InventedFieldFrame(DecisionFrame):
        @property
        def raw(self):
            raw = super().raw
            descriptor = next(item for item in raw["typed_metadata"] if item["type"] == "pray")
            descriptor["required_fields"]["invented"] = {}
            return raw

    class CustomAction(dict):
        pass

    bank = EventBank(1, "custom")
    frame = DecisionFrame.from_input(make_input(), bank, 0)
    frame_fields = {field.name: getattr(frame, field.name) for field in fields(frame)}
    options = {"action_contract": engineering_contract(), "purpose": "component", "synthetic_capacity": False}
    with pytest.raises(ContractError, match="invalid fields"):
        CandidateTable.from_actions(InventedFieldFrame(**frame_fields), [{"type": "pray", "invented": "value"}],
                                    **options)

    checks = []
    validate_context = CandidateTable._validate_context

    def track_validation(table, context):
        checks.append(1)
        return validate_context(table, context)

    monkeypatch.setattr(CandidateTable, "_validate_context", track_validation)
    plain = CandidateTable.from_actions(frame, [{"type": "pray"}], **options)
    assert checks == []
    assert CandidateTable.from_actions(CustomFrame(**frame_fields), [{"type": "pray"}], **options) == plain
    assert CandidateTable.from_actions(frame, [CustomAction(type="pray")], **options) == plain
    assert checks == [1, 1]
