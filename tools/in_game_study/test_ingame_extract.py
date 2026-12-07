from __future__ import annotations

import json
import math

import pytest

from tools.in_game_study.extract import (
    ARCHIVE_SHA256,
    ATTACK_COLUMNS,
    PUBLIC_COLUMNS,
    attack_state,
    check_cohort,
    encode_ownership,
    file_sha,
    journal,
    public_state,
    refill_evidence,
    repair_receipt,
)
from tools.initial_hand_study.extract import RUN_ID, Policy


def test_matched_public_learned_not_double_counted_in_hidden_hand():
    codes = {"blade": 1, "spark": 2}
    opponent = [
        {"definition_id": "spark", "kind": "miracle", "state": "learned"},
        {"definition_id": "spark", "kind": "miracle", "state": "unused"},
        {"definition_id": "blade", "kind": "artifact"},
        {"definition_id": "blade", "kind": "artifact"},
    ]
    actual, public = encode_ownership([], opponent, ["spark"], codes)
    assert actual == [[], [298, 1, 1]]
    assert public == [594]
    with pytest.raises(ValueError, match="public learned"):
        encode_ownership([], opponent, [], codes)


def test_observation_fog_keeps_missing_values_distinct_from_zero():
    own = {"hp": 0, "mp": 20, "money": 10, "ascended": False, "guardian": None,
           "status": {"disease": None, "dream": False, "fog": True, "flash": False, "dark_cloud": False}}
    state = dict(zip(PUBLIC_COLUMNS, public_state(
        {"turn": 1, "viewer_player_id": 1, "first_player": 1, "active_player": 2, "end_times": False,
         "required_choice": "defense", "phase": "awaiting_response", "own": own,
         "opponent": {"ascended": False}},
    ), strict=True))
    assert state["own_hp"] == state["opp_hp"] == 0
    assert state["own_hp_visible"] == 1 and state["opp_hp_visible"] == 0
    assert state["own_fog"] == 1 and state["opp_status_visible"] == 0


def test_attack_uses_only_unambiguous_last_preceding_same_turn_declaration():
    declaration = {"type": "attack_declared", "target": 2, "attack": 30,
                   "attribute": "fire", "definition_ids": ["spark"]}
    fields = dict(zip(ATTACK_COLUMNS, attack_state("defense", 2, True, [declaration]), strict=True))
    assert fields["attack_value"] == 0.75
    assert fields["attack_attribute_fire"] == fields["attack_attribute_visible"] == 1
    assert fields["attack_attacker_visible"] == 0
    for choice, same_turn, preceding in (
        ("turn_action", True, [declaration]), ("defense", False, [declaration]),
        ("defense", True, [declaration, {"type": "damage_applied", "player": 2}]),
        ("defense", True, [declaration, {**declaration, "target": 1}]),
    ):
        assert attack_state(choice, 2, same_turn, preceding) == [0.0] * len(ATTACK_COLUMNS)


def test_dream_concealed_draw_still_records_confirmed_refill():
    event = {"type": "artifact_drawn", "player": 2, "definition_id": "concealed"}
    assert refill_evidence([event], 2, {"blade": 1}) == (True, 0)
    assert refill_evidence([event], 1, {"blade": 1}) == (False, 0)
    known_draw = dict(event, definition_id="blade")
    assert refill_evidence([event, known_draw], 2, {"blade": 1}) == (True, 1)
    with pytest.raises(KeyError, match="bogus"):
        refill_evidence([dict(event, definition_id="bogus")], 2, {"blade": 1})


def test_unacknowledged_or_wrong_scope_critic_cannot_be_used():
    outcome = {"win": {"winner": 1}}
    flags = {"episode_id": "episode", "game_id": "game", "policy_ids": ["policy", "policy"]}
    files = {"inference.json": "inf", "weights.pt": "weight"}
    policy = Policy("mlp", 0, files)
    header = {
        "kind": "header", "run_id": RUN_ID, "schema_version": 6, "viewer": 1,
        "episode_id": "episode", "game_id": "game", "policy": "policy",
        "sampling_seed": 7, "model_id": "mlp", "reward_version": "natural-terminal-v1",
        "neural": {"files": [{"path": key, "sha256": value} for key, value in files.items()]},
    }
    observation = {"feature": "same revision"}
    command = {"command_id": "one", "expected_revision": 3}
    decision = {
        "kind": "decision", "decision": 0, "command": command,
        "frame": {"actor": 1, "episode": "episode", "revision": 3, "payload": {"observation": observation}},
        "selection": {"policy_version": "policy", "value": 0.5},
    }
    acknowledgement = {
        "kind": "acknowledgement", "decision": 0,
        "response": {"command_id": "one", "previous_revision": 3, "state_revision": 4,
                     "status": "terminal", "result": outcome},
    }
    transition = {"kind": "transition", "decision": 0, "terminal": True, "next_decision": None, "reward": 1}
    terminal = {
        "kind": "end", "end_kind": "natural", "pending_decisions": [], "simulator_abort_reason": None,
        "outcome": outcome, "terminal_reward": 1,
        "final_observation": {"result": outcome, "viewer_player_id": 1, "phase": "terminal"},
    }

    def parse(*middle, actual_header=header, actual_policy=policy):
        raw = b"".join(json.dumps(item).encode() + b"\n" for item in (actual_header, *middle, terminal))
        return journal(raw, 0, len(raw), flags, {"sampling_seeds": [7, 8]}, 1, outcome, actual_policy)

    assert parse(decision, acknowledgement, transition) == {3: (0, observation, 4, 0.5)}
    with pytest.raises(ValueError, match="population"):
        parse(decision, transition)
    with pytest.raises(ValueError, match="acceptance"):
        parse(decision, dict(acknowledgement, response=dict(acknowledgement["response"], command_id="other")),
              transition)
    with pytest.raises(ValueError, match="acceptance"):
        parse(dict(decision, selection=dict(decision["selection"], policy_version="other")),
              acknowledgement, transition)
    baseline_header = dict(header, model_id="heuristic", neural=None)
    baseline_policy = Policy("heuristic", None, {})
    baseline_choice = dict(decision, selection={"policy_version": "policy", "value": None})
    _, matched, revision, critic = parse(
        baseline_choice, acknowledgement, transition, actual_header=baseline_header, actual_policy=baseline_policy,
    )[3]
    assert matched == observation and revision == 4 and math.isnan(critic)
    baseline_header.pop("neural")
    assert math.isnan(parse(baseline_choice, acknowledgement, transition,
                            actual_header=baseline_header, actual_policy=baseline_policy)[3][-1])
    with pytest.raises(ValueError, match="nonlearner"):
        parse(decision, acknowledgement, transition, actual_header=baseline_header, actual_policy=baseline_policy)


def test_transfer_scope_retains_only_verified_distinct_policies():
    current = Policy("mlp", 900, {"inference.json": "current"})
    older = Policy("mlp", 860, {"inference.json": "past"})
    labels = ["current-binding", "past-binding"]
    prior = {"dataset": "D3", "policy_ids": ["current-model", "past-model"],
             "scheduled_learners": [1], "policy_updates": [900, 860], "update": 901}
    check_cohort(prior, labels, [current, older])
    with pytest.raises(ValueError, match="distinct"):
        check_cohort(dict(prior, policy_ids=["same", "same"]), labels, [current, older])
    with pytest.raises(ValueError, match="lineage"):
        check_cohort(prior, labels, [older, current])
    baseline = Policy("heuristic_refresh", None, {})
    mixed = dict(prior, dataset="D2", policy_ids=["current-model", "baseline-policy"],
                 policy_updates=[900, None])
    check_cohort(mixed, ["current-binding", "baseline-policy"], [current, baseline])
    with pytest.raises(ValueError, match="baseline"):
        check_cohort(mixed, ["current-binding", "other-policy"], [current, baseline])


def test_repair_scope_keeps_verified_shards_bound_to_receipt(tmp_path):
    verified = tmp_path / "000001.npz"
    verified.write_bytes(b"verified numeric shard")
    receipt = tmp_path / "audit.json"
    receipt.write_text(json.dumps({
        "schema": "v9-d1-decisions-v1", "run_id": RUN_ID, "initial_sha256": ARCHIVE_SHA256,
        "public_columns": PUBLIC_COLUMNS, "attack_columns": ATTACK_COLUMNS, "updates": [1, 2],
        "batches": [
            {"update": 1, "failures": [], "sha256": file_sha(verified)},
            {"update": 2, "failures": [{"reason": "concealed"}]},
        ],
    }))
    _, scope = repair_receipt(receipt, tmp_path)
    assert scope == [2]
    verified.write_bytes(b"changed")
    with pytest.raises(ValueError, match="recorded digest"):
        repair_receipt(receipt, tmp_path)
