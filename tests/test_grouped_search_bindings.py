"""Version compatibility at the native grouped search producer and audit boundaries."""

import json
import tomllib
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from gf_cli import rust_player_entry
from gf_cli.config import load_config, require_storage_command
from gf_cli.hpo_config import campaign_config, materialize_hpo_run, normalized_rust_player_hpo
from gf_common.card_instance import action_config_v3, defense_v3_card_instance_contract
from gf_common.card_instance_rules import card_instance_rules, rule_signature
from gf_common.diverse_actions import PublicCandidateGeneratorV3
from gf_common.domain import ContractError, DecisionInput, RuntimePolicyBinding, digest
from gf_common.refresh_heuristic import RefreshOptions, refresh_policy_label
from gf_common.structured import DecisionFrame, EventBank, event_delta
from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT
from gf_common.structured_wire import delta_dict, frame_dict, parse_report_v3, parse_selection
from gf_simulator_client.card_instance_episode import CardInstanceEpisode, episode_initial
from gf_training.card_instance_journal import _Context
from gf_training.hpo_config import effective_settings
from tools.model5_comparison_config import comparison_config

ROOT = Path(__file__).resolve().parents[1]
GROUPED = "public-card-instance-grouped-v6"
GROUPED_V7 = "public-card-instance-grouped-v7"
DIVERSE = "public-card-instance-diverse-v5"
BASE = ROOT / "configs/experiments/hpo-rust-mlp-shared-testserver-base.toml"


@pytest.mark.parametrize("generator", [GROUPED, GROUPED_V7])
def test_grouped_opt_in_preserves_public_rule_and_layout_identity(generator):
    v5 = load_config(BASE).config.actions
    assert v5.generator == DIVERSE
    grouped = action_config_v3(asdict(v5) | {"generator": generator})
    assert type(grouped) is type(v5) and grouped == replace(v5, generator=generator)
    assert digest(asdict(grouped)) != digest(asdict(v5))
    rules = card_instance_rules()
    assert rule_signature(grouped.action_contract, rules) == rule_signature(v5.action_contract, rules)
    assert CORRECTED_CARD_INSTANCE_LAYOUT.generator == DIVERSE

    with pytest.raises(ContractError, match="action recipe"):
        replace(grouped, action_contract=defense_v3_card_instance_contract())
    with pytest.raises(ContractError, match="action recipe"):
        replace(grouped, generator="public-card-instance-grouped-v8")


@pytest.mark.parametrize("generator", [GROUPED, GROUPED_V7])
def test_unavailable_live_generators_refuse_grouped_recipe_before_play(generator):
    loaded = load_config(BASE, {"actions": {"generator": generator}})
    with pytest.raises(ContractError, match="grouped"):
        PublicCandidateGeneratorV3(loaded.config.actions, rules=card_instance_rules())

    with pytest.raises(ContractError, match="grouped"):
        require_storage_command(loaded.config, "collect")


@pytest.mark.parametrize("generator", [GROUPED, GROUPED_V7])
def test_grouped_evaluation_requires_the_owned_rust_entry(generator):
    import asyncio

    from gf_cli.card_instance import collect_hpo_evaluation

    loaded = load_config(BASE, {"actions": {"generator": generator}})
    with pytest.raises(ContractError, match="standalone"):
        asyncio.run(collect_hpo_evaluation(loaded, None, gpu_job=None,
                                           artifact_inputs=None, _cleanup_observation=None))


@pytest.mark.parametrize("generator", [GROUPED, GROUPED_V7])
def test_standalone_config_round_trips_and_rejects_campaign_execution(tmp_path, generator):
    base = load_config(BASE, {"actions": {"generator": generator}})
    raw = comparison_config("U", tmp_path, updates=2, window=8, destination_gib=8)
    raw["operating"]["checkpoint_evaluation"] = {"enabled": False}
    campaign = campaign_config(raw, origin=ROOT, _pinned_base=base)
    settings = effective_settings(
        campaign.config.model, campaign.config.training, {}, layout=CORRECTED_CARD_INSTANCE_LAYOUT
    )
    loaded = materialize_hpo_run(
        campaign, settings, learning_seed=17, run_id="00000000-0000-0000-0000-000000000017"
    )
    restored = normalized_rust_player_hpo(loaded.effective, inputs=loaded.inputs)
    assert restored.sha256 == loaded.sha256 and restored.config.actions.generator == generator
    with pytest.raises(ContractError, match="standalone"):
        rust_player_entry.campaign_startup_preview(campaign)


def test_grouped_v7_checkpoint_campaign_materializes_but_cannot_launch_standalone(tmp_path):
    base = load_config(BASE, {"actions": {"generator": GROUPED_V7}})
    raw = comparison_config("U", tmp_path, updates=2, window=8, destination_gib=8)
    raw["operating"]["checkpoint_evaluation"] = {
        "enabled": True, "wall_seconds": 1200, "updates": [0, 1, 2], "game_concurrency": 8,
    }
    campaign = campaign_config(raw, origin=ROOT, _pinned_base=base)
    preview = rust_player_entry.campaign_startup_preview(campaign)
    assert preview["operating"]["checkpoint_evaluation"]["updates"] == (0, 1, 2)
    model = campaign.config.model
    settings = effective_settings(
        model, campaign.config.training, {}, layout=CORRECTED_CARD_INSTANCE_LAYOUT
    )
    run = materialize_hpo_run(
        campaign, settings, learning_seed=17, run_id="00000000-0000-0000-0000-000000000017"
    )
    assert normalized_rust_player_hpo(run.effective, inputs=run.inputs).sha256 == run.sha256
    with (
        pytest.raises(ContractError, match="hpo run"),
        rust_player_entry.prepare_hpo_operation(run, None, tmp_path, mode="fresh"),
    ):
        pytest.fail("scheduled grouped v7 reached standalone launch")

    v6_base = load_config(BASE, {"actions": {"generator": GROUPED}})
    v6_campaign = campaign_config(raw, origin=ROOT, _pinned_base=v6_base)
    with pytest.raises(ContractError, match="standalone"):
        rust_player_entry.campaign_startup_preview(v6_campaign)


@pytest.mark.parametrize("model_id", ["heuristic", "heuristic_refresh"])
def test_grouped_v7_heuristic_episode_searches_the_owned_public_prefix(model_id):
    import gf_native

    if dict(gf_native.build_info()).get("card_instance_grouped_search_v7") != GROUPED_V7:
        pytest.skip("v7 Native wheel required")
    actions = load_config(BASE, {"actions": {"generator": GROUPED_V7}}).config.actions
    rules = card_instance_rules()
    options = RefreshOptions()
    binding = RuntimePolicyBinding(model_id, asdict(options) if model_id == "heuristic_refresh" else None)
    initial = episode_initial(binding, 17, actions, rules)
    initial.update(purpose="qualified_game", synthetic_capacity=False)
    episode = CardInstanceEpisode(initial)

    fixture = ROOT / "native/tests/fixtures/defense_v3_live_own_view.json"
    case = json.loads(fixture.read_text())["fog"]
    raw = case["frame"]
    payload = raw["payload"]
    layout = CORRECTED_CARD_INSTANCE_LAYOUT
    contract = actions.action_contract
    bank = EventBank(raw["actor"], raw["episode"], layout=layout, action_contract=contract)
    delta = event_delta(bank.actor, bank.episode, 0, bank.boundary.prefix_hash, case["events"],
                        layout=layout, action_contract=contract)
    bank.append(delta)
    value = DecisionInput(payload["observation"], tuple(case["events"]), payload["history_end"],
                          tuple(payload["typed_metadata"]), payload["catalog"], payload["action_options"])
    frame = DecisionFrame.from_input(value, bank, 0, layout=layout)
    before = episode.search_rng.getstate()
    message = {"protocol_version": 3, "kind": "select", **episode.binding,
               "frame": frame_dict(frame, layout=layout, action_contract=contract),
               "delta": delta_dict(delta, layout=layout, action_contract=contract)}
    selected = episode.select(message)
    report = selected["generated"]["report"]
    assert report["generator_version"] == GROUPED_V7
    assert report["config_hash"] == digest(asdict(actions))
    assert report["rng_before"] == before and report["rng_after"] == episode.search_rng.getstate()
    expected = (refresh_policy_label(actions, rules, options) if model_id == "heuristic_refresh"
                else "heuristic-card-instance-v2")
    assert selected["selection"]["policy_version"] == expected


def test_grouped_v7_is_unavailable_in_a_resident_episode():
    actions = load_config(BASE, {"actions": {"generator": GROUPED_V7}}).config.actions
    initial = episode_initial(RuntimePolicyBinding("heuristic"), 17, actions, card_instance_rules())
    initial.update(purpose="qualified_game", synthetic_capacity=False)
    with pytest.raises(ContractError, match="native producer"):
        CardInstanceEpisode(initial, policy_loader=lambda *args: args[-1]())


def journal_report(generator):
    preset = ROOT / "configs/actions/card-instance-v3-shared-server.toml"
    fixture = ROOT / "native/tests/fixtures/card_instance_journal6_rules_v2.json"
    original = json.loads(fixture.read_text())["journals"][0]["rows"][2]
    actions = action_config_v3(tomllib.loads(preset.read_text())["actions"] | {
        "generator": generator,
        "max_candidates": original["search_report"]["selected"],
    })
    rules = card_instance_rules()
    raw = original["search_report"] | {
        "generator_version": generator,
        "config_hash": digest(asdict(actions)),
        "action_contract": asdict(actions.action_contract),
        "rule_signature": rule_signature(actions.action_contract, rules),
    }
    context = _Context(actions, rules)
    selection = parse_selection(original["selection"])
    context.policy = selection.policy_version
    context.numeric_costs_hash = raw["numeric_costs_hash"]
    context.neural = {} if selection.logprob is not None else None
    return context, raw, selection


@pytest.mark.parametrize(("generator", "other"), [(GROUPED, DIVERSE), (GROUPED_V7, GROUPED)])
def test_journal_rejects_report_generator_different_from_actions(generator, other):
    context, raw, selection = journal_report(generator)
    context.validate_report(context.parse_report(raw), selection)

    foreign = parse_report_v3(
        raw | {"generator_version": other}, action_contract=context.actions.action_contract,
        rules=context.rules,
    )
    with pytest.raises(ContractError, match="report/config/rules"):
        context.validate_report(foreign, selection)


@pytest.mark.parametrize("generator", [DIVERSE, GROUPED, GROUPED_V7])
def test_journal_binds_discovered_to_the_grouped_search_budget(generator):
    context, raw, selection = journal_report(generator)
    context.validate_report(context.parse_report(raw), selection)
    over_final_cap = context.parse_report(raw | {
        "discovered": context.actions.max_candidates + 1,
        "traversal_complete": False,
        "presentation_complete": False,
        "cutoff_reasons": ["search_time"],
    })
    if generator != DIVERSE:
        with pytest.raises(ContractError, match="report/config/rules"):
            context.validate_report(over_final_cap, selection)
    else:
        context.validate_report(over_final_cap, selection)


def test_native_baseline_rejects_report_from_a_different_generator():
    import gf_native

    fixture = ROOT / "tests/fixtures/rust_player_v5/originals.json"
    episode = json.loads(fixture.read_text())["episodes"][0]
    decision = episode["decisions"][0]
    payload = {
        "frame": decision["frame"],
        "events": decision["delta"]["events"],
        "actions": episode["actions"],
        "rules": episode["rules"],
        "generated": decision["generated"],
        "kind": "random",
        "rng_state": decision["policies"]["random"]["rng_before"],
        "state": None,
        "refresh_options": episode["refresh_options"],
    }
    assert json.loads(gf_native.player_select_v5(json.dumps(payload).encode()))["selection"] == (
        decision["policies"]["random"]["selection"]
    )
    payload["generated"]["report"]["generator_version"] = GROUPED
    with pytest.raises(ValueError, match="config/rule binding mismatch"):
        gf_native.player_select_v5(json.dumps(payload).encode())


@pytest.mark.parametrize("generator", [GROUPED, GROUPED_V7])
@pytest.mark.parametrize("unsupported", ["checkpoint", "window", "multiple-waves", "unstaged", "fixed"])
def test_standalone_preflight_rejects_other_producers(tmp_path, unsupported, generator):
    base = load_config(BASE, {"actions": {"generator": generator}})
    raw = comparison_config("U", tmp_path, updates=2, window=8, destination_gib=8)
    raw["operating"]["checkpoint_evaluation"] = {"enabled": False}
    campaign = campaign_config(raw, origin=ROOT, _pinned_base=base)
    settings = effective_settings(
        campaign.config.model, campaign.config.training, {}, layout=CORRECTED_CARD_INSTANCE_LAYOUT
    )
    loaded = materialize_hpo_run(
        campaign, settings, learning_seed=17, run_id="00000000-0000-0000-0000-000000000017"
    )
    config = loaded.config
    spec = json.loads(json.dumps(config.hpo_spec))
    candidate = replace(config, hpo_spec=spec)
    if unsupported == "checkpoint":
        spec["operating"]["checkpoint_evaluation"] = {"enabled": True}
    elif unsupported == "window":
        candidate = replace(candidate, model=replace(config.model, temporal=replace(
            config.model.temporal, window_size=4
        )))
    elif unsupported == "multiple-waves":
        spec["training_recipe"]["collection_games"] = spec["runtime"]["game_concurrency"] + 2
    elif unsupported == "unstaged":
        from gf_cli.config import GroupPackStorageConfig

        candidate = replace(candidate, storage=GroupPackStorageConfig())
    else:
        spec["runtime"]["scheduler"] = "fixed"
    changed = replace(loaded, config=candidate, effective=asdict(candidate), sha256=digest(asdict(candidate)))
    message = "hpo run" if generator == GROUPED_V7 and unsupported == "checkpoint" else "one staged actor-owned Journal wave"
    with (
        pytest.raises(ContractError, match=message),
        rust_player_entry.prepare_hpo_operation(changed, None, tmp_path, mode="fresh"),
    ):
        pytest.fail("invalid grouped operation reached launch")


def test_grouped_admission_requires_the_additive_native_capability():
    import gf_native

    build = dict(gf_native.build_info())
    actions = load_config(BASE).config.actions
    without_grouped = {key: value for key, value in build.items() if key != "card_instance_grouped_search"}
    rust_player_entry.require_native_hpo_action_profile(actions, without_grouped)

    grouped = replace(actions, generator=GROUPED)
    with pytest.raises(ContractError, match="grouped search requires a matching native runtime wheel"):
        rust_player_entry.require_native_hpo_action_profile(grouped, without_grouped)
    rust_player_entry.require_native_hpo_action_profile(grouped, build)


def test_v7_native_admission_refuses_a_v6_only_runtime():
    import gf_native

    build = dict(gf_native.build_info())
    without_v7 = {key: value for key, value in build.items() if key != "card_instance_grouped_search_v7"}
    actions = load_config(BASE).config.actions
    rust_player_entry.require_native_hpo_action_profile(replace(actions, generator=GROUPED), without_v7)

    v7 = replace(actions, generator=GROUPED_V7)
    with pytest.raises(ContractError, match="grouped search requires a matching native runtime wheel"):
        rust_player_entry.require_native_hpo_action_profile(v7, without_v7)
    rust_player_entry.require_native_hpo_action_profile(v7, build)


def test_v7_native_admission_requires_actor_journal_cohort():
    import gf_native

    build = dict(gf_native.build_info())
    previous_v7 = {key: value for key, value in build.items() if key != "card_instance_actor_journal_cohort"}
    actions = load_config(BASE).config.actions
    rust_player_entry.require_native_hpo_action_profile(replace(actions, generator=GROUPED), previous_v7)

    v7 = replace(actions, generator=GROUPED_V7)
    with pytest.raises(ContractError, match="actor Journal cohort requires a matching native runtime wheel"):
        rust_player_entry.require_native_hpo_action_profile(v7, previous_v7)
    rust_player_entry.require_native_hpo_action_profile(v7, build)


def test_v7_native_admission_requires_prejoin_activation():
    import gf_native

    build = dict(gf_native.build_info())
    previous_v7 = {key: value for key, value in build.items() if key != "card_instance_actor_journal_prejoin"}
    actions = load_config(BASE).config.actions
    rust_player_entry.require_native_hpo_action_profile(replace(actions, generator=GROUPED), previous_v7)

    v7 = replace(actions, generator=GROUPED_V7)
    with pytest.raises(ContractError, match="actor Journal prejoin requires a matching native runtime wheel"):
        rust_player_entry.require_native_hpo_action_profile(v7, previous_v7)
    rust_player_entry.require_native_hpo_action_profile(v7, build)
