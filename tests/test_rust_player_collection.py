"""Collection startup reuses validated settings for each used policy label."""

from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from gf_common.card_instance import ActionConfigV3, sacrifice_card_instance_contract
from gf_common.card_instance_rules import card_instance_rules
from gf_common.domain import EpisodeGroup, EpisodeSpec, RuntimePolicyBinding
from gf_training import rust_player_collection as collection


def test_contexts_validate_each_used_policy_once_with_distinct_seat_data(monkeypatch):
    actions = ActionConfigV3(action_contract=sacrifice_card_instance_contract())
    rules = card_instance_rules()
    bindings = {
        "random": RuntimePolicyBinding("random"),
        "refresh": RuntimePolicyBinding("heuristic_refresh", {"version": "1", "attack_threshold": 7}),
        "unused": RuntimePolicyBinding("random", {}),
    }
    groups = (EpisodeGroup("seed", (
        EpisodeSpec("first", ("random", "refresh"), (17, 19), "pair"),
        EpisodeSpec("second", ("refresh", "random"), (23, 29), "pair"),
    )),)
    registry = SimpleNamespace(journal_inputs=lambda bindings: {}, state={"run_id": "run"},
        local=SimpleNamespace(learner=SimpleNamespace(_context=SimpleNamespace(rules=rules))))
    collector = object.__new__(collection.RustPlayerCollector)
    collector.registry, collector.config, collector.mode = registry, SimpleNamespace(actions=actions), None
    plan = SimpleNamespace(bindings=bindings, groups=groups, linkage={"batch_id": "batch"},
        execution_deadline=60.0)
    original = collection.own_game_worker_settings_v3
    calls = []

    def measured(model_id, actions, options, *, rules):
        calls.append(model_id)
        return original(model_id, actions, options, rules=rules)

    monkeypatch.setattr(collection, "own_game_worker_settings_v3", measured)
    contexts = collector._contexts(plan)

    assert calls == ["random", "heuristic_refresh"]
    first_random, first_refresh = contexts["first"]["policies"]
    second_refresh, second_random = contexts["second"]["policies"]
    for policy, seed in zip((first_random, first_refresh, second_refresh, second_random),
                            (17, 19, 23, 29), strict=True):
        assert policy.native["seed"] == policy.journal["sampling_seed"] == seed
    assert first_refresh.native["attack_threshold"] == second_refresh.native["attack_threshold"] == 7
    caps, costs, _, _ = original("random", actions, None, rules=rules)
    first_random.journal["caps"]["max_positions"] = 1
    first_random.native["numeric_costs"]["position_capacity"] = 1
    assert second_random.journal["caps"] == asdict(caps)
    assert first_random.journal["numeric_costs"] == second_random.native["numeric_costs"] == asdict(costs)

    collector._contexts(plan)
    assert calls == ["random", "heuristic_refresh", "random", "heuristic_refresh"]


@pytest.mark.parametrize("condition", [
    "eligible", "unstaged", "ordinary", "no-native-source", "model4",
    "window4", "fixed-scheduler", "individual-server", "other-release", "over-width",
])
def test_actor_journal_selection_uses_saved_collector_scope(condition):
    from gf_cli.config import CorrectedServerConfigV2, SharedTestServerConfig
    from gf_common.card_instance import SHARED_TESTSERVER_REVISION
    from gf_models.hpo_config import model_defaults_v5
    from tests.test_hpo_network import small_model4

    actions = ActionConfigV3(action_contract=sacrifice_card_instance_contract())
    server = SharedTestServerConfig()
    if condition == "individual-server":
        server = CorrectedServerConfigV2(simulator_revision=SHARED_TESTSERVER_REVISION)
    if condition == "other-release":
        server = replace(server, simulator_revision=actions.action_contract.simulator_revision)
    model = model_defaults_v5()
    model = replace(model, temporal=replace(model.temporal, window_size=4 if condition == "window4" else 8))
    if condition == "model4":
        model = small_model4()
    plan = SimpleNamespace(
        groups=(EpisodeGroup("seed", (
            EpisodeSpec("first", ("parent", "random"), (17, 19), "pair"),
            EpisodeSpec("second", ("random", "parent"), (23, 29), "pair"),
        )),),
        bindings={"parent": RuntimePolicyBinding("mlp"), "random": RuntimePolicyBinding("random")},
    )
    collector = object.__new__(collection.RustPlayerCollector)
    collector.registry = SimpleNamespace(hpo=condition != "ordinary", state={"model_id": "mlp"})
    collector.config = SimpleNamespace(actions=actions, server=server, model=model)
    collector.declaration = {
        "scheduler": "fixed" if condition == "fixed-scheduler" else "tokio",
        "game_concurrency": 1 if condition == "over-width" else 2,
    }
    collector.mode = None if condition == "no-native-source" else "rust-native"
    native_rollout = condition != "unstaged" and collector._uses_native_journal(plan)
    assert collector._uses_actor_owned_journal(native_rollout=native_rollout) == (condition == "eligible")


@pytest.mark.parametrize("resume", [False, True], ids=["fresh", "restored"])
def test_actor_journal_selects_materialized_shared_model5_w8(tmp_path, resume):
    from pathlib import Path

    from gf_cli.hpo_config import campaign_config, materialize_hpo_run, normalized_rust_player_hpo
    from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT
    from gf_training.hpo_config import effective_settings
    from tools.model5_comparison_config import comparison_config

    root = Path(__file__).resolve().parents[1]
    raw = comparison_config("U", tmp_path, updates=2, window=8, destination_gib=8)
    raw["base_experiment"] = str(root / "configs/experiments/hpo-rust-mlp-shared-testserver-base.toml")
    campaign = campaign_config(raw, origin=root)
    settings = effective_settings(
        campaign.config.model, campaign.config.training, {}, layout=CORRECTED_CARD_INSTANCE_LAYOUT,
    )
    loaded = materialize_hpo_run(
        campaign, settings, learning_seed=17, run_id="00000000-0000-0000-0000-000000000017",
    )
    if resume:
        loaded = normalized_rust_player_hpo(loaded.effective, inputs=loaded.inputs)
    collector = object.__new__(collection.RustPlayerCollector)
    collector.config = loaded.config
    collector.declaration = loaded.config.hpo_spec["runtime"]
    assert collector._uses_actor_owned_journal(native_rollout=True)
