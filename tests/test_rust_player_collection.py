"""Collection startup reuses validated settings for each used policy label."""

import json
import time
from dataclasses import FrozenInstanceError, asdict, replace
from types import SimpleNamespace

import pytest

from gf_common.card_instance import ActionConfigV3, sacrifice_card_instance_contract
from gf_common.card_instance_rules import card_instance_rules
from gf_common.domain import ContractError, EpisodeGroup, EpisodeSpec, RuntimePolicyBinding
from gf_training import rust_player_collection as collection
from gf_training.collection import CollectionPlan


def test_collected_controls_return_independent_values_and_read_only_binding(tmp_path):
    manifest = {'schedule': [{'seed': 17}], 'policy_bindings': {'learner': {'model_id': 'mlp'}}}
    report = {'comparison_valid': True, 'episodes': [{'game_id': 'game'}]}
    registry = SimpleNamespace(require=lambda: None)
    parent = SimpleNamespace(registry=registry, runtime=object())
    writer = SimpleNamespace(runtime=parent.runtime, _sealed=True, cleanup_errors=(),
        _thread=SimpleNamespace(is_alive=lambda: False))
    pending = SimpleNamespace(recheck=lambda: None)
    pack = {'database_sha256': 'd' * 64}
    plan = CollectionPlan((), {}, tmp_path, {}, 10., 20.)
    batch = parent.current = collection.RustCollectedBatch(collection._ISSUER, parent,
        plan, writer, pending, 'a' * 64, 'b' * 64, 'c' * 64,
        pack_verification=pack, manifest=manifest, report=report)

    batch.manifest['schedule'][0]['seed'] = 23
    batch.report['episodes'][0]['game_id'] = 'different'
    batch.pack_verification['database_sha256'] = 'e' * 64
    with pytest.raises(AttributeError):
        batch.manifest_sha256 = 'e' * 64
    foreign = replace(plan, execution_deadline=float('inf'))
    with pytest.raises(AttributeError):
        batch.plan = foreign
    with pytest.raises(FrozenInstanceError):
        batch.plan.execution_deadline = float('inf')
    with pytest.raises(ContractError, match='SAME actual registry/runtime/writer/plan'):
        batch.require(registry, foreign)
    batch.require(registry, plan)
    assert batch.manifest['schedule'][0]['seed'] == 17
    assert batch.report['episodes'][0]['game_id'] == 'game'
    assert batch.pack_verification['database_sha256'] == 'd' * 64


def test_native_inspection_uses_issued_metadata_without_rehashing_and_detaches_marker(tmp_path, monkeypatch):
    from gf_common.group_pack import StorageSettings
    from gf_common.rust_ppo_source import PACK_AUDIT, TRAINING_DATA
    from gf_training import rust_player_source as source
    from gf_training.group_pack_resources import StorageBudget

    deadline = time.monotonic() + 10
    plan = CollectionPlan((), {}, tmp_path, {'batch_id': 'batch'}, deadline, deadline)
    effective = {'run': {'ppo_source': {'training_data': TRAINING_DATA, 'audit': PACK_AUDIT}}}
    producer = {'revision': 'a' * 40}
    state = {'effective_config': effective, 'config_sha256': 'c' * 64, 'config_inputs': [],
        'identity': {'code': {}, 'integration': {'binary_sha256': 'b' * 64}}, 'runtime_binding_sha256': 'd' * 64,
        'seed': 13, 'updates': 4, 'used_decisions': 0}
    controls = [{'name': 'manifest.json', 'bytes': 1, 'sha256': 'e' * 64},
        {'name': 'report.json', 'bytes': 2, 'sha256': 'f' * 64}]
    manifest = {'config': effective, 'config_hash': state['config_sha256'], 'inputs': [], 'code': {},
        'linkage': {'batch_id': 'batch'}, 'schedule': [], 'policy_bindings': {}, 'runtime_evidence': [],
        'player_producer': producer, 'runtime_binding_sha256': state['runtime_binding_sha256'],
        'status': 'complete', 'capture_authority': {}, 'logical_retirement': {}, 'episodes': [{'decisions': 0}],
        'files': [], 'report_sha256': controls[1]['sha256'],
        'training_episodes': [{'episode_digest': '1' * 64}], 'service_usage': {'end': {'requests': 0}}}
    budget = StorageBudget(StorageSettings(), deadline)
    snapshot = SimpleNamespace(generation=4, identity='snapshot', require=lambda: None)
    registry = SimpleNamespace(require=lambda: None, state=state, admission=SimpleNamespace(observation={'producer': producer}),
        config=SimpleNamespace(hpo_spec={'decision_budget': 10}), budget=budget, hpo=True, current=snapshot)
    parent = SimpleNamespace(registry=registry, runtime=object())
    writer = SimpleNamespace(runtime=parent.runtime, _sealed=True, cleanup_errors=(),
        _thread=SimpleNamespace(is_alive=lambda: False))
    pending = SimpleNamespace(recheck=lambda: None, view=lambda: memoryview(json.dumps({'controls': controls}).encode()),
        directory=tmp_path, path=tmp_path / 'collection.pending.json', descriptor_sha256='2' * 64)
    pack = {'database_sha256': '3' * 64, 'descriptor_sha256': pending.descriptor_sha256}
    batch = parent.current = collection.RustCollectedBatch(collection._ISSUER, parent, plan, writer, pending,
        controls[0]['sha256'], '4' * 64, '5' * 64, pack_verification=pack, manifest=manifest,
        training=(SimpleNamespace(rows=()),))
    inspection = source.RustEmptyCollection(source._SOURCE_ISSUER)
    inspection.collection, inspection.registry, inspection._plan, inspection.parent = batch, registry, plan, snapshot
    inspection.state, registry.pending = 'INSPECTING', inspection

    def unexpected_digest(_):
        pytest.fail('same-owner inspection rehashed its producer-owned controls')

    monkeypatch.setattr(source, 'digest', unexpected_digest)
    with pytest.raises(AttributeError):
        inspection.plan = replace(plan, execution_deadline=float('inf'))
    plan.linkage['batch_id'] = 'different'
    with pytest.raises(ContractError, match='differs from frozen parent/plan'):
        inspection._inspect_native()
    plan.linkage['batch_id'] = 'batch'
    inspection._inspect_native()
    try:
        inspection.manifest['training_episodes'][0]['episode_digest'] = 'forged'
        inspection.selection['used_decisions'] = 7
        marker = inspection.empty_marker()
        marker['training_episodes'][0]['episode_digest'] = 'another'
        marker['service_usage']['end']['requests'] = 99
        marker['ppo_source']['audit'] = 'custom'
        assert inspection.empty_marker()['training_episodes'] == [{'episode_digest': '1' * 64}]
        assert inspection.empty_marker()['service_usage']['end']['requests'] == 0
        assert inspection.empty_marker()['ppo_source']['audit'] == PACK_AUDIT
    finally:
        inspection._files_charge.close()
    assert budget.used == 0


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


def test_resident_waves_preserve_full_fit_order_and_group_one_historical_version():
    original = ((None, 2), ("old-b", 4), ("old-a", 4), ("old-b", 4), ("latest", 4))
    assert collection.resident_waves(original, current="latest", fits=lambda versions, seats: versions <= 3) == (
        (0, 1, 2, 3, 4),)
    assert collection.resident_waves(original, current="latest", fits=lambda versions, seats: versions <= 2) == (
        (0, 1, 3, 4), (2,))
    with pytest.raises(ContractError, match="one historical opponent"):
        collection.resident_waves(original, current="latest", fits=lambda versions, seats: versions == 1)


def test_resident_waves_budget_current_and_historical_seat_history_separately():
    original = ((None, 10), ("first", 5), ("second", 5))
    assert collection.resident_waves(original, current="current", fits=lambda versions, seats: seats <= 10) == (
        (0,), (1, 2))


def test_writer_overlap_only_charges_missing_banks_once_per_wave():
    groups = tuple(EpisodeGroup(seed, (EpisodeSpec(seed, ("current", opponent), (1, 2), seed),))
                   for seed, opponent in (("first", "ram-a"), ("second", "ram-b"),
                                          ("third", "pt-c"), ("fourth", "pt-c")))
    assert collection.additional_wave_bank_bytes(groups, ((0, 1), (2, 3)), {"pt-c": 4096}) == 4096


def test_wave_inference_retirement_timeout_preserves_pending_checkpoint():
    import threading

    from gf_simulator_client.rust_player import RustPlayerRuntime

    runtime = RustPlayerRuntime.__new__(RustPlayerRuntime)
    runtime._lock = threading.RLock()
    runtime._settled = threading.Condition()
    key = ("run", "trial", "episode")
    route = ("run", "trial", "game")
    runtime._active_routes = {route: 1}
    runtime._holds = {key: ["checkpoint"]}
    runtime._service_error = None
    released = []
    runtime.service = SimpleNamespace(release=released.append)
    owners = [(key, "game")]

    with pytest.raises(ContractError, match="checkpoint release deadline"):
        runtime._settle_deferred_storage_releases(owners, time.monotonic() - 1)
    assert runtime._holds == {key: ["checkpoint"]}
    assert released == []

    runtime._active_routes.clear()
    runtime._settle_deferred_storage_releases(owners, time.monotonic() + 1)
    assert runtime._holds == {}
    assert released == ["checkpoint"]
