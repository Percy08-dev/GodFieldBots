import numpy as np
import pytest

from gf_common.card_instance_collection import training_policy_label
from gf_common.domain import ContractError
from gf_common.schedule import serialize_schedule
from gf_training.hpo_collection import (
    generation_pool,
    selection_for_counts,
    training_groups_hpo_generations,
)
from gf_training.rust_player_source import learner_records


def test_explicit_selfplay_schedule_and_frozen_generations():
    options = {"version": "2", "generation_interval_updates": 2,
        "weights": {"heuristic": "0.2", "heuristic_refresh": "0.2", "self": "0.4",
                    "gen-1": "0.1", "gen-3": "0.1"}}
    labels = {"heuristic": "h", "heuristic_refresh": "r"}
    groups = training_groups_hpo_generations(17, 7, "theta7", {2: "theta2", 6: "theta6"},
        collection_games=10, training_opponents=options, baselines=labels)
    rows = [spec for group in serialize_schedule(groups, 5) for spec in group["episodes"]]
    assert [row["opponent_role"] for row in rows] == (
        ["heuristic"] * 2 + ["heuristic_refresh"] * 2 + ["self"] * 2 + ["gen-1", "gen-3"] + ["self"] * 2)
    assert all(row["learner_viewers"] == [1, 2] for row in rows if row["opponent_role"] == "self")
    assert set(rows[6]["policies"]) == {"theta7", "theta6"}
    assert set(rows[7]["policies"]) == {"theta7", "theta2"}
    with pytest.raises(ContractError):
        training_groups_hpo_generations(17, 7, "theta7", {6: "theta6"},
            collection_games=10, training_opponents=options, baselines=labels)
    with pytest.raises(ContractError):
        serialize_schedule(groups, 4)
    with pytest.raises(ContractError):
        serialize_schedule(groups, 3)
    assert generation_pool(options, 12) == [8, 10, 12]
    current, frozen = [training_policy_label('identical-weights', run_id='run', checkpoint=f'/artifacts/{update:06}')
        for update in (3, 2)]
    assert current != frozen


@pytest.mark.parametrize(('games', 'weights', 'planned_learners'), [
    (1, {'self': '1'}, [2, 2, 2, 2]),
    (4, {'self': '0.5', 'gen-1': '0.5'}, [8, 8, 6, 6]),
    (8, {'heuristic': '0.25', 'heuristic_refresh': '0.25', 'self': '0.25', 'gen-1': '0.25'}, [10, 10, 10, 10]),
    (10, {'heuristic': '0.2', 'heuristic_refresh': '0.2', 'self': '0.4', 'gen-1': '0.1', 'gen-3': '0.1'},
        [16, 16, 15, 15, 15, 15, 14, 14]),
])
def test_formal_game_and_learner_counts(games, weights, planned_learners):
    descriptor = {'version': '2', 'generation_interval_updates': 2, 'weights': weights}
    for update, expected_seats in enumerate(planned_learners):
        history = {generation: f'theta{generation}' for generation in generation_pool(descriptor, update)}
        groups = training_groups_hpo_generations(17, update, f'theta{update}', history,
            collection_games=games, training_opponents=descriptor,
            baselines={'heuristic': 'h', 'heuristic_refresh': 'r'})
        rows = [row for group in serialize_schedule(groups, 5) for row in group['episodes']]
        assert len(rows) == games
        assert sum(len(row['learner_viewers']) for row in rows) == expected_seats
        for row in rows:
            for viewer in row['learner_viewers']:
                assert row['policies'][viewer - 1] == f'theta{update}'
        if update == 3 and 'gen-1' in weights:
            frozen = next(row for row in rows if row['opponent_role'] == 'gen-1')
            assert set(frozen['policies']) == {'theta3', 'theta2'}


def test_original_seat_order_and_budget():
    from types import SimpleNamespace

    records = {("a", 1): ("a1",), ("a", 2): ("a2", "a2"), ("b", 2): (), ("b", 1): ("history",)}
    outputs = [SimpleNamespace(episode_id=game, viewer=viewer, records=record)
               for (game, viewer), record in records.items()]
    selected = learner_records(outputs, {"a": [1, 2], "b": [2]}, {"natural": 2}, (), games=2)
    assert selected == (("a1",), ("a2", "a2"), ())
    result = selection_for_counts(tuple(map(len, selected)), learning_seed=17, batch=7,
        decision_budget=9, used_before=8)
    assert result['derived_seed'] == 62924648044066731585750345665851977465
    assert result["episode_counts"] == [1, 2, 0]
    assert result["indices"] == [1]
    empty = selection_for_counts((0, 0), learning_seed=17, batch=7, decision_budget=9, used_before=8)
    assert (empty['collected_decisions'], empty['used_decisions'], empty['indices']) == (0, 0, [])


def test_same_natural_game_has_independent_hand_computed_gae_for_two_seats():
    from gf_training.journal import _reward
    from gf_training.ppo import gae

    outcome = {'win': {'winner': 1}}
    # Rewards are [0, +1] for viewer 1 and [-1] for viewer 2.
    # Gamma is fixed at one and neither seat bootstraps after terminal.
    winner_advantage, winner_return = gae([.2, .4], _reward(outcome, 1), lam=.95)
    loser_advantage, loser_return = gae([.2], _reward(outcome, 2), lam=.95)
    np.testing.assert_allclose(winner_advantage, [.77, .6], rtol=0, atol=1e-12)
    np.testing.assert_allclose(winner_return, [.97, 1.], rtol=0, atol=1e-12)
    np.testing.assert_allclose(loser_advantage, [-1.2], rtol=0, atol=1e-12)
    np.testing.assert_allclose(loser_return, [-1.], rtol=0, atol=1e-12)


@pytest.mark.parametrize('viewers', [(1, 2), (1,), (2,)])
def test_live_original_both_learner_trajectories_feed_native_ppo(tmp_path, viewers):
    import socket
    import time
    from dataclasses import asdict
    from pathlib import Path

    import gf_native

    from gf_common.card_instance import action_config_v3, sacrifice_card_instance_contract
    from gf_common.card_instance_rules import parse_card_instance_rules
    from gf_common.hpo import selected_locations
    from gf_common.structured import EventBank
    from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
    from gf_common.structured_tokens import tokenize_frame, tokenize_table
    from gf_common.structured_wire import parse_delta, parse_frame, parse_game_generated_v3
    from gf_models.rust_player import RustPlayerInference, serialized_torch
    from gf_models.structured_config import InferenceBindingV2, model_config_v3
    from gf_models.structured_learning import pack_window
    from gf_models.structured_network import make_network
    from gf_simulator_client.rust_player import RustPlayerRuntime
    from gf_training.ppo_math import losses
    from tests.model3_support import model3
    from tests.test_rust_player_runtime import drain, game_spec, managed, runtime_config

    torch = pytest.importorskip('torch')
    if 'card_instance_hpo_training_opponents_v2' not in dict(gf_native.build_info()):
        pytest.skip('source-matched native extension with the v2 learning-seat contract required')
    with socket.socket() as listener:
        try:
            listener.bind(('127.0.0.1', 0))
        except PermissionError:
            pytest.skip('local Simulator loopback binding unavailable')
    root = Path(__file__).resolve().parents[1]
    simulator = root / 'runs/pestle-mirage-compat/simulator'
    binary = simulator / 'target/release/gf-test-server'
    service = RustPlayerInference(device='cpu', cache_entries=1, cache_weight_bytes=64 * 1024**2)
    declaration = asdict(model3())
    declaration['event'].update(max_interval=4096, max_episode=262144)
    declaration['temporal'].update(max_decisions=512)
    with serialized_torch():
        network = make_network(model_config_v3(declaration, layout=layout), 17,
            InferenceBindingV2(max_candidates=64), layout=layout)
    frozen = 'a' * 64
    service.publish(network, frozen)
    terminal = rows = batch = None
    with managed(tmp_path, source=simulator, binary=binary,
                 contract=sacrifice_card_instance_contract()) as (startup, receipt):
        runtime = RustPlayerRuntime(runtime_config() | {'runtime_identity': service.runtime}, service=service)
        try:
            deadline = time.monotonic() + 60
            plan = game_spec(startup, receipt, deadline=deadline, kind='mlp')
            plan['actions']['action_contract'] = receipt['action_contract']
            plan['policies'] = [{'kind': 'mlp', 'seed': 16 + viewer, 'checkpoint': frozen,
                'epoch': 7 if viewer in viewers else 6} for viewer in (1, 2)]
            plan.update(learner_viewers=viewers, native_training=True, max_decisions=512)
            runtime.start([plan])
            rows = drain(runtime, 1, retain=True)
            terminal = rows[-1]['bundle']
            report = rows[-1]['data']['report']
            assert report['end_kind'] == 'natural' and report['error'] is None, report
            outcome = report['outcome']
            winner = None if outcome == 'draw' else outcome['win']['winner']
            journal = tuple([row['data'] for row in rows if row['kind'] == 'pending'
                and row['data']['actor'] == viewer] for viewer in (1, 2))
            assert all(journal)
            learners = [terminal._training_episode(index) for index in range(len(viewers))]
            assert terminal._training_episode(len(viewers)) is None
            for viewer, learner in zip(viewers, learners, strict=True):
                learner.require_identity(plan['run'], plan['trial'], plan['episode'], terminal.game, viewer,
                    frozen, 7, len(journal[viewer - 1]), winner)
            counts = tuple(len(journal[viewer - 1]) for viewer in viewers)
            selection = selection_for_counts(counts, learning_seed=17, batch=7, decision_budget=1, used_before=0)
            endpoints = selected_locations(selection)
            batch = gf_native._build_player_ppo_batch(learners, 0.5, list(endpoints), deadline)
            actions, rules = action_config_v3(plan['actions']), parse_card_instance_rules(plan['rules'])
            for index, viewer in enumerate(viewers):
                decisions = journal[viewer - 1]
                arrays = batch.episode_arrays(index)
                old_value = np.array([row['scores']['value'] for row in decisions], dtype=np.float32)
                old_logprob = np.array([row['scores']['logprob'] for row in decisions], dtype=np.float32)
                np.testing.assert_array_equal(arrays['old_value'], old_value)
                np.testing.assert_array_equal(arrays['old_logprob'], old_logprob)
                reward = 0. if winner is None else 1. if winner == viewer else -1.
                expected = old_value.astype(np.float64)
                next_target = reward
                for position in range(len(decisions) - 1, -1, -1):
                    expected[position] = next_target
                    next_target = 0.5 * next_target + 0.5 * old_value[position]
                np.testing.assert_allclose(arrays['target'], expected, rtol=0, atol=1e-7)
                np.testing.assert_array_equal(arrays['advantage'], np.zeros(len(decisions), dtype=np.float32))
                bank = EventBank(viewer, plan['episode'], layout=layout, action_contract=actions.action_contract)
                recomputed_logs, recomputed_values = [], []
                with torch.no_grad():
                    for position, row in enumerate(decisions):
                        bank.append(parse_delta(row['delta'], layout=layout, action_contract=actions.action_contract))
                        frame = parse_frame(row['frame'], layout=layout, action_contract=actions.action_contract)
                        table = parse_game_generated_v3(row['generated'], action_contract=actions.action_contract,
                            rules=rules).table
                        frame_tokens = tokenize_frame(frame, bank.view(), layout=layout)
                        candidates = tokenize_table(table, frame, network.config.max_positions, layout=layout)
                        selected = int(arrays['selected'][position])
                        window = pack_window(network, [frame_tokens], [candidates],
                            [(selected, float(old_logprob[position]), float(old_value[position]), 0., expected[position])])
                        logs, value = network._learning_serial(window, (frame_tokens,), candidates, 1)
                        recomputed_logs.append(logs[0, selected].item())
                        recomputed_values.append(value[0].item())
                        if (index, position) in endpoints:
                            raw = window.operands
                            loss, _ = losses(logs, value, raw['mask'], raw['selected'], *raw['vectors'])
                            assert torch.isfinite(loss)
                    np.testing.assert_allclose(recomputed_logs, old_logprob, rtol=0, atol=1e-5)
                    np.testing.assert_allclose(recomputed_values, old_value, rtol=0, atol=1e-5)
                    np.testing.assert_allclose(np.exp(np.asarray(recomputed_logs) - old_logprob), 1., rtol=0, atol=1e-5)
                unselected = next((pos for pos in range(len(decisions)) if (index, pos) not in endpoints), None)
                if unselected is not None:
                    with pytest.raises(ValueError, match='unused decision'):
                        batch.pack([(index, unselected)], deadline, 'candidates')
            assert len(endpoints) == 1
            assert batch.pack(list(endpoints), deadline, 'candidates')
            assert sum(len(decisions) for decisions in journal) == report['decisions']
            del arrays, learners
        finally:
            del terminal, rows, batch
            runtime.cancel('v2 formal journal test complete')
            runtime.join()


def test_retained_generation_reopens_actual_frozen_bank(tmp_path):
    import hashlib
    import time
    from types import SimpleNamespace

    from gf_common.domain import canonical
    from gf_common.group_pack import StorageSettings
    from gf_training.group_pack_resources import StorageBudget
    from gf_training.lineage import run_lock
    from gf_training.rust_player_registry import RustRunRegistry, RustSavedPolicy

    pytest.importorskip('torch')
    from tests.test_hpo_numeric import ACTIONS, RULES, learner_for

    learner = learner_for()
    deadline = time.monotonic() + 30
    budget = StorageBudget(StorageSettings(), deadline)
    with run_lock(tmp_path) as ownership:
        parent = tmp_path / 'artifacts/000002'
        parent.parent.mkdir()
        snapshot = learner.snapshot_owned(budget=budget)
        try:
            saved = snapshot.save(parent)
            record = {'generation': 2, 'snapshot_identity': snapshot.identity,
                'optimizer_steps': snapshot.optimizer_steps, 'artifact_files': saved.files,
                'inference_sha256': saved.files['inference.json']}
            checkpoint = tmp_path / 'generations/000002.json'
            checkpoint.parent.mkdir()
            raw = (canonical(record) + '\n').encode()
            checkpoint.write_bytes(raw)
            registry = RustRunRegistry.__new__(RustRunRegistry)
            registry.ownership, registry.directory, registry.budget = ownership, tmp_path, budget
            registry.state = {'run_id': 'history-owner', 'runtime_binding_sha256': 'a' * 64, 'updates': 3}
            registry.records = {2: record, 3: {'parent_controls': {'snapshot_pool': [2]}}}
            registry.record_hashes = {2: hashlib.sha256(raw).hexdigest()}
            registry.current = SimpleNamespace(inference=snapshot.inference)
            registry.local = SimpleNamespace(learner=learner)
            registry.config = SimpleNamespace(actions=ACTIONS, model=SimpleNamespace(inference=learner.binding),
                hpo_spec={'operating': {'save_budget_bytes': 64 * 1024**2}})
            registry.admission = SimpleNamespace(observation={'budget': {'managed_ram_bytes': budget.limit}})
            registry.policies = {}
            before = budget.used
            restored = RustSavedPolicy.reopen_history(registry, 2, deadline=deadline)
            try:
                restored.require()
                assert restored.generation == 2 and restored.identity == snapshot.identity
                assert restored.files == saved.files
                assert restored.inference is not snapshot.inference
                for name in snapshot.inference.names:
                    np.testing.assert_array_equal(restored.inference.array(name), snapshot.inference.array(name))
                registry.policies[2] = restored
                registry.admission.observation['budget']['managed_ram_bytes'] = before
                owner = object()
                lease = restored.retain(owner)
                try:
                    with pytest.raises(ContractError, match='managed RAM'):
                        registry._make_history_room(0)
                finally:
                    lease.close(owner)
                registry._make_history_room(0)
                assert 2 not in registry.policies
                registry.admission.observation['budget']['managed_ram_bytes'] = budget.limit
            finally:
                restored.close()
            assert budget.used == before
            payload = parent / 'weights.pt'
            original = payload.read_bytes()
            payload.write_bytes(bytes([original[0] ^ 1]) + original[1:])
            with pytest.raises(ContractError, match='sealed neural PT hash mismatch'):
                RustSavedPolicy.reopen_history(registry, 2, deadline=deadline)
            assert budget.used == before
            payload.unlink()
            with pytest.raises(FileNotFoundError):
                RustSavedPolicy.reopen_history(registry, 2, deadline=deadline)
        finally:
            snapshot.close()
        assert budget.used == 0 and learner._context.rules == RULES


def test_learning_evidence_needs_v2_for_same_game_twice():
    from gf_training.rust_player_lineage import validate_training_episodes

    one = {'episode_id': 'trial-game', 'game_id': 'simulator-game', 'viewer': 1,
        'checkpoint': 'a' * 64, 'epoch': 2, 'decisions': 3, 'episode_digest': 'b' * 64}
    two = one | {'viewer': 2, 'decisions': 2, 'episode_digest': 'c' * 64}
    assert validate_training_episodes([one, two], explicit=True) == [one, two]
    with pytest.raises(ContractError):
        validate_training_episodes([one, two])
    with pytest.raises(ContractError):
        validate_training_episodes([one, one], explicit=True)
