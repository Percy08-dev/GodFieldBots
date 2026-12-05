"""Controlled HPO numeric fixtures; no qualified original Source."""
import copy
from dataclasses import asdict, replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gf_common.domain import ContractError, canonical
from gf_models.structured_config import InferenceBindingV2, model_config_v3
from gf_training.card_instance_formal import load_recipe, verify_kernel_ast
from gf_training.hpo_config import HPOTrainingConfig
from gf_training.hpo_numeric import HpoLearner, hpo_losses
from gf_training.hpo_rollout import HpoRollout
from gf_training.hpo_training_execution import TrainingExecutionSpec
from gf_training.hpo_update_execution import endpoint_terms
from gf_training.ppo import gae, normalize_advantages
from gf_training.ppo_math import losses
from gf_training.structured_numeric import GameLearner
from gf_training.structured_rollout import game_rollout
from tests.model3_support import LAYOUT
from tests.test_card_instance_learning import ACTIONS, RESUME, RULES, records_for
from tests.test_hpo_network import small_model4
from tests.test_structured_learning import assert_same_learners


def learner_for(kind="mlp", *, recipe=None, device="cpu", activation="relu"):
    recipe = HPOTrainingConfig() if recipe is None else recipe
    return HpoLearner(small_model4(kind, activation=activation), recipe, 17,
        InferenceBindingV2(device=device, max_candidates=64, candidate_chunk=2),
        RESUME, actions=ACTIONS, rules=RULES)


def rollout_for(learner, *, selected=None, count=3):
    records = (records_for(learner, count=count),)
    if selected is None:
        selected = tuple((0, index) for index in range(count))
    return HpoRollout(records, learner.model, learner.training, actions=ACTIONS,
        rules=RULES, selected_locations=selected)


def test_all_eight_frozen_kernels_remain_exact():
    verify_kernel_ast(load_recipe())


def test_configurable_loss_preserves_default_and_varies_coefficients():
    logs = torch.tensor([[-1.5, -.5]], requires_grad=True)
    values = torch.tensor([.2], requires_grad=True)
    args = (logs, values, torch.ones(1, 2, dtype=torch.bool), torch.tensor([0]),
            torch.tensor([-2.]), torch.tensor([.4]), torch.tensor([1.]))
    expected, em = losses(*args)
    actual, am = hpo_losses(*args, training=HPOTrainingConfig())
    torch.testing.assert_close(expected, actual, atol=0, rtol=0)
    assert em == am
    recipe = replace(HPOTrainingConfig(), clip_range=.1, value_coefficient=.2,
                     entropy_coefficient=.3)
    other, measured = hpo_losses(*args, training=recipe)
    ratio = (logs[0, 0] + 2).exp()
    entropy = -(logs.exp() * logs).sum()
    formula = -torch.minimum(ratio * .4, ratio.clamp(.9, 1.1) * .4) + .2 * .8**2 - .3 * entropy
    torch.testing.assert_close(other, formula)
    assert measured["total_loss"] != em["total_loss"]


def test_endpoint_clip_indicators_ignore_padded_actions_without_changing_gradient():
    logs = torch.tensor([
        [-1.5, -.5, -torch.inf],
        [-.5, -1.5, -torch.inf],
        [-1., -torch.inf, -torch.inf],
    ], requires_grad=True)
    values = torch.tensor([.2, .3, .4], requires_grad=True)
    args = (logs, values, torch.isfinite(logs), torch.tensor([0, 1, 0]),
            torch.tensor([-2., -1., -1.]), torch.tensor([.4, .3, -.2]), torch.ones(3))
    recipe = HPOTrainingConfig()
    scalar, old = hpo_losses(*args, training=recipe)
    endpoint, measured = endpoint_terms(*args, training=recipe)
    assert measured[:, -1].tolist() == [1., 1., 0.]
    torch.testing.assert_close(measured[:, :-1].mean(0), torch.tensor(list(old.values())))
    for old_grad, new_grad in zip(torch.autograd.grad(scalar, (logs, values)),
                                  torch.autograd.grad(endpoint.mean(), (logs, values)), strict=True):
        torch.testing.assert_close(old_grad, new_grad)


@pytest.mark.parametrize("kind", ["mlp", "gru", "transformer"])
def test_default_same_input_matches_old_learner_all_endpoints(kind):
    learner = learner_for(kind)
    learner._training_execution=TrainingExecutionSpec(variant='baseline')
    raw = asdict(learner.model)
    raw.update(version="3", initialization="orthogonal-structured-v1")
    raw["temporal"]["sequence_length"] = 32
    old = GameLearner(model_config_v3(raw, layout=LAYOUT), 17, learner.binding,
        RESUME, actions=ACTIONS, rules=RULES)
    records = (records_for(learner),)
    old_rollout = game_rollout(records, old.model, actions=ACTIONS, rules=RULES)
    new_rollout = HpoRollout(records, learner.model, learner.training, actions=ACTIONS,
        rules=RULES, selected_locations=((0, 0), (0, 1), (0, 2)))
    for index in range(3):
        assert old_rollout.vector(index) == new_rollout.vector(index)
    old_metrics = old.update(old_rollout)
    new_metrics = learner.update(new_rollout)
    for name in ("policy_loss", "value_mse", "entropy", "approx_kl", "total_loss", "optimizer_steps"):
        assert new_metrics[name] == old_metrics[name]
    for previous, updated in zip(old.network.parameters(), learner.network.parameters(), strict=True):
        torch.testing.assert_close(previous.grad, updated.grad, atol=0, rtol=0)
    assert_same_learners(old, learner)
    assert new_metrics["diagnostics"]["schema_version"] == 1


def test_selected_only_losses_complete_gae_normalization_and_step_counts(monkeypatch):
    recipe = replace(HPOTrainingConfig(), epochs=3, minibatch_size=2, gae_lambda=.6, tbptt_length=1)
    learner = learner_for("gru", recipe=recipe)
    rollout = rollout_for(learner, selected=((0, 0), (0, 2), (0, 4)), count=5)
    episode = rollout.episodes[0]
    raw, target = gae([selection.value for selection in episode.records.selections], 1, lam=.6)
    np.testing.assert_array_equal(episode.target, target.astype(np.float32))
    np.testing.assert_array_equal(episode.advantage[[0, 2, 4]], normalize_advantages(raw[[0, 2, 4]]))
    assert len(episode.frames) == rollout.collected_decisions == 5 and len(rollout) == 3
    seen = []
    vector = rollout.vector
    monkeypatch.setattr(rollout, "vector", lambda index: (seen.append((index, torch.is_grad_enabled())), vector(index))[1])
    rng = torch.get_rng_state().clone()
    parity = learner.parity(rollout)
    assert torch.equal(rng, torch.get_rng_state())
    assert parity["decisions"] == 5
    result = learner.update(rollout)
    assert result["collected_decisions"] == 5 and result["used_decisions"] == 3
    assert result["optimizer_step_delta"] == recipe.epochs * 2 == learner.steps
    assert result["endpoint_evaluations"] == 9
    assert seen[:3] == [(0, True), (1, True), (2, True)]
    assert sorted(index for index, has_grad in seen[3:] if has_grad) == [0] * 3 + [1] * 3 + [2] * 3
    assert sorted(index for index, has_grad in seen[3:] if not has_grad) == [0, 1, 2]


@pytest.mark.parametrize("kind", ["mlp", "gru", "transformer"])
def test_normal_update_uses_frozen_selected_returns_and_actual_optimizer_facts(kind, monkeypatch):
    recipe = replace(HPOTrainingConfig(), epochs=2, minibatch_size=2, max_grad_norm=.001)
    learner = learner_for(kind, recipe=recipe)
    rollout = rollout_for(learner, selected=((0, 0), (0, 2), (0, 4)), count=5)
    vectors = np.array([rollout.vector(index) for index in range(len(rollout))])
    prediction, target = vectors[:, 2], vectors[:, 4]
    expected = 1. - np.var(target - prediction) / np.var(target)
    assert np.var(target) > 1e-12
    clip = torch.nn.utils.clip_grad_norm_
    norms = []

    def measure_clip(parameters, max_norm, **options):
        norm = clip(parameters, max_norm, **options)
        norms.append(float(norm))
        return norm

    optimizer = learner.optimizer
    optimizer.param_groups[0]["lr"] = .002

    def change_next_rate(_optimizer, _args, _kwargs):
        optimizer.param_groups[0]["lr"] += .001

    optimizer.register_step_post_hook(change_next_rate)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", measure_clip)
    result = learner.update(rollout)
    diagnostic = result["diagnostics"]
    assert result["endpoint_evaluations"] == 6
    assert len(norms) == result["optimizer_step_delta"] == 4
    assert min(norms) > recipe.max_grad_norm
    assert diagnostic == pytest.approx({
        "schema_version": 1,
        "clip_fraction": diagnostic["clip_fraction"],
        "explained_variance": expected,
        "pre_clip_grad_norm_mean": np.mean(norms),
        "pre_clip_grad_norm_max": max(norms),
        "learning_rate": .005,
    })
    assert 0 <= diagnostic["clip_fraction"] <= 1


@pytest.mark.parametrize("spread", [0., 2e-6])
def test_explained_variance_is_null_at_the_target_population_variance_floor(spread, monkeypatch):
    learner = learner_for(recipe=replace(HPOTrainingConfig(), epochs=1))
    rollout = rollout_for(learner, count=2)
    vector = rollout.vector

    def nearly_constant_target(index):
        return (*vector(index)[:-1], (index - .5) * spread)

    monkeypatch.setattr(rollout, "vector", nearly_constant_target)
    assert learner.update(rollout)["diagnostics"]["explained_variance"] is None


def test_clip_fraction_weights_selected_endpoints_across_unequal_groups_and_epochs(monkeypatch):
    from gf_training import hpo_update_execution
    from gf_training.hpo_update_planning import UpdateGroup

    recipe = replace(HPOTrainingConfig(), epochs=2, minibatch_size=3)
    learner = learner_for(recipe=recipe)
    rollout = rollout_for(learner)
    parameter = next(learner.network.parameters()).reshape(-1)[0]

    def groups(_learner, _rollout, logical, _spec, **_options):
        return [UpdateGroup(tuple(logical[:2])), UpdateGroup(tuple(logical[2:]))]

    def controlled_forward(current, _rollout, group, _spec, _forward, **_options):
        count = len(group.indices)
        # The first epoch clips only the pair. The second clips all three.
        clip = count == 2 or current.steps == 1
        logs = torch.stack((parameter * 0 - (.4 if clip else 1.),
                            parameter * 0 - 1.)).expand(count, 2)
        logs = torch.cat((logs, torch.full((count, 1), -torch.inf)), dim=1)
        loss, terms = endpoint_terms(logs, parameter.expand(count), torch.isfinite(logs),
            torch.zeros(count, dtype=torch.int64), -torch.ones(count),
            torch.ones(count), torch.ones(count), training=recipe)
        return loss, terms, None, None, count, 0

    monkeypatch.setattr(hpo_update_execution, "execution_groups", groups)
    monkeypatch.setattr(hpo_update_execution, "group_forward", controlled_forward)
    result = learner.update(rollout)
    assert result["endpoint_evaluations"] == 6
    assert result["diagnostics"]["clip_fraction"] == pytest.approx(5 / 6)


def test_failed_unselected_frozen_parity_mutates_nothing():
    learner = learner_for()
    rollout = rollout_for(learner, selected=((0, 0),))
    episode = rollout.episodes[0]
    selection = episode.records.selections[2]
    object.__setattr__(episode.records, "selections", (*episode.records.selections[:2],
        replace(selection, value=selection.value + .5)))
    parameters = {name: value.clone() for name, value in learner.network.state_dict().items()}
    shuffle = copy.deepcopy(learner.shuffle.bit_generator.state)
    rng = torch.get_rng_state().clone()
    with pytest.raises(ContractError, match="parity"):
        learner.update(rollout)
    assert learner.steps == 0 and not learner.optimizer.state
    assert canonical(shuffle) == canonical(learner.shuffle.bit_generator.state)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(value, learner.network.state_dict()[name]) for name, value in parameters.items())


@pytest.mark.parametrize("locations", [(), ((0, 1), (0, 0)), ((0, 0), (0, 0)), ((0, True),), ((0, 3),), ((1, 0),)])
def test_selection_locations_are_closed_sorted_unique_nonempty(locations):
    learner = learner_for()
    with pytest.raises(ContractError):
        rollout_for(learner, selected=locations)


def test_wrong_recipe_rejected_before_parity_or_optimizer(monkeypatch):
    learner = learner_for()
    rollout = rollout_for(learner)
    rollout.training = replace(learner.training, epochs=1)
    monkeypatch.setattr(learner.network, "forward", lambda *a, **kw: pytest.fail("recipe reached forward"))
    with pytest.raises(ContractError):
        learner.update(rollout)


@pytest.mark.parametrize("outcome,reward", [({"win": {"winner": 1}}, 1), ({"win": {"winner": 2}}, -1), ("draw", 0)])
def test_full_episode_reward_perspective_single_selected_and_interruption(outcome, reward):
    learner = learner_for(recipe=replace(HPOTrainingConfig(), gae_lambda=0.4))
    record = records_for(learner, outcome=outcome)
    rollout = HpoRollout((record,), learner.model, learner.training, actions=ACTIONS,
        rules=RULES, selected_locations=((0, 1),))
    _, target = gae([selection.value for selection in record.selections], reward, lam=.4)
    np.testing.assert_array_equal(rollout.episodes[0].target, target.astype(np.float32))
    assert rollout.vector(0)[3] == 0 and np.isfinite(rollout.vector(0)[4])
    interrupted = records_for(learner, kind="aborted")
    with pytest.raises(ContractError, match="natural"):
        HpoRollout((interrupted,), learner.model, learner.training, actions=ACTIONS,
            rules=RULES, selected_locations=((0, 0),))


def test_explicit_gradient_clip_and_integral_numeric_recipe_normalization(monkeypatch):
    recipe = replace(HPOTrainingConfig(), epochs=1, minibatch_size=2,
        max_grad_norm=.125, adam_learning_rate=1)
    learner = learner_for(recipe=recipe)
    assert type(learner.training.adam_learning_rate) is float
    clip = torch.nn.utils.clip_grad_norm_
    calls = []
    def measured(parameters, max_norm, **options):
        calls.append(max_norm)
        return clip(parameters, max_norm, **options)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", measured)
    learner.update(rollout_for(learner))
    assert calls == [.125, .125]


def test_learning_diagnostics_use_optimizer_steps_and_real_sample_counts(monkeypatch):
    recipe = replace(HPOTrainingConfig(), epochs=2, minibatch_size=2, max_grad_norm=.25)
    learner = learner_for(recipe=recipe)
    rollout = rollout_for(learner)
    original_clip = torch.nn.utils.clip_grad_norm_
    norms = []

    def clip(parameters, limit, **options):
        norm = original_clip(parameters, limit, **options)
        norms.append(float(norm))
        return norm

    monkeypatch.setattr(torch.nn.utils, 'clip_grad_norm_', clip)
    result = learner.update(rollout)
    diagnostic = result['learning_diagnostics']
    update = diagnostic['update']
    scales = np.minimum(1, recipe.max_grad_norm / (np.array(norms) + 1e-6))
    assert update['gradient/grad_norm_std'] == pytest.approx(np.std(norms))
    assert update['gradient/grad_norm_p50'] == pytest.approx(np.median(norms))
    assert update['gradient/gradient_clipping_count'] == np.count_nonzero(scales < 1)
    assert update['gradient/gradient_clipping_scale_mean'] == pytest.approx(np.mean(scales))
    assert update['progress/minibatch_size_actual_mean'] == 1.5
    assert update['progress/minibatch_size_actual_min'] == 1
    assert update['progress/minibatch_size_actual_max'] == 2
    assert [epoch['optimizer_steps'] for epoch in diagnostic['epochs']] == [2, 2]
    assert [epoch['processed_samples'] for epoch in diagnostic['epochs']] == [3, 3]
    assert all(epoch['value_loss'] == pytest.approx(recipe.value_coefficient * epoch['value_mse'])
               for epoch in diagnostic['epochs'])
    assert sum(epoch['clip_fraction'] for epoch in diagnostic['epochs']) / 2 == pytest.approx(
        result['diagnostics']['clip_fraction'])


def test_learning_working_bank_bounds_preserve_wide_logical_minibatch_statistics(monkeypatch):
    from gf_training import hpo_learning_diagnostics, hpo_numeric

    recipe = replace(HPOTrainingConfig(), epochs=2, minibatch_size=6)
    original = learner_for(recipe=recipe)
    expected = original.update(rollout_for(original, count=8))['learning_diagnostics']['update']
    actual = learner_for(recipe=recipe)

    class BoundedDiagnostics(hpo_learning_diagnostics.LearningDiagnostics):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            assert len(self.rows) <= 3

    monkeypatch.setattr(hpo_learning_diagnostics, '_BLOCK_ROWS', 3)
    monkeypatch.setattr(hpo_numeric, 'LearningDiagnostics', BoundedDiagnostics)
    result = actual.update(rollout_for(actual, count=8))['learning_diagnostics']
    assert [row['optimizer_steps'] for row in result['epochs']] == [2, 2]
    observed = {name: value for name, value in result['update'].items() if not name.startswith('timing/')}
    assert observed == pytest.approx({name: expected[name] for name in observed}, abs=1e-8)


def test_final_policy_metrics_rescore_the_entire_selected_rollout_after_adam():
    recipe = replace(HPOTrainingConfig(), epochs=2, minibatch_size=1)
    learner = learner_for(recipe=recipe)
    rollout = rollout_for(learner, count=4, selected=((0, 0), (0, 2), (0, 3)))
    rng = torch.get_rng_state().clone()
    first = learner.update(rollout)['learning_diagnostics']['update']
    with torch.no_grad():
        differences = []
        for index in range(len(rollout)):
            frames, candidates = rollout.endpoint(index)
            logs, _, _ = learner.network(frames, candidates, suffix_length=1)
            selected, old, *_ = rollout.vector(index)
            differences.append(old - float(logs[selected]))
    assert first['policy/final_approx_kl'] == pytest.approx(np.mean(differences), abs=1e-6)
    assert first['policy/final_clip_fraction'] == pytest.approx(
        np.mean(np.abs(np.exp(-np.array(differences)) - 1) > recipe.clip_range))
    assert learner.network.training
    assert torch.equal(torch.get_rng_state(), rng)
    second = learner.update(rollout_for(learner))['learning_diagnostics']['update']
    assert 'policy/final_approx_kl' not in second
    assert 'policy/final_clip_fraction' not in second


@pytest.mark.parametrize('head', ('actor', 'critic'))
def test_nonfinite_final_probe_omits_observations_and_keeps_completed_update(monkeypatch, head):
    learner = learner_for(recipe=replace(HPOTrainingConfig(), epochs=2, minibatch_size=2))
    rollout = rollout_for(learner)
    method = '_batched_logits' if head == 'actor' else 'value'
    actual_head = getattr(learner.network, method)

    def measured_head(*args, **kwargs):
        output = actual_head(*args, **kwargs)
        if learner.steps and not torch.is_grad_enabled():
            output = output.clone()
            output.reshape(-1)[0] = -torch.inf
        return output

    monkeypatch.setattr(learner.network, method, measured_head)
    result = learner.update(rollout)
    assert result['optimizer_step_delta'] == 4 == learner.steps
    assert 'policy/final_approx_kl' not in result['learning_diagnostics']['update']
    assert 'policy/final_clip_fraction' not in result['learning_diagnostics']['update']
    assert learner.network.training


@pytest.mark.parametrize('variant', ['metrics', 'packed', 'microbatch'])
def test_final_probe_uses_device_checks_without_scalar_reads(monkeypatch, variant):
    learner = learner_for(recipe=replace(HPOTrainingConfig(), epochs=1, minibatch_size=2))
    learner._training_execution = TrainingExecutionSpec(variant=variant)
    rollout = rollout_for(learner)
    read_bool = torch.Tensor.__bool__
    read_item = torch.Tensor.item

    def check(read, tensor, *args, **kwargs):
        if learner.steps and not torch.is_grad_enabled() and not learner.network.training:
            pytest.fail('final rollout probe performed a host scalar read')
        return read(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, '__bool__', lambda tensor: check(read_bool, tensor))
    monkeypatch.setattr(torch.Tensor, 'item', lambda tensor: check(read_item, tensor))
    result = learner.update(rollout)['learning_diagnostics']['update']
    assert 'policy/final_approx_kl' in result


def test_entropy_normalization_omits_single_candidate_population():
    learner = learner_for(recipe=replace(HPOTrainingConfig(), epochs=2, minibatch_size=2))
    record = records_for(learner, empty=True)
    rollout = HpoRollout((record,), learner.model, learner.training, actions=ACTIONS,
        rules=RULES, selected_locations=((0, 0), (0, 1), (0, 2)))
    result = learner.update(rollout)['learning_diagnostics']
    assert result['update']['entropy/single_action_count'] == 3
    assert result['update']['entropy/valid_action_count_mean'] == 1
    assert result['update']['entropy/entropy_std'] == 0
    assert 'entropy/normalized_entropy_mean' not in result['update']
    assert all('normalized_entropy' not in epoch for epoch in result['epochs'])


def test_opponent_entropy_uses_real_candidates_and_endpoint_weighting():
    from gf_common.structured import CandidateTable
    from gf_training.structured_rollout import game_episode_records

    learner = learner_for(recipe=replace(HPOTrainingConfig(), epochs=2, minibatch_size=2))
    record = records_for(learner)
    frame = record.frames[0]
    table = CandidateTable.from_actions(frame, (
        {'type': 'play_sequence', 'ordered_card_refs': [frame.references[0]], 'target': 2},),
        action_contract=ACTIONS.action_contract, purpose='qualified_game', synthetic_capacity=False)
    selection = replace(record.selections[0], table_hash=table.table_hash, logprob=0.)
    mixed = game_episode_records(record.bank, record.frames, (table, *record.tables[1:]),
        (selection, *record.selections[1:]), record.end_kind, record.outcome, actions=ACTIONS, rules=RULES)
    rollout = HpoRollout((mixed,), learner.model, learner.training, actions=ACTIONS,
        rules=RULES, selected_locations=((0, 0), (0, 1), (0, 2)))
    rollout._diagnostic_opponents = ('gen-12',)
    result = learner.update(rollout)
    diagnostics = result['learning_diagnostics']
    update = diagnostics['update']
    opponent = diagnostics['opponents']['gen-12']
    expected_normalized = result['entropy'] * 3 / (2 * np.log(2))
    assert update['entropy/single_action_count'] == 1
    assert update['entropy/normalized_entropy_mean'] == pytest.approx(expected_normalized)
    assert opponent == pytest.approx({'normalized_entropy': expected_normalized,
        'valid_action_count_mean': 5 / 3, 'clip_fraction': result['diagnostics']['clip_fraction'],
        'entropy': result['entropy'], 'approx_kl': result['approx_kl'], 'value_mse': result['value_mse']})
