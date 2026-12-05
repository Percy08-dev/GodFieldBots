from __future__ import annotations

import os
from dataclasses import replace
from types import SimpleNamespace

import pytest


def test_comparison_uses_float_tolerance_but_requires_exact_rng_and_adam_steps():
    torch = pytest.importorskip('torch')
    from tools.hpo_selfplay_continuation import require_equal

    before = {'weights': torch.tensor([1.0], dtype=torch.float32),
        'step': torch.tensor(1.0), 'rng': torch.tensor([0], dtype=torch.uint8)}
    after = {**before, 'weights': before['weights'] + 1e-6}
    require_equal(before, after, 'checkpoint', approximate=True)
    for field, changed in [('step', torch.tensor(1.000001)), ('rng', torch.tensor([1], dtype=torch.uint8)),
                           ('weights', before['weights'].double())]:
        with pytest.raises(ValueError, match=field):
            require_equal(before, {**after, field: changed}, 'checkpoint', approximate=True)


def test_schedule_projection_checks_source_and_sampling_seeds_without_policy_artifact_ids():
    from gf_training.hpo_collection import selection_for_counts
    from tools.hpo_selfplay_continuation import project_source, require_equal

    episode = {'episode_id': 'b000002-self-p0-seat0', 'opponent_role': 'self', 'learner_viewers': [1, 2],
               'pair_id': 'b000002-self-p0', 'sampling_seeds': [27, 32], 'policies': ['snapshot-a'] * 2}
    manifest = {'schedule_schema_version': 5, 'schedule': [{'episodes': [episode], 'seed': 'game-seed'}],
                'episodes': [{'episode_id': episode['episode_id'], 'game_id': 'random-id-a', 'end_kind': 'natural'}]}
    numeric = {'episodes': [{'episode': episode['episode_id'], 'actor': viewer, 'frames': [{}]} for viewer in (1, 2)]}
    selection = selection_for_counts((1, 1), decision_budget=9, used_before=8, learning_seed=17, batch=2)
    update = {'source_proof': {'schema_version': 10, 'selection': selection, 'encoder': 'canonical-rust'},
              'learner_seats': {episode['episode_id']: [1, 2]}, 'accepted_decisions': 1}
    original = project_source(manifest, numeric, update)
    episode['policies'] = ['snapshot-b'] * 2
    manifest['episodes'][0]['game_id'] = 'random-id-b'
    require_equal(original, project_source(manifest, numeric, update), 'Source')
    episode['sampling_seeds'] = [32, 27]
    with pytest.raises(ValueError, match='sampling_seeds'):
        require_equal(original, project_source(manifest, numeric, update), 'Source')


def test_park_state_fingerprints_observe_actual_mutations_and_storage_replacement():
    torch = pytest.importorskip('torch')
    from gf_cli.rust_player_evaluation import _park_tensor

    tensor = torch.zeros(2)
    before = _park_tensor(tensor)
    duplicate = _park_tensor(tensor.clone())
    assert before['content'] == duplicate['content']
    assert before['storage'] != duplicate['storage']
    tensor.add_(1)
    after = _park_tensor(tensor)
    assert before['storage'] == after['storage']
    assert before['content'] != after['content']


def test_park_capture_checks_live_owners_and_reads_actual_state():
    import numpy as np

    torch = pytest.importorskip('torch')
    from gf_cli.rust_player_evaluation import _parked_trainer_state

    network = torch.nn.Linear(1, 1)
    network.register_buffer('running', torch.zeros(1), persistent=False)
    adam = torch.optim.Adam(network.parameters())
    network(torch.ones(1)).sum().backward()
    adam.step()
    learner = SimpleNamespace(network=network, optimizer=adam, steps=1, shuffle=np.random.default_rng(17))
    graph = SimpleNamespace(graph=object(), stream=object(), pool=(1, 0), checkpoint='current', roots={})
    service = SimpleNamespace(references={}, registry=SimpleNamespace(networks={'current': network}),
        _vacant={}, _slot_graphs={network: (graph, 0)}, _collection_graph=None,
        _slot_captures=1, _slot_rebindings=0, _graph_replays=1)
    runtime = SimpleNamespace(dispatcher=SimpleNamespace(checkpoint_references=dict), _active_routes={}, _holds={})
    state = {'updates': 1, 'optimizer_steps': 1, 'accepted_decisions': 2, 'used_decisions': 2, 'collected_decisions': 3}
    ops = SimpleNamespace(registry=SimpleNamespace(local=SimpleNamespace(learner=learner), service=service,
        service_id='test-service', records={1: {'parent_controls': {'collection_position': 1}}}, state=state, policies={}),
        admission=SimpleNamespace(observation={'host': {'pid': os.getpid()}}), collector=SimpleNamespace(runtime=runtime))
    before = _parked_trainer_state(ops)
    assert before == _parked_trainer_state(ops)
    network.running.add_(1)
    learner.shuffle.random()
    graph.graph = object()
    after = _parked_trainer_state(ops)
    assert before['network']['buffers']['running']['content'] != after['network']['buffers']['running']['content']
    assert before['shuffle_rng'] != after['shuffle_rng']
    assert before['slot_graphs'] != after['slot_graphs']
    runtime._active_routes['game'] = 1
    with pytest.raises(ValueError, match='retired participant scopes'):
        _parked_trainer_state(ops)


def test_cpu_sampler_tape_requires_exact_rng_even_when_samples_match():
    torch = pytest.importorskip('torch')
    from tools.hpo_selfplay_continuation import _compare_sampler_tape

    class Sampler:
        def __init__(self, extra_draw=False):
            self.rng = torch.Generator('cpu')
            self.extra_draw = extra_draw

        def reset(self, seed):
            self.rng.manual_seed(seed)

        def select_frame(self, frame, prefix, probabilities):
            assert frame.boundary == prefix
            sample = int(torch.multinomial(probabilities, 1, generator=self.rng).item())
            if self.extra_draw:
                torch.rand(3, generator=self.rng)
            return SimpleNamespace(index=sample)

    tape = SimpleNamespace(accepted=(0, 1), bank=SimpleNamespace(prefix=lambda boundary: boundary),
        decisions=[SimpleNamespace(frame=SimpleNamespace(boundary=i), generated=torch.tensor([1.0, 0.0]))
            for i in (1, 2)])
    assert _compare_sampler_tape(tape, tape, (Sampler(), Sampler()), seed=17, label='seat') == 2
    with pytest.raises(ValueError, match='seat.0.replay_torch_rng'):
        _compare_sampler_tape(tape, tape, (Sampler(), Sampler(extra_draw=True)), seed=17, label='seat')


@pytest.mark.parametrize('kind', ['mlp', 'gru', 'transformer'])
def test_cpu_owned_state_restore_matches_continuous_next_fixed_input_ppo_update(tmp_path, kind):
    torch = pytest.importorskip('torch')
    from gf_models.adam_state import capture_adam
    from gf_models.sharded_arrays import read_json
    from gf_training.hpo_artifacts import _restore_owned_learner
    from gf_training.hpo_collection import selection_for_counts
    from gf_training.hpo_config import HPOTrainingConfig
    from gf_training.hpo_owned_rollout import encode_owned_batch
    from tests.test_card_instance_learning import ACTIONS, RULES
    from tests.test_hpo_numeric import learner_for, rollout_for
    from tests.test_hpo_owned_numeric import captured_record
    from tools.hpo_selfplay_continuation import checkpoint_state, require_equal, update_result

    recipe = replace(HPOTrainingConfig(), epochs=2, minibatch_size=2)
    continuous = learner_for(kind, recipe=recipe)
    tape = ((0, 0), (0, 2))
    batch, owner, plan, initial, account, _ = captured_record(continuous)
    selection = selection_for_counts((3,), learning_seed=17, batch=0, decision_budget=2, used_before=0)
    first = encode_owned_batch(batch, owner=owner, plan=plan, snapshot_owner=initial, model=continuous.model,
        training=recipe, actions=ACTIONS, rules=RULES,
        selected_locations=tuple((0, i) for i in selection['indices']), selection=selection, budget=account)
    try:
        first.persist(tmp_path / 'first')
        continuous.update_owned(first)
    finally:
        first.close()
        batch.close()
        initial.close()
    # Prepare the same accepted own-seat tape using the actual boundary model.
    next_rollout = rollout_for(continuous, selected=tape)
    directory = tmp_path / 'boundary'
    snapshot = continuous.snapshot_owned(budget=account)
    files = snapshot.save(directory).files
    saved = checkpoint_state(directory, {'artifact_files': files, 'inference_sha256': files['inference.json'],
        'resume_sha256': files['resume.json'], 'optimizer_steps': continuous.steps})
    assert saved['resume']['optimizer']['state']

    def finish(learner):
        metrics = learner.update(next_rollout)
        return {name: value.detach().clone() for name, value in learner.network.state_dict().items()}, \
            dict(learner.network.named_buffers()), capture_adam(learner.network, learner.optimizer,
                learner.shuffle, learner.steps, 'cpu'), update_result({'accepted_decisions': len(tape), 'metrics': metrics})

    try:
        expected = finish(continuous)
        restored = learner_for(kind, recipe=recipe)
        torch.manual_seed(91827)
        _restore_owned_learner(restored, inference=snapshot.inference, resume=snapshot.resume,
            actor_metadata=snapshot.actor_metadata, resume_manifest=read_json(directory / 'resume.json'),
            generation=snapshot.generation, budget=account, actions=ACTIONS)
        require_equal(saved['resume']['torch_cpu_rng'], torch.get_rng_state(), 'restored torch RNG')
        assert (next(continuous.network.parameters()).data_ptr() != next(restored.network.parameters()).data_ptr())
        require_equal(expected, finish(restored), 'CPU continuation')
    finally:
        snapshot.close()
