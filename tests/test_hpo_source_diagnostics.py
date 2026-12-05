import pytest


def test_collection_roles_separate_games_seats_inference_and_selected_rows():
    from gf_training.hpo_source_diagnostics import collection_diagnostics

    games = (
        ('self-a', 'self', ['current', 'current'], [1, 2], 8, {'win': {'winner': 1}}),
        ('heuristic-a', 'heuristic', ['baseline', 'current'], [2], 5, {'win': {'winner': 1}}),
        ('generation-a', 'gen-1', ['current', 'old'], [1], 4, {'win': {'winner': 1}}),
        ('self-b', 'self', ['current', 'current'], [1, 2], 6, 'draw'),
    )
    manifest = {
        'schedule_schema_version': 5,
        'schedule': [{'episodes': [{'episode_id': key, 'opponent_role': role, 'policies': labels,
                                    'learner_viewers': seats}]} for key, role, labels, seats, _, _ in games],
        'episodes': [{'episode_id': key, 'end_kind': 'natural', 'decisions': count, 'outcome': outcome}
                     for key, _, _, _, count, outcome in games],
        'service_usage': {'bindings': {'current': {}, 'old': {}},
                          'start': {'accepted': 30}, 'end': {'accepted': 50}},
        'config': {'hpo_spec': {'schema_version': 6, 'training_opponents': {'version': '2',
            'generation_interval_updates': 50,
            'weights': {'self': '0.3', 'heuristic': '0.22', 'gen-1': '0.23', 'gen-7': '0.25'}}}},
    }
    episodes = (('self-a', 1, 4), ('self-a', 2, 4), ('heuristic-a', 2, 2),
                ('generation-a', 1, 2), ('self-b', 1, 3), ('self-b', 2, 3))
    roles, observed = collection_diagnostics(manifest, episodes, ((0, 1), (1, 0), (2, 0), (4, 1)), 50)
    assert roles == ('self', 'self', 'heuristic', 'gen-1', 'self', 'self')
    assert observed['update'] == {'progress/game_actions': 23, 'progress/inference_decisions': 20}
    assert observed['opponents']['self'] == pytest.approx({
        'configured_weight': .3, 'resolved_weight': .4, 'actual_games': 2, 'actual_game_ratio': .5,
        'learner_player_count': 4, 'used_decisions': 3, 'used_decision_ratio': .75, 'inference_decisions': 14,
        'wins': 1, 'losses': 1, 'draws': 2, 'win_rate': .25, 'score_rate': .5,
        'game_length_mean': 7, 'game_length_p50': 7, 'game_length_p95': 7.9,
    })
    assert observed['opponents']['heuristic']['losses'] == 1
    assert observed['opponents']['heuristic']['inference_decisions'] == 2
    assert observed['opponents']['gen-1']['used_decisions'] == 0
    missing = observed['opponents']['gen-7']
    assert missing['configured_weight'] == .25 and missing['resolved_weight'] == missing['actual_games'] == 0
    assert 'win_rate' not in missing and 'game_length_mean' not in missing
    manifest['service_usage']['end']['accepted'] += 1
    _, mismatch = collection_diagnostics(manifest, episodes, ((0, 1),), 50)
    assert mismatch['update']['progress/inference_decisions'] == 21
    assert all('inference_decisions' not in row for row in mismatch['opponents'].values())


def test_selected_advantage_reward_and_old_critic_metrics():
    from gf_training.hpo_source_diagnostics import rollout_diagnostics

    columns = (
        ([.5, .25], [1., -1.], [.75, 1.], 1, None),
        ([.2], [0.], [-1.], -1, None),
    )
    observed = rollout_diagnostics(((0, 0), (1, 0)), columns.__getitem__, .5, ('self', 'another'))
    update = observed['update']
    assert update['reward/reward_mean'] == -.5  # First selected decision is not its trajectory's terminal row.
    assert update['reward/reward_std'] == .5
    assert update['advantage/advantage_raw_p50'] == pytest.approx(-.5375)
    assert update['advantage/advantage_normalized_mean'] == .5
    assert update['critic/value_prediction_mean'] == pytest.approx(.35)
    assert update['critic/value_target_std'] == pytest.approx(.875)
    assert observed['opponents']['self']['rollout_value_mse'] == .0625
    assert observed['opponents']['self']['reward_mean'] == 0
    assert 'explained_variance' not in observed['opponents']['self']
