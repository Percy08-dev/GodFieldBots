from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest


@pytest.mark.parametrize(('kind', 'variant'), [
    ('mlp', 'baseline'),
    ('mlp', 'microbatch'),
    ('gru', 'shared-prefix'),
    ('transformer', 'shared-prefix'),
])
def test_v2_learner_commits_loss_receipts_after_each_real_epoch(monkeypatch, kind, variant):
    pytest.importorskip('torch')
    from gf_training.hpo_config import HPOTrainingConfig
    from gf_training.hpo_training_execution import TrainingExecutionSpec
    from tests.test_hpo_numeric import learner_for, rollout_for

    learner = learner_for(kind, recipe=replace(HPOTrainingConfig(), version='hpo-ppo-v2',
        collection_games=1, epochs=2, minibatch_size=2))
    learner._training_execution = TrainingExecutionSpec(variant=variant)
    rollout = rollout_for(learner, selected=((0, 0), (0, 2)))
    monkeypatch.setenv('GFB_HPO_LOSS_ENDPOINTS', '1')
    metrics = learner.update(rollout)
    assert metrics['loss_endpoints'] == {
        'schema_version': 1,
        'locations_sha256': hashlib.sha256(b'[[0,0],[0,2]]').hexdigest(),
        'epochs': [{'epoch': 1, 'losses': 2, 'bitmap_sha256': hashlib.sha256(b'\x03').hexdigest()},
                   {'epoch': 2, 'losses': 2, 'bitmap_sha256': hashlib.sha256(b'\x03').hexdigest()}],
    }


@pytest.mark.parametrize('schema', [9, 10])
def test_audit_refuses_substitute_viewer_even_when_one_selected_source(schema):
    from gf_training.hpo_collection import selection_for_counts
    from tools.hpo_selfplay_audit import update_population

    manifest = {'schedule_schema_version': 5, 'schedule': [{'episodes': [
        {'episode_id': 'episode', 'opponent_role': 'gen-1', 'learner_viewers': [2]}]}]}
    numeric = {'episodes': [{'episode': 'episode', 'actor': 2, 'frames': [{}]}]}
    selection = selection_for_counts((1,), decision_budget=9, used_before=7, learning_seed=17, batch=3)
    proof = {'schema_version': schema, 'selection': selection,
             'encoder': 'canonical-python' if schema == 9 else 'canonical-rust'}
    update = {'source_proof': proof, 'learner_seats': {'episode': [2]}, 'accepted_decisions': 1}
    counts, endpoints = update_population(manifest, numeric, update)
    assert counts == {('episode', 2): 1}
    assert endpoints == (('episode', 2, 0),)
    numeric['episodes'][0]['actor'] = 1
    with pytest.raises(ValueError, match='learning seats'):
        update_population(manifest, numeric, update)


def test_loss_receipt_requires_selected_mapping_and_exact_epoch_population():
    from tools.hpo_selfplay_audit import loss_evidence

    locations = ((0, 1), (1, 0))
    locations_sha = hashlib.sha256(b'[[0,1],[1,0]]').hexdigest()
    bitmap = hashlib.sha256(b'\x03').hexdigest()
    metrics = {'endpoint_evaluations': 4, 'loss_endpoints': {
        'schema_version': 1, 'locations_sha256': locations_sha,
        'epochs': [{'epoch': 1, 'losses': 2, 'bitmap_sha256': bitmap},
                   {'epoch': 2, 'losses': 2, 'bitmap_sha256': bitmap}]}}
    assert loss_evidence(metrics, locations, epochs=2, required=True) == 'observed'
    metrics['loss_endpoints']['epochs'][1]['bitmap_sha256'] = hashlib.sha256(b'\x01').hexdigest()
    with pytest.raises(ValueError, match='loss'):
        loss_evidence(metrics, locations, epochs=2, required=True)
    del metrics['loss_endpoints']
    assert loss_evidence(metrics, locations, epochs=2, required=False) == 'aggregate-only'
    with pytest.raises(ValueError, match='loss'):
        loss_evidence(metrics, locations, epochs=2, required=True)


def test_smoke_requires_all_committed_updates_and_the_expected_nonobjective_stop():
    from tools.hpo_selfplay_audit import _check_goal

    state = {'status': 'incomplete', 'stop_reason': 'update_cap', 'used_decisions': 251, 'updates': 4}
    spec = {'training_opponents': {'version': '2', 'generation_interval_updates': 2,
                                 'weights': {'self': '0.5', 'gen-1': '0.5'}},
            'training_recipe': {'collection_games': 4}, 'decision_budget': 28_673, 'operating': {'max_updates': 4}}
    _check_goal(state, spec, case='pair', objective=False)
    with pytest.raises(ValueError, match='commit all'):
        _check_goal(state | {'updates': 3}, spec, case='pair', objective=False)
    with pytest.raises(ValueError, match='healthy update_cap stop'):
        _check_goal(state | {'stop_reason': 'empty_collection'}, spec, case='pair', objective=False)
    with pytest.raises(ValueError, match='requires full'):
        _check_goal(state, spec, case=None, objective=True)


@pytest.mark.parametrize(('role', 'fixture_name'), [('heuristic', 'heuristic'), ('heuristic_refresh', 'refresh')])
def test_baseline_audit_replays_original_own_view_and_rejects_substituted_choice(role, fixture_name):
    from types import SimpleNamespace

    from gf_common.card_instance import action_config_v3
    from gf_common.card_instance_rules import parse_card_instance_rules
    from gf_common.structured import EventBank
    from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
    from gf_common.structured_wire import (
        parse_delta,
        parse_frame,
        parse_game_generated_v3,
        parse_selection,
    )
    from tests.test_rust_player_goldens import originals
    from tools.hpo_selfplay_audit import replay_baseline

    evidence = next(episode for episode in originals()['episodes'] if episode['name'] == 'refresh-history')
    actions = action_config_v3(evidence['actions'])
    rules = parse_card_instance_rules(evidence['rules'])
    bank = EventBank(evidence['actor'], evidence['name'], layout=layout)
    decisions = []
    for entry in evidence['decisions']:
        bank.append(parse_delta(entry['delta'], layout=layout))
        decisions.append(SimpleNamespace(frame=parse_frame(entry['frame'], layout=layout),
            generated=parse_game_generated_v3(entry['generated'], action_contract=actions.action_contract, rules=rules),
            selection=parse_selection(entry['policies'][fixture_name]['selection'])))
    journal = SimpleNamespace(header={'model_id': role, 'baseline_options': evidence['refresh_options'],
        'sampling_seed': evidence['sampling_seed'], 'episode_id': evidence['name'], 'viewer': evidence['actor']},
        end={'end_kind': 'natural'}, bank=bank.view(), decisions=decisions, accepted=tuple(range(len(decisions))))
    assert replay_baseline(journal, role, actions) == len(decisions) > 3
    changed = next(row for row in decisions if len(row.generated.table.kinds) > 1)
    changed.selection = replace(changed.selection, index=(changed.selection.index + 1) % len(changed.generated.table.kinds))
    with pytest.raises(ValueError, match='baseline replay differs'):
        replay_baseline(journal, role, actions)
