import json

import pytest

from tools.initial_hand_study.extract import critic_initial, initial_state, replay_initial


def replay(revision=0, winner=1):
    observation = {
        'state_revision': revision, 'turn': 1, 'first_player': 2,
        'phase': 'awaiting_action', 'required_choice': 'turn_action',
        'viewer_player_id': 1, 'current_player': 2, 'active_player': 2,
        'observation_schema_version': '2', 'result': None, 'actionable': False,
        'rule_set_version': 'true-match-1v1-v3', 'card_ref_scheme': 'aes256-card-ref-v1',
    }
    row = {
        'game_id': 'sample', 'viewer_player_id': 1, 'requested_turn': None,
        'observation_schema_version': '2', 'public_event_schema_version': '3',
        'rule_set_version': 'true-match-1v1-v3', 'card_ref_scheme': 'aes256-card-ref-v1',
        'episode_end': {'result': {'win': {'winner': winner}}, 'type': 'terminal'},
        'turns': [{'active_player': 2, 'turn': 1, 'decisions': [
            {'aborted': False, 'action_options': None, 'actor': 2, 'observation': observation,
             'visible_action': {'type': 'concealed'}, 'visible_events': [{'future': True}]},
        ]}],
    }
    return json.dumps(row, sort_keys=True, separators=(',', ':')).encode(), observation


def test_replay_projection_matches_full_document():
    raw, observation = replay()
    assert replay_initial(raw, 0, len(raw), 1, 'sample', {'win': {'winner': 1}}) == observation


@pytest.mark.parametrize('revision,winner', [(1, 1), (0, 2)])
def test_replay_rejects_noninitial_or_mismatched_episode(revision, winner):
    raw, _ = replay(revision, winner)
    with pytest.raises(ValueError):
        replay_initial(raw, 0, len(raw), 1, 'sample', {'win': {'winner': 1}})


def test_initial_hand_keeps_duplicate_definition_ids_and_miracle_state():
    cards = [
        {'card_ref': str(index), 'definition_id': 'club', 'kind': 'artifact'}
        for index in range(8)
    ]
    cards.append({'card_ref': '8', 'definition_id': 'fog', 'kind': 'miracle', 'state': 'unused'})
    own = {
        'player_id': 1, 'hp': 40, 'mp': 10, 'money': 20, 'guardian': None, 'ascended': False,
        'status': {'dark_cloud': False, 'disease': None, 'dream': False, 'flash': False, 'fog': False},
        'cards': cards,
    }
    hand, status = initial_state({'own': own}, 1)
    assert hand.count({'definition_id': 'club', 'kind': 'artifact'}) == 8
    assert hand[-1] == {'definition_id': 'fog', 'kind': 'miracle', 'state': 'unused'}
    assert status['learned_miracles'] == []
    own['status']['dream'] = True
    with pytest.raises(ValueError, match='perceived-hand masking'):
        initial_state({'own': own}, 1)


def test_critic_requires_the_same_revision_zero_observation():
    _, observation = replay()
    observation = dict(observation, viewer_player_id=2, actionable=True)
    decision = {
        'kind': 'decision', 'decision': 0, 'command': {'expected_revision': 0},
        'selection': {'policy_version': 'recorded-policy', 'value': 0.25},
        'frame': {'actor': 2, 'revision': 0, 'payload': {'observation': observation}},
    }
    raw = (json.dumps({'kind': 'events'}) + '\n' + json.dumps(decision) + '\n').encode()
    assert critic_initial(raw, 0, len(raw), observation, 'recorded-policy') == 0.25
    with pytest.raises(ValueError, match='not verified'):
        critic_initial(raw, 0, len(raw), dict(observation, first_player=1), 'recorded-policy')
    with pytest.raises(ValueError, match='not verified'):
        critic_initial(raw, 0, len(raw), observation, 'wrong-policy')
