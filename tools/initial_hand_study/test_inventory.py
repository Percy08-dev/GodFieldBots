from tools.initial_hand_study.inventory import summarize


def game(update, reward, dataset='D1', learner=1, seat=1):
    card = {'definition_id': 'club', 'kind': 'artifact'}
    return {
        'game_id': f'game-{seat}', 'seed': 'shared-seed', 'pair_id': 'paired',
        'dataset': dataset, 'update': update, 'generation': (update - 1) // 50,
        'role': 'self', 'learner': learner, 'first': 1, 'reward_p1': reward,
        'hands': [[card, card], [card]],
        'status': [{'player_id': 1, 'hp': 40}, {'player_id': 2, 'hp': 40}],
        'global': {'end_times': False},
        'policy_ids': ['learner', 'opponent'], 'policy_updates': [2, 1],
        'policy_models': ['mlp', 'mlp'], 'critic_first': 0.15,
    }


def test_inventory_keeps_duplicate_cards_and_clusters_learners_by_game():
    result, tables = summarize([game(800, 1), game(801, -1, 'D3', 2, 2)])
    assert result['datasets']['D1']['wins'] == 1
    assert result['datasets']['D3']['wins'] == 1
    assert result['datasets']['D4']['wins'] == 2
    assert result['datasets']['D4']['cross_split_seeds'] == 1
    assert result['datasets']['D4']['cross_split_pair_ids'] == 1
    assert {'dataset': 'D4', 'seat': 1, 'card': 'club', 'kind': 'artifact', 'state': '',
            'count': 4} in tables['cards']
