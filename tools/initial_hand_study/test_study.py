"""Regression tests for the offline experiment's information and evaluation boundaries."""

from types import SimpleNamespace

import numpy as np
import pytest

from tools.initial_hand_study import study


def row(update=1, seed="a", game_id="g", pair="p", **overrides):
    base = {"update": update, "seed": seed, "game_id": game_id, "pair_id": pair,
            "dataset": "D1", "role": "self", "learner": 1, "first": 2, "reward_p1": 1,
            "hands": [[{"definition_id": "a"}, {"definition_id": "a"}],
                      [{"definition_id": "b"}]], "policy_updates": [update - 1] * 2,
            "status": [{"hp": 40, "mp": 10, "money": 20}, {"hp": 39, "mp": 10, "money": 20}]}
    return {**base, **overrides}


def test_counts_and_perspective_swap_use_train_only_vocabulary():
    data = study.Games([row(),
                        row(901, "b", "g2", "p2",
                            hands=[[{"definition_id": "unseen"}], [{"definition_id": "b"}]])])
    features = study.Features(data, np.array([0]))
    assert features.keys == ("a", "b")
    assert features.make("F2", np.array([0, 1])).toarray().tolist() == [[2, 0, 0, 1], [0, 0, 0, 1]]
    assert features.make("F2", np.array([0]), swapped=True).toarray().tolist() == [[0, 1, 2, 0]]
    x, swap = (features.make("F3", np.array([0]), swapped=value).toarray()[0]
               for value in (False, True))
    assert x[4:6].tolist() == [0, 0]
    assert swap[4:6].tolist() == [1, 1]
    assert data.reward.tolist() == [1, 1]


def test_split_discards_seed_crossing_and_preserves_pairs():
    data = study.Games([row(), row(2, "a", "g2", "p"), row(901, "a", "g3", "q"),
                        row(901, "c", "g4", "r"), row(801, "b", "g5", "s")])
    train, val, test = study.fixed_split(data)
    assert [x.tolist() for x in (train, val, test)] == [[0, 1], [4], [3]]


def test_f1_unaugmented_training_cannot_acquire_opponent_only_card_columns():
    game = row(dataset="D2", learner=2, policy_updates=[None, 0])
    data = study.Games([game])
    features = study.Features(data, np.array([0]), own_only=True)
    assert features.keys == ("b",)
    assert features.make("F1", np.array([0])).toarray().tolist() == [[1]]


def test_metrics_draw_probability_and_reward_residual():
    y = np.array([0, 1, 2])
    p = np.array([[.5, .5, 0], [0, 1., 0], [0, 0, 1.]])
    observed = study.metrics(y, p, .5)
    assert observed["log_loss"] == pytest.approx(np.log(2) / 3)
    assert observed["brier"] == pytest.approx(1 / 6)
    assert observed["reward_mse"] == pytest.approx(1 / 12)
    assert observed["residual_mean"] == pytest.approx(-1 / 6)
    assert observed["mse_reduction"] == pytest.approx(5 / 6)
    assert observed["confusion"][1][1] == 1


def test_nested_group_order_keeps_both_games():
    groups = np.repeat(np.arange(12), 2)
    idx = np.arange(groups.size)
    gen = groups % 3
    a = study.nested_order(idx, groups, gen, seed=2)
    b = study.cap_order(a, groups, 8)
    c = study.cap_order(a, groups, 14)
    assert b.tolist() == c[:8].tolist()
    assert len(b) == 8
    assert np.bincount(groups[b]).max() == 2
    assert set(np.bincount(groups[b])) <= {0, 2}


def test_nested_group_order_reaches_even_budget_with_singleton_groups():
    groups = np.repeat(np.arange(5), [1, 2, 2, 1, 2])
    order = study.nested_order(np.arange(len(groups)), groups, groups % 2, seed=4)
    assert len(study.cap_order(order, groups, 4)) == 4
    assert len(study.cap_order(order, groups, 6)) == 6


def test_critic_uses_forecast_conditioned_on_the_first_players_own_hand():
    data = study.Games([row(critic_first=.2)])
    original = np.array([[0., 0., 1.]])
    reversed_view = np.array([[1., 0., 0.]])
    result = study.critic(data, np.array([0]), {"F1": original}, {"F1": reversed_view},
                          ("F1",), SimpleNamespace(bootstrap=5, seed=4))
    assert result["mse"] == pytest.approx(1.44)
    assert result["comparison"]["F1"]["mse"] == 0
