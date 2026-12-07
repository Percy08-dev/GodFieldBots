"""Contracts specific to the independent card-matrix experiment."""

import numpy as np
import pytest
import torch

from tools.initial_hand_study import matrix_study
from tools.initial_hand_study.study import Games


def test_perspective_and_gather_keep_whole_card_rows():
    row = {"game_id": "sample", "seed": "seed", "pair_id": "pair", "update": 1,
           "dataset": "D1", "role": "self", "learner": 1, "first": 2, "reward_p1": 1,
           "hands": [[{"definition_id": f"{seat}-{pos}"} for pos in range(9)] for seat in range(2)],
           "policy_updates": [0, 0], "status": [{"hp": 41}, {"hp": 39}]}
    data = Games([row])
    raw = np.arange(18).reshape(1, 2, 9)
    table = torch.arange(36).reshape(18, 2).float()
    world = matrix_study.MatrixGames(data, np.array([0]), raw, "cpu")
    design = matrix_study.MatrixDesign(world, table, np.arange(18)[::-1].copy())
    pos = torch.tensor([0])
    ordinary = design.batch(pos, False)
    swapped = design.batch(pos, True)
    assert ordinary.shape == swapped.shape == (1, 58)
    torch.testing.assert_close(ordinary[:, :18], swapped[:, 18:36])
    torch.testing.assert_close(ordinary[:, 18:36], swapped[:, :18])
    assert ordinary[0, 36:38].tolist() == [0.0, 0.0]
    assert swapped[0, 36:38].tolist() == [1.0, 1.0]
    assert ordinary[0, 38].item() == swapped[0, 48].item() == pytest.approx(0.025)
    ordered = design.batch(pos, False, "canonical")
    assert ordered[0, :18].reshape(9, 2).tolist() == table[:9].flip(0).tolist()


def test_rare_cohort_is_fit_on_train_only():
    raw = np.array([[[0, 1, 1], [1, 1, 1]], [[2, 2, 2], [1, 1, 1]]])
    report, cohort = matrix_study.rare_cohort(raw[:1], raw[1:], ["rare", "common", "unknown"])
    assert report["threshold_count"] == 1
    assert report["definitions"] == ["rare"]
    assert report["unseen_in_test"] == ["unknown"]
    assert cohort.tolist() == [False]


def test_capacity_match_uses_parameter_count():
    target = matrix_study.mlp_parameters(100, 128)
    width = matrix_study.matched_width(150, target)
    assert abs(matrix_study.mlp_parameters(150, width) - target) <= 215
