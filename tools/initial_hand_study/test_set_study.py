from types import SimpleNamespace

import numpy as np
import torch

from tools.initial_hand_study import set_fitting, set_study


def test_selection_uses_validation_log_loss_before_reward_mse():
    assert set_fitting.selection_key({"log_loss": 0.76, "reward_mse": 0.87}) < set_fitting.selection_key(
        {"log_loss": 0.77, "reward_mse": 0.83}
    )
    assert set_fitting.selection_key({"log_loss": 0.76, "reward_mse": 0.87}) < set_fitting.selection_key(
        {"log_loss": 0.76, "reward_mse": 0.88}
    )


def test_temporal_split_removes_shared_seed_from_later_fold():
    data = SimpleNamespace(
        update=np.array([1, 399, 401, 450, 500, 501]),
        group=np.array([0, 1, 1, 2, 3, 5]),
    )
    earlier, later = set_study.temporal_split(data, np.arange(6), 400, 500)
    np.testing.assert_array_equal(earlier, [0, 1])
    np.testing.assert_array_equal(later, [3, 4])


def test_independent_hand_permutation_preserves_positions_and_multiplicity():
    cards = torch.arange(36).reshape(2, 2, 9)
    cards[:, :, 4] = cards[:, :, 3]
    shuffled = set_fitting.permute_hands(cards, torch.Generator().manual_seed(527))
    assert not torch.equal(cards, shuffled)
    torch.testing.assert_close(cards.sort(dim=-1).values, shuffled.sort(dim=-1).values)


def test_delta_summary_ignores_probability_invariant_common_offset():
    base = np.array([[2.0, -1.0, 1.0], [0.0, 0.0, 0.0]])
    delta = np.array([[4.0, 4.0, 4.0], [-0.5, 0.0, 0.5]])
    summary = set_study.residual_summary(base + delta, base)
    assert summary["centered_rms"] > 0
    assert summary["max_abs_centered"] == 0.5
    assert summary["max_abs"] == 4.0
