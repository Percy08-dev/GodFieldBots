"""Specific ingress and masked-card regressions for the offline study."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.in_game_study import fitting
from tools.in_game_study.eval import paired_values, prior_predictions, reward_metrics, turn_index
from tools.in_game_study.study import sha
from tools.in_game_study.transfer import frozen_fit


def tiny_table():
    return np.arange(12, dtype=np.float32).reshape(4, 3) / 10


def tiny_inputs():
    public = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    cards = torch.tensor([[[1, 0, 2], [5, 0, 4]], [[2, 2, 0], [3, 4, 0]]])
    learned = torch.tensor([[9, 0, 0], [10, 0, 0]])
    attack = torch.tensor([[7.0], [8.0]])
    return public, cards, learned, attack


def test_count_legal_masks_private_but_preserves_public_learned_and_duplicates():
    public, cards, learned, attack = tiny_inputs()
    mode = fitting.Spec("count-mlp", "F2a", "ce", 2, 1, 4)
    model = fitting.make_model(mode, tiny_table())
    first = model(public, cards, learned, attack)
    mutated = cards.clone()
    mutated[:, 1, :] = 12
    torch.testing.assert_close(first, model(public, mutated, learned, attack))
    second = model(public, cards, torch.zeros_like(learned), attack)
    assert not torch.allclose(first, second)
    count = fitting.card_counts(cards, learned, 12, False)
    assert count[1, 1].item() == 2
    assert count[0, 12 + 8].item() == 1
    assert count[0, 12 + 4].item() == 0


def test_sets_excludes_padding_and_folds_static_projection_only():
    args = tiny_inputs()
    mode = fitting.Spec("deep-sets", "F4", "ce", 2, 1, 4)
    model = fitting.make_model(mode, tiny_table()).eval()
    with torch.inference_mode():
        result = model(*args)
        torch.testing.assert_close(result, model(*args, static_projection=model.static_projection()))
        public, cards, learned, attack = args
        cards = torch.nn.functional.pad(cards, (0, 2))
        torch.testing.assert_close(result, model(public, cards, learned, attack))


def test_sets_full_keeps_onehot_only_for_train_vocabulary():
    spec = fitting.Spec("deep-sets", "F4", "ce", 2, 1, 4, (0, 3))
    model = fitting.make_model(spec, tiny_table())
    np.testing.assert_array_equal(model.static[:, -2:].numpy(), [[1, 0], [0, 0], [0, 0], [0, 1]])
    assert model(*tiny_inputs()).shape == (2, 3)


def test_game_weighting_and_whole_seed_interval():
    r = np.array([1, -1, -1, -1, 1], np.int8)
    games = np.array([1, 2, 2, 2, 3])
    pred = np.array([0, -1, -1, -1, 0], np.float32)
    assert reward_metrics(r, pred, games)["game_balanced_mse"] == pytest.approx(2 / 3)
    scores = paired_values(r, pred, np.zeros(5), np.array([5, 5, 5, 5, 7]), np.zeros(5),
                           bootstrap=100, seed=17)
    assert scores["reward_mse_delta"]["estimate"] == pytest.approx(-0.6)
    assert scores["reward_mse_delta"]["ci95"][0] == pytest.approx(-0.75)
    assert scores["reward_mse_delta"]["ci95"][1] == pytest.approx(0)


def test_initial_baseline_uses_saved_actor_view_and_checks_row_alignment(tmp_path):
    games = SimpleNamespace(y=np.array([1, 2, 0, 1]), dataset=np.array(["D1"] * 4),
                            update=np.array([10, 890, 950, 999]), group=np.arange(4),
                            generation=np.array([0, 17, 18, 19]))
    p1 = np.array([[0.6, 0.2, 0.2], [0.4, 0.1, 0.5]])
    p2 = np.array([[0.1, 0.25, 0.65], [0.5, 0.35, 0.15]])
    archived = tmp_path / "initial.npz"
    metadata = {"index": [2, 3], "y": [0, 1], "group": [2, 3], "generation": [19, 20]}
    np.savez(archived, **metadata, **{"count-logistic": p1, "swapped_count-logistic": p2})
    actual = prior_predictions(games, np.array([3, 2, 2]), np.array([2, 1, 2]), archived)
    np.testing.assert_allclose(actual, [p2[1], p1[0], p2[0]])
    metadata["group"] = [3, 2]
    np.savez(archived, **metadata, **{"count-logistic": p1, "swapped_count-logistic": p2})
    with pytest.raises(AssertionError, match="previous Test group"):
        prior_predictions(games, np.array([2]), np.array([1]), archived)


def test_turn_bands_include_right_endpoint_and_end_times():
    edges = np.array([1, 5, 6, 10, 11, 20, 21, 30, 31, 50, 51, 100, 101, 149, 150, 200])
    np.testing.assert_array_equal(turn_index(edges), np.repeat(np.arange(8), 2))


def test_frozen_transfer_rejects_checkpoint_digest_mismatch(tmp_path):
    spec = fitting.Spec("deep-sets", "F4", "ce", 2, 1, 4)
    expected = fitting.make_model(spec, tiny_table()).eval()
    file = tmp_path / "frozen.pt"
    torch.save(fitting.snapshot(expected), file)
    record = {"file": file.name, "spec": asdict(spec), "size_bytes": file.stat().st_size, "sha256": sha(file)}
    actual = frozen_fit("deep-sets-F4-ce", record, tmp_path, tiny_table())
    torch.testing.assert_close(actual.model(*tiny_inputs()), expected(*tiny_inputs()))
    with pytest.raises(ValueError, match="sealed manifest"):
        frozen_fit("deep-sets-F4-ce", {**record, "sha256": "0" * 64}, tmp_path, tiny_table())
