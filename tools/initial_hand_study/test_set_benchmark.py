"""Contracts for timing a saved set predictor from host card IDs."""

import numpy as np
import torch

from tools.initial_hand_study import set_benchmark
from tools.initial_hand_study.study import Games


class Probe(torch.nn.Module):
    def encode(self, cards):
        return cards.square()

    def forward_encoded(self, encoded, state, base_logits=None):
        totals = encoded.sum(dim=(2, 3))
        logits = torch.stack((totals[:, 0], state[:, 1], totals[:, 1]), dim=1)
        return logits if base_logits is None else logits + base_logits

    def forward(self, cards, state, base_logits=None):
        return self.forward_encoded(self.encode(cards), state, base_logits)


def test_timed_input_covers_lookup_residual_and_both_perspectives():
    data = Games([{"game_id": "sample", "seed": "seed", "pair_id": "pair", "update": 1,
                   "dataset": "D1", "role": "self", "learner": 1, "first": 2, "reward_p1": 1,
                   "hands": [[{"definition_id": c}] * 9 for c in ("red", "blue")],
                   "policy_updates": [0, 0], "status": [{"hp": 41}, {"hp": 39}]}])
    rows = np.array([0])
    calls = []

    def base_logits(indices, swapped):
        calls.append((indices.tolist(), swapped))
        return np.array([[0.4, 0.3, 0.2]] if swapped else [[0.1, 0, 0.2]])

    pipeline = set_benchmark.SetPipeline(
        data, Probe().eval(), {"red": 0, "blue": 1}, np.array([[0.1], [0.2]], np.float32),
        torch.device("cpu"), base_logits
    )
    first, second = pipeline.prepare(rows, symmetric=True)
    torch.testing.assert_close(first[0].flip(1), second[0])
    torch.testing.assert_close(first[1][:, 2:12], second[1][:, 12:22])
    assert first[1][0, 1].item() == 0 and second[1][0, 1].item() == 1
    assert calls == [([0], False), ([0], True)]
    raw = pipeline.predict((first, second))
    cached = pipeline.encode_catalog()
    actual = pipeline.predict(pipeline.prepare(rows, encoded=cached, symmetric=True),
                              use_encoded=True)
    expected = (
        torch.tensor([0.19, 0.00, 0.56]).softmax(0)
        + torch.tensor([0.29, 1.30, 0.76]).softmax(0)
    ) / 2
    np.testing.assert_allclose(raw[0], expected.numpy(), atol=1e-6)
    np.testing.assert_allclose(actual, raw, atol=1e-6)


def test_timing_reports_all_stages_and_wall_clock_from_assembled_batch():
    seen = []

    def make():
        seen.append("feature")
        return 7

    def infer(value):
        assert value == 7
        seen.append("predict")

    result = set_benchmark.measure_batches(make, infer, 2, torch.device("cpu"))
    assert seen[-4:] == ["feature", "predict", "feature", "predict"]
    for phase in ("feature", "predict", "total"):
        assert result[phase]["repeats"] == 2
        assert result[phase]["p95_us"] >= result[phase]["median_us"]
