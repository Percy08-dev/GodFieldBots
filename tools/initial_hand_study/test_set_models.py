"""Architecture invariants of the offline initial-hand prediction models."""

import pytest
import torch

from tools.initial_hand_study.set_models import ModelSpec, make_model

KINDS = (
    "shared_flatten",
    "deep_sets",
    "pair_within",
    "pair_cross",
    "pair_both",
    "residual_pairwise",
    "set_transformer",
)


@pytest.mark.parametrize("kind", KINDS)
def test_per_card_cache_matches_raw_input_in_both_perspectives(kind):
    generator = torch.Generator().manual_seed(8)
    model = make_model(ModelSpec(kind, card_width=7, dropout=0.2)).eval()
    card_table = torch.randn((11, 7), generator=generator)
    ids = torch.randint(11, (2, 2, 9), generator=generator)
    state = torch.randn((2, 2, 22), generator=generator)
    base = torch.randn((2, 2, 3), generator=generator)
    with torch.inference_mode():
        cache = model.encode(card_table)
        for view, hands in enumerate((ids, ids.flip(1))):
            logits = base[view] if kind == "residual_pairwise" else None
            raw = model(card_table[hands], state[view], logits)
            cached = model.forward_encoded(cache[hands], state[view], logits)
            assert raw.shape == (2, 3)
            torch.testing.assert_close(raw, cached, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kind", KINDS)
def test_permutation_contract(kind):
    torch.manual_seed(19)
    model = make_model(ModelSpec(kind, card_width=11)).eval()
    cards = torch.randn(4, 2, 9, 11)
    state = torch.randn(4, 22)
    # Expose dependence of a trained residual branch after the zero-init epoch.
    if kind == "residual_pairwise":
        torch.nn.init.normal_(model.head[-1].weight, std=0.1)
    base = torch.randn(4, 3) if kind == "residual_pairwise" else None
    permuted = torch.stack([cards[:, 0, torch.randperm(9)], cards[:, 1, torch.randperm(9)]], 1)
    with torch.inference_mode():
        raw = model(cards, state, base)
        changed = model(permuted, state, base)
    if kind == "shared_flatten":
        assert (raw - changed).abs().max() > 1e-4
    else:
        torch.testing.assert_close(raw, changed, rtol=1e-5, atol=2e-6)


def test_pairwise_uses_distinct_positions_and_ordered_cross_hand_roles():
    model = make_model(ModelSpec("pair_both", card_width=2, latent=2, hand_size=3)).eval()
    features = {}
    model.within.register_forward_pre_hook(lambda _, x: features.update(within=x[0]))
    model.cross.register_forward_pre_hook(lambda _, x: features.update(cross=x[0]))
    # Positions 0 and 1 contain the same card definition represented by [1, 2].
    z = torch.tensor([[[[1.0, 2.0], [1.0, 2.0], [3.0, 4.0]],
                       [[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]]])
    model.forward_encoded(z, torch.zeros(1, 22))
    within = features["within"].reshape(1, 2, 3, 6)
    cross = features["cross"].reshape(1, 3, 3, 6)
    assert within[0, 0].tolist() == [[2., 4., 0., 0., 1., 4.],
                                     [4., 6., 2., 2., 3., 8.],
                                     [4., 6., 2., 2., 3., 8.]]
    torch.testing.assert_close(cross[0, 2, 0], torch.tensor([3., 4., 5., 6., 15., 24.]))
    model.forward_encoded(z.flip(1), torch.zeros(1, 22))
    torch.testing.assert_close(features["cross"].reshape(1, 3, 3, 6)[0, 0, 2],
                               torch.tensor([5., 6., 3., 4., 15., 24.]))


def test_residual_initialization_is_exact_and_keeps_base_out_of_gradient():
    model = make_model(ModelSpec("residual_pairwise", card_width=4))
    cards = torch.randn(2, 2, 9, 4)
    state = torch.randn(2, 22)
    base = torch.tensor([[-2., 0., 2.], [1., 0., -1.]], requires_grad=True)
    with pytest.raises(ValueError, match="base logits"):
        model(cards, state)
    initial = model(cards, state, base)
    torch.testing.assert_close(initial, base, rtol=0, atol=0)
    torch.testing.assert_close(initial.softmax(-1), base.softmax(-1), rtol=0, atol=0)
    initial.sum().backward()
    assert base.grad is None
    assert model.head[-1].bias.grad is not None
    assert torch.count_nonzero(model.head[-1].bias.grad) == 3
