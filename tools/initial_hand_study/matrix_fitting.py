"""Batched per-card matrix inputs and supervised MLP fits for the offline comparison."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tools.initial_hand_study.study import counts, loss_rows


def initial_context(data, idx, swapped):
    seat = 1 - (data.learner[idx] - 1) if swapped else data.learner[idx] - 1
    return np.column_stack((seat, seat + 1 == data.first[idx],
                            data.status[idx, seat], data.status[idx, 1 - seat])).astype(np.float32)


class MatrixGames:
    def __init__(self, data, idx, hands, device):
        self.device = torch.device(device)
        self.hands = torch.as_tensor(hands, dtype=torch.long, device=device)
        self.state = torch.as_tensor(np.stack([initial_context(data, idx, swapped)
                                               for swapped in (False, True)]), device=device)
        self.labels = torch.as_tensor(data.y[idx], dtype=torch.long, device=device)
        self.positions = np.full(len(data.y), -1, dtype=np.intp)
        self.positions[idx] = np.arange(len(idx))

    def locate(self, idx):
        positions = self.positions[idx]
        if np.any(positions < 0):
            raise ValueError("matrix input requested a game outside D1")
        return torch.as_tensor(positions, device=self.device)


class MatrixDesign:
    def __init__(self, world, card_table, sort_rank):
        self.world = world
        self.table = torch.as_tensor(card_table, device=world.device)
        self.rank = torch.as_tensor(sort_rank, device=world.device)
        self.card_width = self.table.shape[1]
        self.width = world.hands.shape[1] * world.hands.shape[2] * self.card_width + world.state.shape[-1]

    def features(self, hands, state, order="raw", generator=None):
        if order == "canonical":
            hands = hands.gather(2, self.rank[hands].argsort(dim=2, stable=True))
        elif order == "random":
            perm = torch.rand(hands.shape, generator=generator, device=hands.device).argsort(dim=2)
            hands = hands.gather(2, perm)
        cards = self.table[hands]
        return torch.cat((cards.flatten(start_dim=1), state), dim=1)

    def batch(self, pos, view, order="raw", generator=None):
        hands = self.world.hands[pos]
        if isinstance(view, bool):
            if view:
                hands = hands.flip(1)
            view = int(view)
        else:
            hands = torch.where(view.bool()[:, None, None], hands.flip(1), hands)
        return self.features(hands, self.world.state[view, pos], order, generator)


@dataclass(frozen=True)
class Config:
    learning_rate: float
    weight_decay: float
    dropout: float


CONFIGS = {
    "plain": Config(0.002, 0.01, 0.0),
    "regularized": Config(0.002, 0.05, 0.20),
}


@dataclass
class Fitted:
    model: nn.Sequential
    config: str
    width: int
    train_order: str
    eval_order: str
    epochs: int
    validation_log_loss: float
    history: list[float]
    elapsed: float
    memory: dict | None


def make_mlp(width, hidden, dropout):
    return nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 3))


def mlp_parameters(width, hidden):
    return hidden * (width + 1) + 64 * (hidden + 1) + 3 * (64 + 1)


def matched_width(width, target):
    return max(1, round((target - 64 - 3 * (64 + 1)) / (width + 1 + 64)))


def accelerator_usage(device):
    if device.type == "cuda":
        return {"allocated_bytes": torch.cuda.memory_allocated(device),
                "reserved_bytes": torch.cuda.memory_reserved(device),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
    return None


@torch.inference_mode()
def predict(model, design, pos, batch_size, *, swapped=False, order="raw", generator=None):
    model.eval()
    out = [model(design.batch(take, swapped, order, generator)).softmax(dim=-1).cpu().numpy()
           for take in pos.split(batch_size)]
    return np.concatenate(out)


def train(design, idx, valid_idx, args, *, profile, order="raw", hidden=128):
    config = CONFIGS[profile]
    device = design.world.device
    start = perf_counter()
    train_pos = design.world.locate(idx)
    valid_pos = design.world.locate(valid_idx)
    y_train = design.world.labels[train_pos]
    valid_labels = design.world.labels[valid_pos].cpu().numpy()
    prior_counts = counts(y_train.cpu().numpy())
    symmetric_counts = prior_counts + prior_counts[::-1]
    prior = (symmetric_counts + 0.5) / (2 * len(idx) + 1.5)
    torch.manual_seed(args.seed)
    model = make_mlp(design.width, hidden, config.dropout)
    with torch.no_grad():
        model[-1].bias.copy_(torch.as_tensor(np.log(prior), dtype=torch.float32))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    batches = torch.Generator(device=device).manual_seed(args.seed)
    orders = torch.Generator(device=device).manual_seed(args.seed + 1)
    eval_order = "raw" if order == "random" else order
    best_loss, best_state, best_epoch = np.inf, None, 0
    losses = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = torch.randperm(2 * len(idx), generator=batches, device=device)
        for take in permutation.split(args.batch_size):
            view = take // len(idx)
            pos = train_pos[take % len(idx)]
            target = design.world.labels[pos]
            target = torch.where(view.bool(), 2 - target, target)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(design.batch(pos, view, order, orders)), target)
            loss.backward()
            optimizer.step()
        probability = predict(model, design, valid_pos, args.batch_size, order=eval_order)
        val_loss = float(loss_rows(valid_labels, probability).mean())
        losses.append(val_loss)
        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if epoch - best_epoch >= 3:
            break
    model.load_state_dict(best_state)
    return Fitted(model, profile, hidden, order, eval_order, best_epoch, best_loss,
                  losses, perf_counter() - start, accelerator_usage(device))


@torch.inference_mode()
def interaction(model, design, test, train_idx, seed, *, same_hand):
    """Second finite difference of win vs loss logits, with no counterfactual labels."""
    rng = np.random.default_rng(seed)
    test_pos = design.world.locate(rng.choice(test, size=min(len(test), 1024), replace=False))
    train_pos = design.world.locate(train_idx)
    reservoir = design.world.hands[train_pos].flatten().cpu().numpy()
    initial = design.world.hands[test_pos]
    n = len(initial)
    seat = rng.integers(0, 2, size=n)
    slot = rng.integers(0, initial.shape[2], size=n)
    other_slot = (slot + rng.integers(1, initial.shape[2], size=n)) % initial.shape[2] if same_hand else slot
    seats = [seat, seat if same_hand else 1 - seat]
    positions = [slot, other_slot]
    row = np.arange(n)
    replacements = []
    for player, position in zip(seats, positions, strict=True):
        replaced = initial[row, player, position].cpu().numpy()
        source = rng.choice(reservoir, size=n)
        same = source == replaced
        while same.any():
            source[same] = rng.choice(reservoir, size=int(same.sum()))
            same = source == replaced
        replacements.append(torch.as_tensor(source, device=initial.device))
    state = design.world.state[0, test_pos]
    model.eval()
    values = []
    for first, second in ((False, False), (True, False), (False, True), (True, True)):
        hands = initial.clone()
        for k, changed in enumerate((first, second)):
            if changed:
                hands[row, seats[k], positions[k]] = replacements[k]
        logits = model(design.features(hands, state))
        values.append(logits[:, 2] - logits[:, 0])
    before, a, b, both = values
    delta = (both - a - b + before).abs().cpu().numpy()
    return {"n": n, "mean_abs_log_odds_interaction": float(delta.mean()),
            "p95_abs_log_odds_interaction": float(np.percentile(delta, 95))}
