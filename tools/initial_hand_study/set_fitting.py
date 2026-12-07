"""Train per-card models on the offline archive without exposing old Test labels."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tools.initial_hand_study import study as baseline
from tools.initial_hand_study.matrix_fitting import accelerator_usage

ALPHAS = (0.0001, 0.001, 0.01, 0.03, 0.1)


@dataclass(frozen=True)
class Profile:
    latent: int
    hidden: int
    dropout: float
    lr: float
    weight_decay: float
    delta_l2: float = 0.05


PROFILES = {
    "compact": Profile(16, 64, 0.10, 0.002, 0.01),
    "wider": Profile(32, 64, 0.15, 0.0015, 0.03),
}


def selection_key(result):
    return result["log_loss"], result["reward_mse"]


def logistic_scores(y, p):
    return {"log_loss": float(baseline.loss_rows(y, p).mean()),
            "reward_mse": baseline.reference_mse(y, p)}


@dataclass
class Logistic:
    features: baseline.Features
    fit: baseline.Fit
    alpha: float
    trials: list

    def logits(self, idx, swapped=False):
        weights, bias = self.fit.payload
        return self.features.make("F3", idx, swapped) @ weights + bias

    def probabilities(self, idx, swapped=False):
        return self.fit.predict(self.features.make("F3", idx, swapped))


def train_logistic(data, train_idx, valid_idx, args):
    features = baseline.Features(data, train_idx)
    x, y = baseline.design(features, "F3", train_idx, True)
    xv, yv = features.make("F3", valid_idx), data.y[valid_idx]
    candidates = []
    for alpha in ALPHAS:
        fit = baseline.fit_model("logistic", x, y, xv, yv, args, seed=args.seed, alpha=alpha)
        row = {"alpha": alpha, "steps": fit.steps, "seconds": fit.elapsed,
               "train": logistic_scores(y, fit.predict(x)),
               "validation": logistic_scores(yv, fit.predict(xv))}
        candidates.append((row, fit))
    best, fit = min(candidates, key=lambda item: selection_key(item[0]["validation"]))
    return Logistic(features, fit, best["alpha"], [row for row, _ in candidates])


def permute_hands(ids, generator):
    permutation = torch.rand(ids.shape, device=ids.device, generator=generator).argsort(dim=-1)
    return ids.gather(-1, permutation)


class CardDesign:
    def __init__(self, world, table):
        self.world = world
        self.values = torch.as_tensor(table.values, device=world.device)
        self.table = table

    def batch(self, pos, view, generator=None):
        ids = self.world.hands[pos]
        if isinstance(view, bool):
            if view:
                ids = ids.flip(1)
            view = int(view)
        else:
            ids = torch.where(view.bool()[:, None, None], ids.flip(1), ids)
        if generator is not None:
            ids = permute_hands(ids, generator)
        return self.values[ids], self.world.state[view, pos]


@dataclass
class Neural:
    spec: object
    model: nn.Module
    profile: str
    seed: int
    epoch: int
    steps: int
    validation: dict
    history: list
    seconds: float
    time_to_best_epoch: float
    memory: dict | None
    positive_state: dict | None
    positive_epoch: int | None
    zero_parity_max: float | None


def _validation(logits, labels):
    p = logits.softmax(dim=-1)
    residual = labels - 1 - (p[:, 2] - p[:, 0])
    scores = torch.stack((F.cross_entropy(logits, labels), residual.square().mean()))
    return dict(zip(("log_loss", "reward_mse"), map(float, scores.detach().cpu().tolist()), strict=True))


def _snapshot(model):
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


@torch.inference_mode()
def predict_logits(model, design, idx, args, *, swapped=False, logistic=None, generator=None):
    world = design.world
    model.eval()
    position = world.locate(idx)
    base = (None if logistic is None else
            torch.as_tensor(logistic.logits(idx, swapped), device=world.device, dtype=torch.float32))
    chunks = []
    for start in range(0, len(position), args.batch_size):
        stop = start + args.batch_size
        cards, initial = design.batch(position[start:stop], swapped, generator)
        chunks.append(model(cards, initial, None if base is None else base[start:stop]))
    return torch.cat(chunks)


def probabilities(logits):
    return logits.softmax(dim=-1).cpu().numpy()


def train_neural(design, train_idx, valid_idx, args, *, kind, profile, seed, logistic=None):
    from tools.initial_hand_study.set_models import ModelSpec, make_model

    settings = PROFILES[profile]
    world = design.world
    train_pos = world.locate(train_idx)
    valid_pos = world.locate(valid_idx)
    train_y = world.labels[train_pos]
    valid_y = world.labels[valid_pos]
    device = world.device
    spec = ModelSpec(kind=kind, card_width=design.values.shape[-1],
                     state_width=world.state.shape[-1], latent=settings.latent,
                     hidden=settings.hidden, dropout=settings.dropout, hand_size=world.hands.shape[-1])
    torch.manual_seed(seed)
    model = make_model(spec).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay)
    batch_rng = torch.Generator(device=device).manual_seed(seed)
    train_base = None
    if logistic is not None:
        logits = np.stack([logistic.logits(train_idx, swapped) for swapped in (False, True)])
        train_base = torch.as_tensor(logits, device=device, dtype=torch.float32)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    state, validation, epoch_best, steps_best, best_time = None, None, None, None, None
    positive_state, positive_validation, positive_epoch = None, None, None
    history = []
    zero_parity = None
    steps = 0
    if logistic is not None:
        initial_logits = predict_logits(model, design, valid_idx, args, logistic=logistic)
        reference = torch.as_tensor(logistic.logits(valid_idx), device=device, dtype=torch.float32)
        zero_parity = float((initial_logits - reference).abs().max())
        if zero_parity != 0:
            raise ValueError("zero-initialized residual failed exact base logits on Validation")
        validation = _validation(initial_logits, valid_y)
        history.append({"epoch": 0, "steps": 0, "validation": validation})
        state, epoch_best, steps_best, best_time = _snapshot(model), 0, 0, perf_counter() - started

    num = len(train_pos)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        shuffled = torch.randperm(2 * num, generator=batch_rng, device=device)
        for ids in shuffled.split(args.batch_size):
            view, batch = ids // num, ids % num
            cards, initial = design.batch(train_pos[batch], view)
            target = torch.where(view.bool(), 2 - train_y[batch], train_y[batch])
            base = None if train_base is None else train_base[view, batch]
            optimizer.zero_grad(set_to_none=True)
            logits = model(cards, initial, base)
            ce = F.cross_entropy(logits, target)
            loss = ce if base is None else ce + settings.delta_l2 * (logits - base).square().mean()
            loss.backward()
            optimizer.step()
            total += ce.detach() * len(ids)
            steps += 1
        val = _validation(predict_logits(model, design, valid_idx, args, logistic=logistic), valid_y)
        elapsed = perf_counter() - started
        history.append({"epoch": epoch, "steps": steps, "train_log_loss": float(total) / (2 * num),
                        "validation": val, "seconds": elapsed})
        if logistic is not None and (positive_validation is None or
                                     selection_key(val) < selection_key(positive_validation)):
            positive_state, positive_validation, positive_epoch = _snapshot(model), val, epoch
        if validation is None or selection_key(val) < selection_key(validation):
            state, validation, epoch_best, steps_best, best_time = _snapshot(model), val, epoch, steps, elapsed
        if epoch - epoch_best >= args.patience:
            break

    model.load_state_dict(state)
    return Neural(spec, model, profile, seed, epoch_best, steps_best, validation, history,
                  perf_counter() - started, best_time, accelerator_usage(device),
                  positive_state, positive_epoch, zero_parity)
