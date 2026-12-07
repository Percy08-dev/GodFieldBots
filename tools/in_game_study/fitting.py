"""Fit compact same-revision, offline value predictors in Torch batches."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn

from tools.initial_hand_study.matrix_fitting import accelerator_usage

FEATURES = ("F1", "F2", "F3", "F2a", "F4")


@dataclass(frozen=True)
class Spec:
    family: str
    feature: str
    objective: str
    public_width: int
    attack_width: int
    definitions: int
    identity_ids: tuple[int, ...] = ()

    @property
    def own(self):
        return self.feature != "F1"

    @property
    def private(self):
        return self.feature in ("F3", "F4")

    @property
    def attack(self):
        return self.feature in ("F2a", "F4")


def card_counts(cards, learned, width, private):
    """Count by definition and dynamic state, with zero reserved for padding."""
    own, other = cards.unbind(1)
    counts = torch.zeros((len(own), 2, width + 1), dtype=torch.float32, device=own.device)
    counts[:, 0].scatter_add_(1, own, torch.ones_like(own, dtype=counts.dtype))
    counts[:, 1].scatter_add_(1, learned, torch.ones_like(learned, dtype=counts.dtype))
    if private:
        counts[:, 1].scatter_add_(1, other, torch.ones_like(other, dtype=counts.dtype))
    return counts[:, :, 1:].flatten(1)


class ValueModel(nn.Module):
    def __init__(self, spec, static):
        super().__init__()
        self.spec = spec
        width = spec.public_width + spec.attack_width
        if spec.family == "deep-sets":
            if not spec.own:
                raise ValueError("Deep Sets requires card inputs")
            width += 64
            if spec.identity_ids:
                identity = np.zeros((len(static), len(spec.identity_ids)), dtype=np.float32)
                identity[np.asarray(spec.identity_ids), np.arange(len(spec.identity_ids))] = 1
                static = np.concatenate((static, identity), axis=1)
            self.register_buffer("static", torch.as_tensor(static), persistent=False)
            self.card_affine = nn.Linear(static.shape[1], 32)
            self.card_state = nn.Embedding(3, 32)
            self.card_out = nn.Linear(32, 32)
        elif spec.own:
            width += 2 * 3 * spec.definitions
        outputs = 3 if spec.objective == "ce" else 1
        if spec.family == "logistic":
            self.head = nn.Linear(width, outputs)
        else:
            self.head = nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Linear(128, 64),
                                      nn.ReLU(), nn.Linear(64, outputs))

    def static_projection(self):
        return self.card_affine(self.static)

    def project_cards(self, static_projection):
        # The only reusable table is the first static affine operation. The
        # embedding of the observed card state is combined on each forward.
        projection = self.static_projection() if static_projection is None else static_projection
        pair = projection[None, :, :] + self.card_state.weight[:, None, :]
        return self.card_out(pair.relu()).relu().flatten(0, 1)

    def card_summary(self, cards, learned, static_projection):
        embeddings = self.project_cards(static_projection)
        own, other = cards.unbind(1)
        own = self.pool(embeddings, own)
        known = self.pool(embeddings, learned)
        if self.spec.private:
            known = known + self.pool(embeddings, other)
        return torch.cat((own, known), dim=1)

    def pool(self, embeddings, codes):
        index = (codes - 1).clamp_min(0)
        return (embeddings[index] * (codes != 0).unsqueeze(-1)).sum(1)

    def features(self, public, cards, learned, attack, *, static_projection=None):
        spec = self.spec
        state = torch.cat((public, attack if spec.attack else torch.zeros_like(attack)), dim=1)
        if spec.own:
            if spec.family == "deep-sets":
                hands = self.card_summary(cards, learned, static_projection)
            else:
                hands = card_counts(cards, learned, 3 * spec.definitions, spec.private)
            state = torch.cat((state, hands), dim=1)
        return state

    def predict_features(self, state):
        raw = self.head(state)
        return raw if self.spec.objective == "ce" else raw[:, 0].tanh()

    def forward(self, public, cards, learned, attack, *, static_projection=None):
        return self.predict_features(self.features(public, cards, learned, attack, static_projection=static_projection))

    def regularizer(self):
        return sum(parameter.square().sum() for parameter in self.head.parameters()
                   if parameter.ndim > 1)


def make_model(spec, static):
    return ValueModel(spec, static)


def model_value(outputs, objective):
    if objective != "ce":
        return outputs
    p = outputs.softmax(1)
    return p[:, 2] - p[:, 0]


class DeviceRows:
    """Retain compact input tensors once. Expand card codes only on a batch."""

    def __init__(self, arrays, device):
        self.device = torch.device(device)
        self.public = torch.from_numpy(arrays["public"]).to(self.device, dtype=torch.float32)
        self.cards = torch.from_numpy(arrays["cards"].view(np.int16)).to(self.device)
        self.learned = torch.from_numpy(arrays["learned_public"].view(np.int16)).to(self.device)
        self.attack = torch.from_numpy(arrays["attack"]).to(self.device, dtype=torch.float32)
        self.reward = torch.from_numpy(arrays["reward"]).to(self.device, dtype=torch.int8)

    def batch(self, idx, spec):
        if spec.own:
            # Private codes are deliberately not read in the legal-only path.
            cards = (self.cards[idx].long() if spec.private
                     else self.cards[idx, :1].long().expand(-1, 2, -1))
            learned = self.learned[idx].long()
        else:
            cards = learned = None
        attack = self.attack[idx] if spec.attack else self.public.new_zeros((len(idx), spec.attack_width))
        return self.public[idx], cards, learned, attack

    def reward_at(self, idx):
        return self.reward[idx].long()


@dataclass
class Fit:
    model: ValueModel
    spec: Spec
    seed: int
    strength: float
    best_epoch: int
    optimizer_steps: int
    validation_mse: float
    validation_log_loss: float | None
    fit_seconds: float
    best_seconds: float
    memory: dict | None
    history: list

    def record(self):
        return {"spec": asdict(self.spec), "seed": self.seed, "strength": self.strength,
                "best_epoch": self.best_epoch, "optimizer_steps": self.optimizer_steps,
                "validation_mse": self.validation_mse, "validation_log_loss": self.validation_log_loss,
                "fit_seconds": self.fit_seconds, "best_seconds": self.best_seconds,
                "parameters": sum(p.numel() for p in self.model.parameters()),
                "memory": self.memory, "history": self.history}


def validation_moments(model, world, valid, spec, batch_size):
    totals = world.public.new_zeros(2)
    model.eval()
    with torch.no_grad():
        static = model.static_projection() if spec.family == "deep-sets" else None
        for take in valid.split(batch_size):
            guess = model(*world.batch(take, spec), static_projection=static)
            r = world.reward_at(take)
            totals[0] += (model_value(guess, spec.objective) - r).square().sum()
            if spec.objective == "ce":
                totals[1] += nn.functional.cross_entropy(guess, r + 1, reduction="sum")
    mse, ll = (totals / len(valid)).tolist()
    return mse, ll if spec.objective == "ce" else None


def snapshot(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def fit_model(world, static, train, valid, spec, args, *, seed, strength=0.0001):
    torch.manual_seed(seed)
    rng = torch.Generator(device=world.device).manual_seed(seed)
    train = torch.as_tensor(train, device=world.device, dtype=torch.long)
    valid = torch.as_tensor(valid, device=world.device, dtype=torch.long)
    model = make_model(spec, static).to(world.device)
    if spec.objective == "ce":
        prior = (torch.bincount(world.reward_at(train) + 1, minlength=3) + 0.5).float()
        end = model.head if spec.family == "logistic" else model.head[-1]
        with torch.no_grad():
            end.bias.copy_((prior / prior.sum()).log())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008 if spec.family == "logistic" else 0.0015,
                                  weight_decay=0 if spec.family == "logistic" else strength)
    if world.device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    best = (float("inf"), float("inf"))
    started = perf_counter()
    history = []
    steps = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = world.public.new_zeros(2)
        for take in train[torch.randperm(len(train), generator=rng, device=world.device)].split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            r = world.reward_at(take)
            output = model(*world.batch(take, spec))
            value = model_value(output, spec.objective)
            mse = (value - r).square().mean()
            loss = nn.functional.cross_entropy(output, r + 1) if spec.objective == "ce" else mse
            objective = loss + strength / 2 * model.regularizer() if spec.family == "logistic" else loss
            objective.backward()
            optimizer.step()
            totals += torch.stack((loss.detach(), mse.detach())) * len(take)
            steps += 1
        val_mse, val_ll = validation_moments(model, world, valid, spec, args.batch_size)
        train_loss, train_mse = (totals / len(train)).tolist()
        elapsed = perf_counter() - started
        history.append({"epoch": epoch, "steps": steps, "train_loss": train_loss, "train_mse": train_mse,
                        "validation_mse": val_mse, "validation_log_loss": val_ll, "seconds": elapsed})
        key = (val_mse, val_ll if val_ll is not None else 0)
        if not np.isfinite(key).all():
            raise ValueError("nonfinite validation metrics")
        if key < best:
            best = key
            state = snapshot(model)
            best_epoch = epoch
            best_steps = steps
            best_seconds = elapsed
        if epoch - best_epoch >= args.patience:
            break
    memory = accelerator_usage(world.device)
    model.load_state_dict(state)
    return Fit(model.eval(), spec, seed, strength, best_epoch, best_steps, best[0],
               best[1] if spec.objective == "ce" else None, perf_counter() - started,
               best_seconds, memory, history)


@torch.inference_mode()
def forecast(fit, world, idx, batch_size):
    selected = torch.as_tensor(idx, device=world.device, dtype=torch.long)
    spec = fit.spec
    static = fit.model.static_projection() if spec.family == "deep-sets" else None
    chunks = []
    for take in selected.split(batch_size):
        result = fit.model(*world.batch(take, spec), static_projection=static)
        if spec.objective == "ce":
            result = result.softmax(1)
        chunks.append(result.cpu().numpy())
    return np.concatenate(chunks)
