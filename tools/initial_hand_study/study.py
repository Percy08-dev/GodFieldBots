"""Offline three-class initial-hand feasibility experiment on verified game rows."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import resource
import sys
import time
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from scipy.stats import rankdata

CLASSES = ("loss", "draw", "win")
SIZES = (256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
GENERATION_UPDATES = 50
ONLINE_WARMUP_GENERATIONS = 5
REPLAY_GENERATIONS = 5
REPLAY_DECAY = 0.8
DRAW_FLOOR = 1e-15
INITIAL_RESOURCES = (40, 10, 20)


class Games:
    def __init__(self, rows):
        game_ids = set()
        pairs = {}
        seed_groups = {}
        self.update, self.group, self.dataset, self.role = [], [], [], []
        self.learner, self.first, self.reward, self.critic_first = [], [], [], []
        self.hands, self.status, self.distance = [], [], []
        for row in rows:
            if row["game_id"] in game_ids:
                raise ValueError("duplicate verified Game ID")
            game_ids.add(row["game_id"])
            seed = row["seed"]
            pair = row["pair_id"]
            if pairs.setdefault(pair, seed) != seed:
                raise ValueError("a seat pair contains different GameSeeds")
            self.group.append(seed_groups.setdefault(seed, len(seed_groups)))
            self.update.append(row["update"])
            self.dataset.append(row["dataset"])
            self.role.append(row["role"])
            learner = row["learner"]
            self.learner.append(learner)
            self.first.append(row["first"])
            self.reward.append(row["reward_p1"] * (1 if learner == 1 else -1))
            self.critic_first.append(row.get("critic_first"))
            self.hands.append(tuple(tuple(sys.intern(card["definition_id"]) for card in hand)
                                    for hand in row["hands"]))
            self.status.append(tuple(public_state(seat) for seat in row["status"]))
            policy_updates = row["policy_updates"]
            self.distance.append((policy_updates[learner - 1] - policy_updates[2 - learner])
                                 / GENERATION_UPDATES if None not in policy_updates else 0)
        for key in ("update", "group", "dataset", "role", "learner", "first", "reward",
                    "status", "distance"):
            setattr(self, key, np.asarray(getattr(self, key)))
        self.critic_first = np.asarray(self.critic_first, dtype=float)
        self.generation = (self.update - 1) // GENERATION_UPDATES
        self.y = self.reward + 1


def public_state(seat):
    if "status" in seat:
        status = seat["status"]
    else:
        status = seat
    return tuple((seat.get(key, default) - default) / default
                 for key, default in zip(("hp", "mp", "money"), INITIAL_RESOURCES, strict=True)) + (
        seat.get("ascended", False),
        *(status.get(key, False) for key in ("dark_cloud", "dream", "flash", "fog")),
        status.get("disease") is not None,
        seat.get("guardian") is not None,
    )


def read_games(path):
    with gzip.open(path, "rt") as source:
        return Games(json.loads(line) for line in source)


def fixed_split(data):
    if not np.all((data.update >= 1) & (data.update <= 1000)):
        raise ValueError("verified rows must use PPO updates 1–1000")
    partition = np.searchsorted([800, 900], data.update, side="left")
    earliest = np.full(int(data.group.max()) + 1, 3)
    np.minimum.at(earliest, data.group, partition)
    return tuple(np.flatnonzero((partition == split) & (earliest[data.group] == split))
                 for split in range(3))


def within_generation(data, idx):
    earliest = np.full(int(data.group.max()) + 1, 1000)
    np.minimum.at(earliest, data.group[idx], data.generation[idx])
    return idx[data.generation[idx] == earliest[data.group[idx]]]


class Features:
    def __init__(self, data, train, *, own_only=False):
        self.data = data
        source_hands = ((data.hands[i][data.learner[i] - 1],) if own_only else data.hands[i]
                        for i in train)
        self.keys = tuple(sorted({card for pair in source_hands for hand in pair for card in hand}))
        self.columns = {key: col for col, key in enumerate(self.keys)}

    def encode_hands(self, idx, seats, *, both=True):
        size = len(self.columns)
        width = 2 * size if both else size
        positions = np.empty(len(idx) + 1, dtype=np.int32)
        positions[0] = 0
        columns = []
        get = self.columns.get
        for j, (i, own) in enumerate(zip(idx, seats, strict=True)):
            hands = self.data.hands[i]
            columns.extend(col for card in hands[own] if (col := get(card)) is not None)
            if both:
                columns.extend(col + size for card in hands[1 - own] if (col := get(card)) is not None)
            positions[j + 1] = len(columns)
        result = sparse.csr_matrix(
            (np.ones(len(columns), np.float32), np.asarray(columns, dtype=np.int32), positions),
            shape=(len(idx), width),
        )
        result.sum_duplicates()
        return result

    def compose(self, feature, idx, seats, hands=None):
        data = self.data
        start = np.column_stack((seats, seats + 1 == data.first[idx])).astype(np.float32)
        if feature == "F0":
            return sparse.csr_matrix(start)
        if feature in {"F4", "F0O"}:
            opponent = np.column_stack((data.dataset[idx] == "D1",
                                        data.role[idx] == "heuristic",
                                        data.role[idx] == "heuristic_refresh",
                                        data.dataset[idx] == "D3",
                                        data.distance[idx])).astype(np.float32)
            if feature == "F0O":
                return sparse.csr_matrix(np.column_stack((start, opponent)))
        if feature in {"F1", "F2"}:
            return hands
        statuses = np.column_stack((data.status[idx, seats], data.status[idx, 1 - seats]))
        context = np.column_stack((start, statuses)).astype(np.float32)
        if feature == "F4":
            context = np.column_stack((context, opponent))
        return sparse.hstack((hands, sparse.csr_matrix(context)), format="csr")

    def make(self, feature, idx, swapped=False):
        seats = self.data.learner[idx] - 1
        if swapped:
            seats = 1 - seats
        hands = None if feature in {"F0", "F0O"} else self.encode_hands(
            idx, seats, both=feature != "F1")
        return self.compose(feature, idx, seats, hands)


def design(features, feature, idx, augment):
    x = features.make(feature, idx)
    y = features.data.y[idx]
    if not augment:
        return x, y
    x = sparse.vstack((x, features.make(feature, idx, swapped=True)), format="csr")
    return x, np.concatenate((y, 2 - y))


def counts(y):
    return np.bincount(y, minlength=3)


def loss_rows(y, p):
    return -np.log(np.clip(p[np.arange(len(y)), y], DRAW_FLOOR, 1))


def reward_prediction(p):
    return p[:, 2] - p[:, 0]


def reward_parts(y, p):
    reward = y - 1
    res = reward - reward_prediction(p)
    return reward, res


def confusion(y, p):
    return np.bincount(3 * y + p.argmax(axis=1), minlength=9).reshape(3, 3)


def uniform_bins(probabilities):
    return np.minimum((probabilities * 10).astype(np.intp), 9)


def calibration(y, p):
    curves = {}
    for label, observed, predicted in (
        *((name, y == c, p[:, c]) for c, name in enumerate(CLASSES)),
        ("top_label", p.argmax(axis=1) == y, p.max(axis=1)),
    ):
        chosen = uniform_bins(predicted)
        curve = []
        for bin_id in range(10):
            mask = chosen == bin_id
            n = np.count_nonzero(mask)
            curve.append({"bin": bin_id, "n": int(n),
                          "predicted": float(predicted[mask].mean()) if n else None,
                          "observed": float(observed[mask].mean()) if n else None})
        curves[label] = curve
    return curves


def auc_ovr(y, p):
    auc = {}
    for i, name in enumerate(CLASSES):
        positive = y == i
        n = positive.sum()
        if n in (0, len(y)):
            auc[name] = None
        else:
            rank = rankdata(p[:, i])
            auc[name] = float((rank[positive].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))
    return auc


def brier_rows(y, p):
    return np.square(p - np.eye(3)[y]).sum(axis=1)


def metrics(y, p, baseline_mse, *, detail=True):
    reward, residual = reward_parts(y, p)
    mse = np.square(residual).mean()
    var = reward.var()
    matrix = confusion(y, p)
    support = matrix.sum(axis=1)
    recall = np.divide(matrix.diagonal(), support, out=np.zeros(3), where=support != 0)
    divisor = support + matrix.sum(axis=0)
    f1 = np.divide(2 * matrix.diagonal(), divisor, out=np.zeros(3), where=divisor != 0)
    result = {
        "n": len(y), "class_counts": dict(zip(CLASSES, counts(y).tolist(), strict=True)),
        "log_loss": float(loss_rows(y, p).mean()),
        "brier": float(brier_rows(y, p).mean()),
        "accuracy": float(matrix.trace() / len(y)),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "macro_f1": float(f1.mean()), "confusion": matrix.tolist(),
        "reward_mse": float(mse), "reward_mean": float(reward.mean()), "reward_variance": float(var),
        "expected_reward_mean": float(reward_prediction(p).mean()),
        "residual_mean": float(residual.mean()), "residual_variance": float(residual.var()),
        "mse_reduction": float(1 - mse / baseline_mse) if baseline_mse else None,
        "explained_variance": float(1 - residual.var() / var) if var else None,
    }
    if detail:
        curves = calibration(y, p)
        auc = auc_ovr(y, p)
        result["roc_auc_ovr"] = auc
        result["roc_auc_macro_ovr"] = (float(np.mean(list(auc.values())))
                                       if all(v is not None for v in auc.values()) else None)
        ece = {name: sum(row["n"] * abs(row["predicted"] - row["observed"])
                         for row in rows if row["n"]) / len(y) for name, rows in curves.items()}
        result["ece_top_label"] = ece["top_label"]
        result["ece_macro_class"] = float(np.mean([ece[name] for name in CLASSES]))
        result["calibration"] = curves
    return result


def nested_order(idx, groups, strata, *, seed):
    rng = np.random.default_rng(seed)
    by_group = defaultdict(list)
    for i in idx.tolist():
        by_group[int(groups[i])].append(i)
    by_stratum = defaultdict(list)
    for ids in by_group.values():
        by_stratum[strata[ids[0]]].append(ids)
    ordered = []
    for groups_in_stratum in by_stratum.values():
        for j, pos in enumerate(rng.permutation(len(groups_in_stratum))):
            ordered.append(((j + rng.random()) / len(groups_in_stratum), groups_in_stratum[pos]))
    # Pair singleton groups so the requested even game counts need not cut a pair.
    result = []
    singleton = []
    for _, ids in sorted(ordered):
        if len(ids) == 1:
            singleton.extend(ids)
            if len(singleton) < 2:
                continue
            result.extend(singleton)
            singleton.clear()
        else:
            result.extend(ids)
    return np.array([*result, *singleton], dtype=np.intp)


def cap_order(order, groups, size):
    if size >= len(order):
        return order
    end = size
    while end and groups[order[end - 1]] == groups[order[size]]:
        end -= 1
    return order[:end]


class Fit:
    def __init__(self, kind, payload, *, steps=None, n=0, threads=1, elapsed=0):
        self.kind, self.payload, self.steps = kind, payload, steps
        self.n, self.threads, self.elapsed = n, threads, elapsed

    def predict(self, x, *, device="cpu"):
        if self.kind == "constant":
            return np.broadcast_to(self.payload, (x.shape[0], 3))
        if self.kind == "logistic":
            coef, bias = self.payload
            return softmax(x @ coef + bias, axis=1)
        if self.kind == "lightgbm":
            p = self.payload.predict(x, num_iteration=self.steps, num_threads=self.threads)
            eps = 0.5 / (self.n + 1.5)
            return p * (1 - 3 * eps) + eps
        import torch

        with torch.inference_mode():
            self.payload.eval()
            out = []
            for start in range(0, x.shape[0], 2048):
                tensor = torch.from_numpy(x[start:start + 2048].toarray()).to(device)
                out.append(self.payload(tensor).softmax(dim=1).cpu().numpy())
        return np.concatenate(out)

    @property
    def parameters(self):
        if self.kind == "constant":
            return int(self.payload.size)
        if self.kind == "logistic":
            return sum(int(part.size) for part in self.payload)
        if self.kind == "mlp":
            return sum(p.numel() for p in self.payload.parameters())
        leaves = [row["num_leaves"] for row in self.payload.dump_model(num_iteration=self.steps)["tree_info"]]
        # Each leaf score plus each internal-node threshold. Split feature IDs are discrete metadata.
        return sum(2 * n - 1 for n in leaves)


def new_mlp(width, seed):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Linear(128, 64),
                         nn.ReLU(), nn.Linear(64, 3))


def train_mlp(x, y, *, epochs, seed, validation=None, continuation=None, weights=None):
    import torch
    from torch.nn import functional as F

    started = time.perf_counter()
    is_new = continuation is None
    model, optimizer = (None, None) if is_new else continuation
    if is_new:
        model = new_mlp(x.shape[1], seed)
        with torch.no_grad():
            prior = (counts(y) + 0.5) / (len(y) + 1.5)
            model[-1].bias.copy_(torch.tensor(np.log(prior), dtype=torch.float32))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    best_loss, best_state, best_epoch = float("inf"), None, 0
    fit = Fit("mlp", model, n=len(y))
    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(y))
        for start in range(0, len(perm), 1024):
            take = perm[start:start + 1024]
            values = torch.from_numpy(x[take].toarray())
            target = torch.from_numpy(y[take].astype(np.int64, copy=False))
            optimizer.zero_grad(set_to_none=True)
            logits = model(values)
            if weights is None:
                loss = F.cross_entropy(logits, target)
            else:
                weight = torch.from_numpy(weights[take].astype(np.float32, copy=False))
                loss = (F.cross_entropy(logits, target, reduction="none") * weight).sum() / weight.sum()
            loss.backward()
            optimizer.step()
        if validation is not None:
            xv, yv = validation
            score = loss_rows(yv, fit.predict(xv)).mean()
            if score < best_loss - 1e-6:
                best_loss = score
                best_epoch = epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if epoch - best_epoch >= 3:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    fit.steps = best_epoch if validation is not None else epochs
    fit.elapsed = time.perf_counter() - started
    return fit, (model, optimizer)


def fit_model(kind, x, y, xv, yv, args, *, seed, alpha=None):
    started = time.perf_counter()
    prior = (counts(y) + 0.5) / (len(y) + 1.5)
    if kind == "constant":
        return Fit(kind, counts(y) / len(y), elapsed=time.perf_counter() - started, n=len(y))
    if kind == "mlp":
        return train_mlp(x, y, epochs=args.epochs, seed=seed, validation=(xv, yv))[0]
    if kind == "lightgbm":
        import lightgbm as lgb

        source = lgb.Dataset(x, y)
        target = lgb.Dataset(xv, yv, reference=source)
        params = {"objective": "multiclass", "num_class": 3, "metric": "multi_logloss", "verbosity": -1,
                  "learning_rate": 0.08, "num_leaves": 15, "min_data_in_leaf": 30,
                  "lambda_l2": 1, "num_threads": args.threads, "seed": seed,
                  "deterministic": True, "force_col_wise": True}
        model = lgb.train(params, source, valid_sets=[target], num_boost_round=args.rounds,
                          callbacks=[lgb.early_stopping(12, verbose=False)])
        return Fit(kind, model, steps=model.best_iteration, threads=args.threads, n=len(y),
                   elapsed=time.perf_counter() - started)
    if kind != "logistic":
        raise ValueError(f"unknown model {kind}")
    width = x.shape[1]
    transpose = x.transpose().tocsr()
    one_hot = np.eye(3)[y]
    alpha = args.alpha if alpha is None else alpha
    initial = np.zeros((width + 1, 3), dtype=np.float64)
    initial[-1] = np.log(prior)
    # A half observation per intercept class keeps all probabilities finite.
    norm = len(y) + 1.5

    def objective(theta):
        params = theta.reshape(width + 1, 3)
        weights = params[:-1]
        bias = params[-1]
        logits = x @ weights + bias
        z = logsumexp(logits, axis=1)
        penalty = (alpha / 2) * np.square(weights).sum()
        loss = ((z - logits[np.arange(len(y)), y]).sum() + 1.5 * logsumexp(bias)
                - 0.5 * bias.sum()) / norm + penalty
        error = np.exp(logits - z[:, None]) - one_hot
        grad = np.vstack((transpose @ error / norm + alpha * weights,
                          (error.sum(axis=0) + 1.5 * softmax(bias) - 0.5) / norm))
        return loss, grad.ravel()

    optimum = minimize(objective, initial.ravel(), method="L-BFGS-B", jac=True,
                       options={"maxiter": 100, "ftol": 1e-9, "gtol": 1e-6})
    params = optimum.x.reshape(width + 1, 3)
    return Fit(kind, (params[:-1], params[-1]), steps=int(optimum.nit), n=len(y),
               elapsed=time.perf_counter() - started)


def bootstrap_samples(values, groups, generation, *, replicates, seed):
    """Resample intact seeds within generation. Overlapping seeds stay in their first block."""
    unique, inverse = np.unique(groups, return_inverse=True)
    block = np.full(len(unique), 1000)
    np.minimum.at(block, inverse, generation)
    weight = np.bincount(inverse)
    packed = np.column_stack([np.bincount(inverse, weights=values[:, j])
                              for j in range(values.shape[1])])
    rng = np.random.default_rng(seed)
    sums = np.zeros((replicates, values.shape[1]))
    sizes = np.zeros(replicates)
    for current in np.unique(block):
        members = np.flatnonzero(block == current)
        for start in range(0, replicates, 16):
            stop = min(start + 16, replicates)
            chosen = rng.choice(members, size=(stop - start, len(members)))
            sums[start:stop] += packed[chosen].sum(axis=1)
            sizes[start:stop] += weight[chosen].sum(axis=1)
    return sums / sizes[:, None]


def interval(values):
    return np.quantile(values, (0.025, 0.975)).tolist()


def paired(y, p, reference, groups, generation, args):
    observed, residual = reward_parts(y, p)
    _, ref = reward_parts(y, reference)
    columns = np.column_stack((loss_rows(y, p) - loss_rows(y, reference),
                               brier_rows(y, p) - brier_rows(y, reference),
                               residual ** 2 - ref ** 2,
                               observed, observed ** 2,
                               residual, residual ** 2, ref, ref ** 2))
    sampled = bootstrap_samples(columns, groups, generation, replicates=args.bootstrap, seed=args.seed)
    mean = columns.mean(axis=0)

    def variance_difference(matrix):
        yvar = matrix[..., 4] - matrix[..., 3] ** 2
        variance_change = (matrix[..., 8] - matrix[..., 7] ** 2
                           - matrix[..., 6] + matrix[..., 5] ** 2)
        return np.divide(variance_change, yvar, out=np.full_like(yvar, np.nan), where=yvar > 0)

    names = ("log_loss_delta", "brier_delta", "reward_mse_delta")
    result = {name: {"estimate": float(mean[i]), "ci95": interval(sampled[:, i])}
              for i, name in enumerate(names)}
    ev = variance_difference(sampled)
    if np.isfinite(ev).all():
        result["explained_variance_delta"] = {
            "estimate": float(variance_difference(mean)), "ci95": interval(ev)}
    return result


def linked_updates(updates, groups):
    """All updates linked by a shared seed belong to one bootstrap cluster."""
    parents = {update: update for update in np.unique(updates)}

    def root(update):
        while update != parents[update]:
            update = parents[update]
        return update

    first = {}
    for update, group in zip(updates, groups, strict=True):
        a = root(update)
        b = root(first.setdefault(group, update))
        parents[max(a, b)] = min(a, b)
    return np.array([root(update) for update in updates])


def score_bins(y, p, groups, generation, args):
    observed, residual = reward_parts(y, p)
    score = p[:, 2] + 0.5 * p[:, 1]
    actual = (observed + 1) / 2
    binned = uniform_bins(score)
    result = []
    for bin_id in range(10):
        keep = binned == bin_id
        n = int(keep.sum())
        cluster_count = len(np.unique(groups[keep]))
        row = {"bin": bin_id, "n": n, "seed_clusters": cluster_count}
        if n:
            distribution = counts(y[keep]) / n
            columns = np.column_stack((actual, y == 0, y == 1, y == 2,
                                       residual, np.square(residual)))[keep]
            row.update({"predicted": float(score[keep].mean()), "observed": float(actual[keep].mean()),
                        "rates": dict(zip(CLASSES, distribution.tolist(), strict=True)),
                        "residual_mean": float(residual[keep].mean()),
                        "residual_variance": float(residual[keep].var())})
            if cluster_count >= 2:
                sampled = bootstrap_samples(columns, groups[keep], generation[keep],
                                            replicates=args.bootstrap, seed=args.seed + bin_id)
                row["observed_ci95"] = interval(sampled[:, 0])
                row["rate_ci95"] = {name: interval(sampled[:, c + 1])
                                    for c, name in enumerate(CLASSES)}
                row["residual_mean_ci95"] = interval(sampled[:, 4])
                row["residual_variance_ci95"] = interval(sampled[:, 5] - sampled[:, 4] ** 2)
        result.append(row)
    return result


def select_rows(source, mask):
    return tuple(part[mask[part]] for part in source)


def reference_mse(y, p):
    return float(np.square(reward_parts(y, p)[1]).mean())


def fixed_models(data, splits, args):
    candidates = {f"{kind}-{feature}": (kind, feature)
                  for kind in ("logistic", "lightgbm", "mlp") for feature in ("F1", "F2", "F3")}
    candidates["logistic-F0"] = ("logistic", "F0")
    results, all_models = {}, {}
    for name in ("D1", "D2", "D3", "D4"):
        train, valid, test = select_rows(
            splits, data.dataset == name if name != "D4" else np.ones(len(data.y), dtype=bool))
        if min(map(len, (train, valid, test))) == 0:
            results[name] = {"status": "insufficient_verified_games"}
            continue
        f = Features(data, train)
        augment = name == "D1"
        own = f if augment else Features(data, train, own_only=True)
        by_key = {"constant": Fit("constant", counts(data.y[train]) / len(train), n=len(train))}
        specs = dict(candidates)
        if name == "D4":
            specs.update({f"{kind}-F4": (kind, "F4") for kind in ("logistic", "lightgbm", "mlp")})
            specs["logistic-F0O"] = ("logistic", "F0O")
        scores = {"constant": loss_rows(data.y[valid], by_key["constant"].predict(
            sparse.csr_matrix((len(valid), 0)))).mean()}
        feature_cost = {}
        for feature in dict.fromkeys(feature for _, feature in specs.values()):
            transform = own if feature == "F1" else f
            start = time.perf_counter()
            x, y = design(transform, feature, train, augment)
            xv = transform.make(feature, valid)
            feature_cost[feature] = time.perf_counter() - start
            for key, (kind, name_feature) in specs.items():
                if name_feature != feature:
                    continue
                fit = fit_model(kind, x, y, xv, data.y[valid], args, seed=args.seed)
                scores[key] = loss_rows(data.y[valid], fit.predict(xv)).mean()
                by_key[key] = fit
                print(f"{name} {key} validation={scores[key]:.6f} fit_seconds={fit.elapsed:.2f}", flush=True)
        selected = min(scores, key=lambda key: scores[key])
        best_hand = min((key for key in specs if specs[key][1] != "F0"
                         and specs[key][1] != "F0O"), key=lambda key: scores[key])
        by_kind = {kind: min((key for key in specs if specs[key][0] == kind), key=lambda key: scores[key])
                   for kind in ("logistic", "lightgbm", "mlp")}
        if name == "D1":
            save_models(args.output, f, by_key, specs, dict(by_kind, constant="constant"), args)
        record = {"selected": selected, "best_hand": best_hand, "selected_by_family": by_kind,
                  "vocabulary_size": len(f.keys), "own_vocabulary_size": len(own.keys),
                  "splits": dict(zip(("train", "validation", "test"),
                                     (len(part) for part in (train, valid, test)), strict=True)),
                  "fits": {}}
        raw = {}
        swapped_raw = {}
        # Selection above consumes validation data only; all candidates now receive the same test.
        for key, fit in by_key.items():
            _, feature = specs.get(key, ("constant", "F0"))
            transform = own if feature == "F1" else f
            pv = fit.predict(transform.make(feature, valid))
            pt = fit.predict(transform.make(feature, test))
            raw[key] = pt
            val_base = reference_mse(data.y[valid], by_key["constant"].predict(f.make("F0", valid)))
            test_base = reference_mse(data.y[test], by_key["constant"].predict(f.make("F0", test)))
            item = {"validation": metrics(data.y[valid], pv, val_base),
                    "test": metrics(data.y[test], pt, test_base),
                    "train_seconds": fit.elapsed, "train_rows": fit.n or (len(train) * (1 + augment)),
                    "train_validation_feature_seconds": 0 if key == "constant" else feature_cost[feature],
                    "fitted_steps": fit.steps, "parameters": fit.parameters}
            if augment:
                swapped_raw[key] = fit.predict(f.make(feature, test, swapped=True))
                swapped = swapped_raw[key][:, ::-1]
                item["swap_consistency"] = {"mean_total_variation": float(abs(pt - swapped).sum(axis=1).mean() / 2),
                                            "max_total_variation": float(abs(pt - swapped).sum(axis=1).max() / 2)}
            record["fits"][key] = item
        report = {}
        for current, reference in ((selected, "constant"), (best_hand, "logistic-F0"),
                                    (by_kind["mlp"], by_kind["lightgbm"]),
                                    (by_kind["logistic"], by_kind["mlp"]),
                                    (by_kind["logistic"], by_kind["lightgbm"]),
                                    *((f"{kind}-F2", f"{kind}-F1") for kind in by_kind),
                                    *((f"{kind}-F3", f"{kind}-F2") for kind in by_kind)):
            report[f"{current}_minus_{reference}"] = paired(
                data.y[test], raw[current], raw[reference], data.group[test], data.generation[test], args)
        if name == "D4":
            for kind in by_kind:
                left, right = f"{kind}-F4", f"{kind}-F3"
                report[f"{left}_minus_{right}"] = paired(
                    data.y[test], raw[left], raw[right], data.group[test], data.generation[test], args)
            report["logistic-F4_minus_logistic-F0O"] = paired(
                data.y[test], raw["logistic-F4"], raw["logistic-F0O"],
                data.group[test], data.generation[test], args)
        record["paired"] = report
        record["score_bins"] = {key: score_bins(data.y[test], raw[key], data.group[test],
                                              data.generation[test], args)
                                for key in dict.fromkeys((selected, best_hand, *by_kind.values()))}
        record["generations"] = {}
        for current in np.unique(data.generation[test]):
            mask = data.generation[test] == current
            y = data.y[test][mask]
            base = reference_mse(y, raw["constant"][mask])
            record["generations"][str(current + 1)] = {
                key: metrics(y, raw[key][mask], base, detail=False) for key in by_key}
        if name == "D1":
            update_groups = linked_updates(data.update[test], data.group[test])
            record["paired_update_cluster"] = {
                f"{left}_minus_{right}": paired(data.y[test], raw[left], raw[right], update_groups,
                                                data.generation[test], args)
                for left, right in ((best_hand, "constant"), (best_hand, "logistic-F0"),
                                    (by_kind["mlp"], by_kind["lightgbm"]),
                                    (by_kind["logistic"], by_kind["mlp"]),
                                    (by_kind["logistic"], by_kind["lightgbm"]),
                                    *((f"{kind}-F2", f"{kind}-F1") for kind in by_kind))
            }
            for label, mask in (("scheduled_self", data.role[test] == "self"),
                                ("other_same_checkpoint", data.role[test] != "self")):
                if mask.any():
                    y = data.y[test][mask]
                    base = reference_mse(y, raw["constant"][mask])
                    record[label] = {key: metrics(y, pt[mask], base)
                                     for key, pt in raw.items()}
            first_hand = min((key for key, (_, feature) in specs.items() if feature == "F1"),
                             key=lambda key: scores[key])
            both_hands = min((key for key, (_, feature) in specs.items() if feature == "F2"),
                             key=lambda key: scores[key])
            record["critic"] = critic(data, test, raw, swapped_raw,
                                      ("constant", first_hand, both_hands, best_hand), args,
                                      train=train)
        elif name in {"D2", "D3", "D4"}:
            record["test_by_role"] = {}
            for role in np.unique(data.role[test]):
                roles = data.role[test] == role
                role_y = data.y[test][roles]
                base = reference_mse(role_y, raw["constant"][roles])
                record["test_by_role"][str(role)] = {
                    key: metrics(role_y, raw[key][roles], base, detail=False)
                    for key in dict.fromkeys(("constant", "logistic-F0", selected, best_hand))}
        np.savez_compressed(args.output / f"predictions-{name}.npz", index=test, y=data.y[test],
                            generation=data.generation[test] + 1, group=data.group[test], **raw)
        results[name] = record
        all_models[name] = (train, valid, test, best_hand, specs[best_hand])
        write_json(args.output / "fixed.json", results)
    return results, all_models


def critic(data, test, predictions, swapped_predictions, candidates, args, *, train=None):
    keep = np.isfinite(data.critic_first[test])
    if not keep.any():
        return {"n": 0}
    indices = test[keep]
    primary_moves_first = data.first[indices] == data.learner[indices]
    side = np.where(primary_moves_first, 1, -1)
    target = data.reward[indices] * side
    critic_error = target - data.critic_first[indices]
    rows = {"n": len(indices), "mse": float(np.square(critic_error).mean()),
            "residual_mean": float(critic_error.mean()), "residual_variance": float(critic_error.var()),
            "comparison": {}}
    for key in dict.fromkeys(candidates):
        if key == "constant" and train is not None:
            train_side = np.where(data.first[train] == data.learner[train], 1, -1)
            actor_prior = counts(data.reward[train] * train_side + 1) / len(train)
            p = np.broadcast_to(actor_prior, (len(indices), 3))
            rows["constant_prior_first_actor"] = actor_prior.tolist()
        else:
            p = np.where(primary_moves_first[:, None], predictions[key][keep],
                         swapped_predictions[key][keep])
        other_error = target - reward_prediction(p)
        delta = np.square(other_error) - np.square(critic_error)
        samples = bootstrap_samples(delta[:, None], data.group[indices], data.generation[indices],
                                    replicates=args.bootstrap, seed=args.seed)
        rows["comparison"][key] = {"mse": float(np.square(other_error).mean()),
                                    "residual_mean": float(other_error.mean()),
                                    "residual_variance": float(other_error.var()),
                                    "supervised_minus_critic_mse": float(delta.mean()),
                                    "ci95": interval(samples[:, 0])}
    return rows


def comparison_fit(data, train, valid, test, kind, feature, args, *, seed, reference_train):
    f = Features(data, train)
    x, y = design(f, feature, train, True)
    xv = f.make(feature, valid)
    fit = fit_model(kind, x, y, xv, data.y[valid], args, seed=seed)
    reference = np.broadcast_to(counts(data.y[reference_train]) / len(reference_train), (len(test), 3))
    return {"model": kind, "feature": feature, "n_train": len(train),
            "vocabulary_size": len(f.keys), "train_seconds": fit.elapsed, "fitted_steps": fit.steps,
            "validation_log_loss": float(loss_rows(data.y[valid], fit.predict(xv)).mean()),
            "test": metrics(data.y[test], fit.predict(f.make(feature, test)),
                            reference_mse(data.y[test], reference), detail=False)}


def history_suites(data, first, args):
    train, valid, test, _, (kind, feature) = first
    strata = np.array([f"{g}/{role}" for g, role in zip(data.generation, data.role, strict=True)])
    periods = []
    windows = (1, 401, 601, 751)
    matched = int((data.update[train] >= windows[-1]).sum())
    if matched and matched % 2:
        matched -= 1
    for ordinal, lower in enumerate(windows, start=1):
        window = train[data.update[train] >= lower]
        if not len(window):
            continue
        modes = {"all": window}
        if 0 < matched < len(window):
            modes["matched"] = cap_order(nested_order(window, data.group, strata, seed=args.seed),
                                         data.group, matched)
        for mode, chosen in modes.items():
            row = comparison_fit(data, chosen, valid, test, kind, feature, args,
                                 seed=args.seed, reference_train=train)
            row.update({"period": f"T{ordinal}", "lower_update": lower, "mode": mode})
            periods.append(row)
            print(f"{row['period']} {mode} n={len(chosen)} test={row['test']['log_loss']:.6f}", flush=True)
    curves = []
    for target in (*[n for n in SIZES if n < len(train)], "all"):
        sampling_seeds = (args.seed, args.seed + 12, args.seed + 24) if target != "all" and target <= 4096 else (args.seed,)
        for seed in sampling_seeds:
            chosen = train if target == "all" else cap_order(
                nested_order(train, data.group, strata, seed=seed), data.group, target)
            row = comparison_fit(data, chosen, valid, test, kind, feature, args,
                                 seed=args.seed, reference_train=train)
            row.update({"target": target, "sampling_seed": seed})
            curves.append(row)
            print(f"curve {target} seed={seed} n={len(chosen)} test={row['test']['log_loss']:.6f}", flush=True)
    return periods, curves


def online_suite(data, args):
    import copy

    available = within_generation(data, np.flatnonzero(data.dataset == "D1"))
    generations = {g: available[data.generation[available] == g] for g in np.unique(data.generation[available])}
    ordered = sorted(generations)
    warm_generations = list(range(ONLINE_WARMUP_GENERATIONS))
    if len(ordered) <= ONLINE_WARMUP_GENERATIONS or ordered[:ONLINE_WARMUP_GENERATIONS] != warm_generations:
        return []
    first = generations[0]
    ordered_first = nested_order(first, data.group, data.generation, seed=args.seed)
    probe = cap_order(ordered_first, data.group, max(2, len(first) // 10))
    generations[0] = first[~np.isin(first, probe)]
    warm = np.concatenate([generations[g] for g in warm_generations])
    features = Features(data, warm)
    matrices = {g: design(features, "F3", rows, True) for g, rows in generations.items()}
    probe_x = features.make("F3", probe)
    before = warm_generations.copy()

    def update(method, history, latest, previous, seed, cap=False):
        recent = history[-REPLAY_GENERATIONS:]
        blocks = {"C0": history, "C1": [latest], "C2": [latest],
                  "C3": recent, "C4": recent, "C5": recent}
        selected = blocks[method]
        train_x = sparse.vstack([matrices[g][0] for g in selected], format="csr")
        train_y = np.concatenate([matrices[g][1] for g in selected])
        if cap and len(generations[latest]) > 1024:
            pool = generations[latest]
            sampled = cap_order(nested_order(pool, data.group, data.generation, seed=seed), data.group, 1024)
            train_x, train_y = design(features, "F3", sampled, True)
        weights = None
        if method == "C5":
            weights = np.concatenate([np.full(len(matrices[g][1]), REPLAY_DECAY ** (latest - g))
                                      for g in selected])
        return train_mlp(train_x, train_y, epochs=args.online_epochs if previous is None else 2,
                         seed=seed, continuation=previous, weights=weights)

    methods = ("C0", "C1", "C2", "C3", "C4", "C5", "C2-1024")
    states = {method: update(method[:2], before, before[-1], None, args.seed, cap=method.endswith("1024"))
              for method in methods}
    constant = counts(data.y[warm]) / len(warm)
    result = []
    ablations = {}
    test_predictions = defaultdict(list)
    test_indices = []
    for generation in ordered[ONLINE_WARMUP_GENERATIONS:]:
        test = generations[generation]
        x = features.make("F3", test)
        y = data.y[test]
        baseline = reference_mse(y, np.broadcast_to(constant, (len(y), 3)))
        old_y = data.y[probe]
        old_base = reference_mse(old_y, np.broadcast_to(constant, (len(probe), 3)))
        phase = "train" if generation < 16 else "validation" if generation < 18 else "test"
        # Every prediction for this block is made before its labels reach a training call.
        scores = {}
        for method, (fit, _) in states.items():
            scores[method] = fit.predict(x)
            fitted_this_block = method != "C0" or generation == ordered[ONLINE_WARMUP_GENERATIONS]
            row = {"method": method, "generation": int(generation + 1), "phase": phase,
                   "test_updates": [int(data.update[test].min()), int(data.update[test].max())],
                   "metrics": metrics(y, scores[method], baseline, detail=False),
                   "train_seconds": fit.elapsed if fitted_this_block else 0,
                   "n_train_games": fit.n // 2 if fitted_this_block else 0,
                   "old_probe": metrics(old_y, fit.predict(probe_x), old_base, detail=False)}
            result.append(row)
        for method, fit in ablations.items():
            scores[method] = fit.predict(x)
            result.append({"method": method, "generation": int(generation + 1), "phase": phase,
                           "metrics": metrics(y, scores[method], baseline, detail=False),
                           "train_seconds": fit.elapsed,
                           "n_train_games": fit.n // 2,
                           "against_no_new": None if method.endswith("no-new") else paired(
                               y, scores[method], scores["C2-ablation-no-new"],
                               data.group[test], data.generation[test], args)})
        if phase == "test":
            test_indices.append(test)
            for method, p in scores.items():
                test_predictions[method].append(p)
        print(f"online generation {generation + 1} n={len(y)}", flush=True)
        before.append(generation)
        if generation == ordered[-1]:
            continue
        that_seed = args.seed + int(generation) + 1
        frozen_state = copy.deepcopy(states["C2"][1])
        limited_state = copy.deepcopy(states["C2"][1])
        for method in methods[1:]:
            previous = states[method][1] if method[:2] in {"C2", "C4", "C5"} else None
            states[method] = update(method[:2], before, generation, previous, that_seed,
                                    cap=method.endswith("1024"))
        limited, _ = update("C2", before, generation, limited_state, that_seed, cap=True)
        ablations = {"C2-ablation-no-new": Fit("mlp", frozen_state[0]),
                     "C2-ablation-1024": limited, "C2-ablation-full": states["C2"][0]}
    if test_indices:
        idx = np.concatenate(test_indices)
        completed = {key: np.concatenate(value) for key, value in test_predictions.items()
                     if len(value) == len(test_indices)}
        y = data.y[idx]
        base = reference_mse(y, np.broadcast_to(constant, (len(y), 3)))
        pairs = [(key, "C0") for key in methods[1:]]
        pairs.extend((("C5", "C4"), ("C4", "C2"), ("C2", "C1"), ("C4", "C3"),
                      ("C2-1024", "C2")))
        if "C2-ablation-no-new" in completed:
            pairs.extend((key, "C2-ablation-no-new")
                         for key in ("C2-ablation-1024", "C2-ablation-full") if key in completed)
        if "C2-ablation-1024" in completed and "C2-ablation-full" in completed:
            pairs.append(("C2-ablation-1024", "C2-ablation-full"))
        write_json(args.output / "online-test-summary.json", {
            "metrics": {key: metrics(y, p, base) for key, p in completed.items()},
            "paired": {f"{key}_minus_{reference}": paired(
                y, completed[key], completed[reference], data.group[idx], data.generation[idx], args)
                for key, reference in pairs},
        })
    return result


def write_json(path, value):
    def as_builtin(item):
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"unexpected report type {type(item)}")

    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False,
                                    default=as_builtin) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_models(path, features, models, specs, selected, args):
    import torch

    model_dir = path / "models"
    model_dir.mkdir(exist_ok=True)
    records = {}
    for kind, key in selected.items():
        model = models[key]
        feature = specs[key][1] if key in specs else "F0"
        if kind == "mlp":
            file = model_dir / f"{key}.pt"
            torch.save(model.payload.state_dict(), file)
        elif kind == "lightgbm":
            file = model_dir / f"{key}.txt"
            model.payload.save_model(file, num_iteration=model.steps)
        else:
            file = model_dir / f"{key}.npz"
            if kind == "logistic":
                np.savez(file, weights=model.payload[0], bias=model.payload[1])
            else:
                np.savez(file, probabilities=model.payload)
        records[kind] = {"key": key, "feature": feature, "file": file.name, "bytes": file.stat().st_size,
                         "parameters": model.parameters, "steps": model.steps, "n": model.n,
                         "train_seconds": model.elapsed, "threads": args.threads}
    write_json(model_dir / "manifest.json", {"features": features.keys, "models": records})


def load_fit(kind, record, model_dir, width, device, threads):
    file = model_dir / record["file"]
    if kind == "mlp":
        import torch

        payload = new_mlp(width, 0)
        payload.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        payload.to(device)
    elif kind == "lightgbm":
        import lightgbm as lgb

        payload = lgb.Booster(model_file=str(file))
    else:
        with np.load(file) as source:
            payload = ((source["weights"], source["bias"]) if kind == "logistic"
                       else source["probabilities"])
    return Fit(kind, payload, steps=record["steps"], n=record["n"], threads=threads)


def timed(function, repeats):
    for _ in range(5):
        function()
    times = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        function()
        times.append((time.perf_counter_ns() - start) / 1e3)
    return {"median_us": float(np.median(times)), "p95_us": float(np.percentile(times, 95)),
            "repeats": repeats}


def count_batch(kind, size, features, feature, ids):
    if kind == "constant":
        return sparse.csr_matrix((size, 0))
    return features.make(feature, ids)


def predict_batch(model, make_features, device):
    return model.predict(make_features(), device=device)


def rss_stats():
    stats = {"peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}
    try:
        for line in Path("/proc/self/smaps_rollup").read_text(encoding="utf-8").splitlines():
            name, _, data = line.partition(":")
            if name in ("Rss", "Pss", "Private_Dirty", "Private_Clean"):
                stats[name.lower() + "_bytes"] = int(data.split()[0]) * 1024
    except OSError:
        pass
    return stats


def benchmark(data, test, args, device):
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        return {"device": "cuda", "available": False}
    model_dir = args.output / "models"
    saved = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    features = Features(data, [])
    features.keys = tuple(saved["features"])
    features.columns = {key: col for col, key in enumerate(features.keys)}
    result = {
        "device": device, "available": True, "threads": args.threads,
        "events": "resident model; total includes count features and CPU transfer of probabilities",
        "dataset_bytes": args.games.stat().st_size, "models": {},
        "memory_units": "bytes", "memory_initial": rss_stats(),
    }
    if device == "cuda":
        result["device_name"] = torch.cuda.get_device_name(0)
    else:
        with Path("/proc/cpuinfo").open(encoding="utf-8") as source:
            result["device_name"] = next((row.split(":", 1)[1].strip() for row in source
                                          if row.startswith("model name")), None)
    for kind, record in saved["models"].items():
        if device == "cuda" and kind != "mlp":
            result["models"][kind] = {"status": "no CUDA prediction path for this implementation"}
            continue
        feature = record["feature"]
        model = load_fit(kind, record, model_dir, features.make(feature, test[:1]).shape[1],
                         device, args.threads)
        entry = dict(record, batch={})
        for size in (1, 256, 1024):
            if size > len(test):
                continue
            ids = np.random.default_rng(args.seed).choice(test, size=size, replace=False)

            make_features = partial(count_batch, kind, size, features, feature, ids)
            x = make_features()
            repeats = args.benchmark_repeats
            gpu_memory = None
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                allocated = torch.cuda.memory_allocated()
                reserved = torch.cuda.memory_reserved()
            gen = timed(make_features, repeats)
            infer = timed(partial(model.predict, x, device=device), repeats)
            total = timed(partial(predict_batch, model, make_features, device), repeats)
            if device == "cuda":
                gpu_memory = {"resident_allocated": allocated, "resident_reserved": reserved,
                              "peak_allocated": torch.cuda.max_memory_allocated(),
                              "peak_reserved": torch.cuda.max_memory_reserved()}
            entry["batch"][str(size)] = {"feature": gen, "predict": infer, "total": total,
                                         "gpu_memory": gpu_memory}
        result["models"][kind] = entry
    result["memory_final"] = rss_stats()
    return result


def main(argv=None):
    from importlib.metadata import version

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=Path, default=Path("runs/initial-hand-v9/games.jsonl.gz"))
    parser.add_argument("--output", type=Path, default=Path("runs/initial-hand-v9/results"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--online-epochs", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=160)
    parser.add_argument("--alpha", type=float, default=0.001)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--benchmark-repeats", type=int, default=100)
    parser.add_argument("--benchmark-device", choices=("cpu", "cuda"))
    args = parser.parse_args(argv)

    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    data = read_games(args.games)
    read_seconds = time.perf_counter() - started
    splits = fixed_split(data)
    if args.benchmark_device is not None:
        test = splits[-1]
        results = benchmark(data, test[data.dataset[test] == "D1"], args, args.benchmark_device)
        write_json(args.output / f"benchmark-{args.benchmark_device}.json", results)
        print(json.dumps({"available": results["available"], "device": args.benchmark_device}), flush=True)
        return 0
    if not len(splits[-1]):
        raise ValueError("no verified games from a seed-disjoint test interval")

    result: dict[str, Any] = {
        "parameters": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "runtime": {"python": sys.version.split()[0], "platform": sys.platform,
                    "cpu_affinity": len(os.sched_getaffinity(0)),
                    **{package: version(package) for package in ("numpy", "scipy", "torch", "lightgbm")}},
        "classes": CLASSES, "game_count": len(data.y),
        "online_protocol": {"warmup_generations": ONLINE_WARMUP_GENERATIONS,
                            "replay_window_generations": REPLAY_GENERATIONS,
                            "replay_decay": REPLAY_DECAY, "fine_tuning_epochs": 2,
                            "incremental_target_games": 1024},
        "input_read_validate_seconds": read_seconds,
        "split_games": dict(zip(("train", "validation", "test"), (len(i) for i in splits), strict=True)),
        "cross_partition_games_excluded": len(data.y) - sum(map(len, splits)),
        "online_reused_seed_in_later_generation_excluded": int(
            (data.dataset == "D1").sum()
            - len(within_generation(data, np.flatnonzero(data.dataset == "D1")))),
    }
    print(json.dumps(result["split_games"]), flush=True)
    result["fixed"], used = fixed_models(data, splits, args)
    write_json(args.output / "study.json", result)
    if "D1" in used:
        result["period"], result["learning_curve"] = history_suites(data, used["D1"], args)
        write_json(args.output / "study.json", result)
        result["online"] = online_suite(data, args)
        write_json(args.output / "study.json", result)
        result["benchmarks"] = benchmark(data, used["D1"][2], args, "cpu")
        write_json(args.output / "benchmark-cpu.json", result["benchmarks"])
    result["wall_seconds"] = time.perf_counter() - started
    result["process_memory"] = rss_stats()
    write_json(args.output / "study.json", result)
    print(f"completed in {result['wall_seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
