"""Decision and game-level comparisons for frozen D1 forecasts."""

from __future__ import annotations

import numpy as np

from tools.initial_hand_study import study as prior


def reward_metrics(reward, prediction, games):
    finite = np.isfinite(prediction)
    reward = reward[finite].astype(np.float64)
    prediction = prediction[finite]
    games = games[finite]
    residual = reward - prediction
    if not len(reward):
        return {"n_decisions": 0, "n_games": 0}
    squared = residual**2
    unique, inverse, n = np.unique(games, return_inverse=True, return_counts=True)
    variance = float(reward.var())
    residual_variance = float(residual.var())
    reduction = 1 - residual_variance / variance if variance else None
    return {"n_decisions": len(reward), "n_games": len(unique),
            "class_counts": dict(zip(prior.CLASSES, prior.counts(reward.astype(np.intp) + 1).tolist(), strict=True)),
            "reward_mean": float(reward.mean()), "reward_variance": variance,
            "reward_mse": float(squared.mean()),
            "game_balanced_mse": float((np.bincount(inverse, weights=squared) / n).mean()),
            "residual_mean": float(residual.mean()), "residual_variance": residual_variance,
            "variance_reduction": reduction, "explained_variance": reduction}


def probability_metrics(reward, p, *, detailed):
    labels = reward.astype(np.intp) + 1
    stats = {"log_loss": float(prior.loss_rows(labels, p).mean()),
             "brier": float(prior.brier_rows(labels, p).mean()),
             "accuracy": float((p.argmax(1) == labels).mean())}
    if detailed:
        curves = prior.calibration(labels, p)
        ece = {k: sum(b["n"] * abs(b["predicted"] - b["observed"]) for b in rows if b["n"]) / len(p)
               for k, rows in curves.items()}
        stats.update(calibration=curves, ece_top_label=ece["top_label"],
                     ece_macro_class=float(np.mean([ece[name] for name in prior.CLASSES])))
    return stats


def value(probability_or_value):
    return prior.reward_prediction(probability_or_value) if probability_or_value.ndim == 2 else probability_or_value


def paired_values(reward, prediction, reference, clusters, generation, *, bootstrap, seed):
    """Pair decisions and resample their whole groups, with decision weighting."""
    paired = np.isfinite(prediction) & np.isfinite(reference)
    reward = reward[paired].astype(np.float64)
    current = reward - prediction[paired]
    base = reward - reference[paired]
    clusters, generation = clusters[paired], generation[paired]
    if not len(reward):
        return {"n_decisions": 0, "n_clusters": 0}
    moments = np.column_stack((reward, reward**2, current, current**2, base, base**2))
    n_clusters = len(np.unique(clusters))
    sampling = (prior.bootstrap_samples(moments, clusters, generation, replicates=bootstrap, seed=seed)
                if n_clusters > 1 else None)

    def differences(x):
        yr, yr2, r, r2, b, b2 = np.moveaxis(x, -1, 0)
        vy, vr, vb = yr2 - yr**2, r2 - r**2, b2 - b**2
        return {
            "reward_mse_delta": r2 - b2, "residual_mean_delta": r - b, "residual_variance_delta": vr - vb,
            "mse_reduction_vs_reference": np.divide(b2 - r2, b2, out=np.full_like(r2, np.nan), where=b2 > 0),
            "variance_reduction_vs_reference": np.divide(vb - vr, vb, out=np.full_like(vr, np.nan), where=vb > 0),
            "explained_variance_delta": np.divide(vb - vr, vy, out=np.full_like(vr, np.nan), where=vy > 0),
        }

    observed = differences(moments.mean(0))
    sampled = differences(sampling) if sampling is not None else {}
    result = {}
    for name, v in observed.items():
        if np.isfinite(v):
            dist = sampled.get(name)
            result[name] = {"estimate": float(v),
                            "ci95": prior.interval(dist) if dist is not None and np.isfinite(dist).all() else None}
    return {"n_decisions": len(reward), "n_clusters": n_clusters, **result}


def prior_predictions(games, game_idx, actors, source):
    """Index previously saved same-game P1 and P2 values by exact source ordinal."""
    with np.load(source, allow_pickle=False) as archived:
        index = archived["index"]
        expected = prior.select_rows(prior.fixed_split(games), games.dataset == "D1")[2]
        for key, check in {"index": expected, "y": games.y[expected], "group": games.group[expected],
                           "generation": games.generation[expected] + 1}.items():
            np.testing.assert_array_equal(archived[key], check, err_msg=f"previous Test {key}")
        lookup = np.full(len(games.y), -1, dtype=np.int32)
        lookup[index] = np.arange(len(index))
        loc = lookup[game_idx]
        if (loc < 0).any():
            raise ValueError("a Test decision has no previous same-game initial forecast")
        return np.where(actors[:, None] == 1, archived["count-logistic"][loc],
                        archived["swapped_count-logistic"][loc]).astype(np.float32)


def turn_index(turn):
    """1–5, 6–10, …, 150 onward, disjoint throughout."""
    return np.searchsorted([5, 10, 20, 30, 50, 100, 149], turn, side="left")


def constant_probabilities(rows, train, target):
    classes = rows["reward"].astype(np.intp) + 1
    freq = prior.counts(classes[train])
    constant = freq / freq.sum()
    turns = turn_index(rows["turn"])
    choices = rows["choice"].astype(np.intp)
    width = int(choices[train].max()) + 1
    fit = np.bincount(turns[train] * width * 3 + choices[train] * 3 + classes[train],
                      minlength=8 * width * 3).reshape(8, width, 3)
    # A rare/absent train cell falls back smoothly to the overall train rate.
    priors = (fit + constant * 3) / (fit.sum(2, keepdims=True) + 3)
    p = np.tile(constant, (len(target), 1))
    seen = choices[target] < width
    p[seen] = priors[turns[target[seen]], choices[target[seen]]]
    return {"constant": np.tile(constant, (len(target), 1)), "turn-choice-prior": p}


def cohort_masks(rows, indices, public_columns):
    turn, revision = rows["turn"][indices], rows["revision"][indices]
    index = turn_index(turn)
    turn_names = ("1-5", "6-10", "11-20", "21-30", "31-50", "51-100", "101-149", "150+")
    masks = {"initial": revision == 0, **{name: index == i for i, name in enumerate(turn_names)}}
    choice = rows["choice"][indices]
    states = {name: choice == i for i, name in enumerate(
        ("turn_action", "defense", "buy_accept_reject", "additional_choice"))}
    states["refill_before_current"] = rows["refill"][indices]
    states["both_no_dream"] = ~rows["dream"][indices].any(1)
    states["at_least_one_dream"] = ~states["both_no_dream"]
    col = {name: i for i, name in enumerate(public_columns)}
    public = rows["public"][indices]
    if "own_hp" in col:
        own_hp = public[:, col["own_hp"]]
        states["own_hp_le_10"] = own_hp <= 10 / 40
        if "opp_hp" in col:
            opp_hp = public[:, col["opp_hp"]]
            visible = next((name for name in ("opp_hp_visible", "opp_hp_known", "opp_stats_visible")
                            if name in col), None)
            if visible is not None:
                states["visible_hp_gap_ge_15"] = ((np.abs(own_hp - opp_hp) >= 15 / 40)
                                                  & public[:, col[visible]].astype(bool))
    afflicted = [col[name] for name in col
                 if name.startswith(("own_", "opp_")) and (
                     name.endswith(("_dream", "_fog", "_flash", "_dark_cloud"))
                     or ("_disease_" in name and not name.endswith(("_none", "_visible")))
                 )]
    if afflicted:
        states["visible_status_effect"] = public[:, afflicted].astype(bool).any(1)
    return masks, states


def test_report(rows, test, games, predictions, selected, args, public_columns):
    reward = rows["reward"][test]
    game = rows["game"][test]
    values = {name: value(p) for name, p in predictions.items()}
    update, group, generation = games.update[game], games.group[game], games.generation[game]
    update_clusters = prior.linked_updates(update, group)
    comparisons = []
    for key in ("all_legal", "all_privileged", "ce_legal", "ce_privileged"):
        if (model := selected.get(key)) is not None:
            comparisons.append((model, "critic"))
    comparisons = list(dict.fromkeys(comparisons))
    for family in ("logistic", "count-mlp", "deep-sets"):
        for a, b in (("F3", "F2"), ("F4", "F2a"), ("F2", "F1"), ("F4", "F3")):
            new, old = f"{family}-{a}-ce", f"{family}-{b}-ce"
            if new in values and old in values:
                comparisons.append((new, old))
        for feature in ("F2a", "F4"):
            direct, probability = f"{family}-{feature}-mse", f"{family}-{feature}-ce"
            if direct in values and probability in values:
                comparisons.append((direct, probability))
    if selected.get("all_legal") is not None:
        comparisons.append((selected["all_legal"], "F0"))
    comparisons.extend((name, name.replace("-full-", "-")) for name in predictions
                       if name.startswith("deep-sets-full-"))
    # One family/configuration for information increments. Prefer selected
    # legal CE family to avoid estimating a feature effect from two algorithms.
    focus = selected["ce_legal"].split("-F", 1)[0]
    feature_models = {f: f"{focus}-{f}-ce" for f in ("F1", "F2", "F3", "F2a", "F4")}
    if feature_models["F1"] not in values:
        feature_models["F1"] = "count-mlp-F1-ce"

    def reduce(mask, names, *, detailed=False):
        result = {}
        for name in names:
            record = reward_metrics(reward[mask], values[name][mask], game[mask])
            if predictions[name].ndim == 2 and len(reward[mask]):
                record.update(probability_metrics(reward[mask], predictions[name][mask], detailed=detailed))
            result[name] = record
        return result

    def compare(mask, items, both):
        observations, strata = reward[mask], generation[mask]
        result = {}
        for new, old in items:
            groups = {"by_seed": group}
            if both:
                groups["by_update"] = update_clusters
            new_values, old_values = values[new][mask], values[old][mask]
            current = {unit: paired_values(observations, new_values, old_values, cluster[mask],
                                           strata, bootstrap=args.bootstrap, seed=args.seed)
                       for unit, cluster in groups.items()}
            result[f"{new}_minus_{old}"] = current
        return result

    all_rows = np.ones(len(test), dtype=bool)
    names = list(dict.fromkeys(("F0", "critic", "constant", "turn-choice-prior", *feature_models.values(),
                               *[k for k in selected.values() if k is not None])))
    cohort_pairs = list(dict.fromkeys([
        (feature_models["F3"], feature_models["F2"]), (feature_models["F4"], feature_models["F2a"]),
        (selected["all_legal"], "critic"), (selected["all_privileged"], "critic")]))
    turn, state = cohort_masks(rows, test, public_columns)
    return {"fixed": reduce(all_rows, predictions, detailed=True), "paired": compare(all_rows, comparisons, True),
            "turn_bands": {k: {"metrics": reduce(mask, names), "paired": compare(mask, cohort_pairs, True)}
                           for k, mask in turn.items()},
            "state_bands": {k: {"metrics": reduce(mask, names), "paired": compare(mask, cohort_pairs, False)}
                            for k, mask in state.items()},
            "feature_comparison_models": feature_models}
