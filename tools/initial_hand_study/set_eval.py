"""Old Test scoring for the previously locked offline architecture study."""

import json

import numpy as np
import torch

from tools.initial_hand_study import study as baseline
from tools.initial_hand_study.matrix_study import mean_tv, rare_cohort, sha_file
from tools.initial_hand_study.set_fitting import predict_logits, probabilities


def legacy_forecasts(args, data, test):
    metadata = {"index": test, "y": data.y[test], "group": data.group[test],
                "generation": data.generation[test] + 1}
    a = args.baseline / "predictions-D1.npz"
    b = args.matrix / "matrix-predictions-D1.npz"
    with np.load(a, allow_pickle=False) as old, np.load(b, allow_pickle=False) as matrix:
        for field, value in metadata.items():
            np.testing.assert_array_equal(old[field], value, err_msg=f"{a} {field}")
            np.testing.assert_array_equal(matrix[field], value, err_msg=f"{b} {field}")
        p = {kind: old[model] for kind, model in
             (("count-logistic", "logistic-F3"), ("count-mlp", "mlp-F3"), ("constant", "constant"))}
        for category, forecast in p.items():
            np.testing.assert_array_equal(forecast, matrix[category], err_msg=category)
        p.update({category: matrix[category] for category in ("matrix-static", "matrix-full", "matrix-full-random")})
        swapped = {key: matrix[f"swapped_{key}"] for key in p if f"swapped_{key}" in matrix}
    return p, swapped, {"count": sha_file(a), "matrix": sha_file(b)}


def neural_logits(fitted, logistic, idx, args, **kwargs):
    fit, design, _ = fitted
    return predict_logits(fit.model, design, idx, args,
                          logistic=logistic if fit.spec.kind == "residual_pairwise" else None,
                          **kwargs)


def neural_probability(fitted, logistic, idx, args, **kwargs):
    return probabilities(neural_logits(fitted, logistic, idx, args, **kwargs))


def order_test(fitted, logistic, idx, args, raw):
    fit, design, _ = fitted
    rng = torch.Generator(device=design.world.device).manual_seed(args.seed + 110)
    reordered = [neural_probability(fitted, logistic, idx, args, generator=rng) for _ in range(8)]
    results = mean_tv(np.tile(raw, (len(reordered), 1)), np.concatenate(reordered))
    results["permutations"] = len(reordered)
    results["expected_invariant"] = fit.spec.kind != "shared_flatten"
    results["absolute_probability_tolerance"] = 2e-5
    difference = np.abs(np.tile(raw, (len(reordered), 1)) - np.concatenate(reordered))
    results["max_absolute_probability_difference"] = float(difference.max())
    if results["expected_invariant"] and results["max_absolute_probability_difference"] > 2e-5:
        raise ValueError(f"{fit.spec.kind} exceeds permutation-invariance tolerance")
    return results


def fixed_metrics(data, test, p, swaps, args):
    y = data.y[test]
    groups, generations = data.group[test], data.generation[test]
    clusters = baseline.linked_updates(data.update[test], groups)
    base_mse = baseline.reference_mse(y, p["constant"])
    fixed = {}
    for key, values in p.items():
        fixed[key] = {
            "metrics": baseline.metrics(y, values, base_mse),
            "vs_logistic": baseline.paired(y, values, p["count-logistic"], groups, generations, args),
            "vs_tuned_logistic": baseline.paired(y, values, p["logistic-tuned"], groups, generations, args),
            "vs_logistic_update_cluster": baseline.paired(y, values, p["count-logistic"],
                                                         clusters, generations, args),
            "vs_tuned_logistic_update_cluster": baseline.paired(y, values, p["logistic-tuned"],
                                                               clusters, generations, args),
            "score_bins": baseline.score_bins(y, values, groups, generations, args),
            "swap": mean_tv(values, swaps[key][:, ::-1]) if key in swaps else None,
            "by_generation": {str(int(g + 1)): baseline.metrics(
                y[mask], values[mask], baseline.reference_mse(y[mask], p["constant"][mask]), detail=False
            ) for g in np.unique(generations) if (mask := generations == g).any()},
        }
    return fixed


def contrasts(data, test, p, matches, args):
    y, group, generation = data.y[test], data.group[test], data.generation[test]
    updates = baseline.linked_updates(data.update[test], group)
    return {f"{left}_minus_{right}": {
        "by_seed": baseline.paired(y, p[left], p[right], group, generation, args),
        "by_update": baseline.paired(y, p[left], p[right], updates, generation, args),
    } for left, right in dict.fromkeys(matches)}


def rare_metrics(inputs, splits, p, args):
    data = inputs.data
    train, _, test = splits
    info, rare = rare_cohort(inputs.raw[:len(train)], inputs.raw[-len(test):], inputs.static.ids)
    for category, mask in (("contains_rare", rare), ("no_rare", ~rare)):
        idx = test[mask]
        y = data.y[idx]
        base = baseline.reference_mse(y, p["constant"][mask])
        info[category] = {
            "games": len(idx), "seeds": len(np.unique(data.group[idx])),
            "metrics": {key: baseline.metrics(y, values[mask], base, detail=False) for key, values in p.items()},
            "vs_tuned_logistic": {key: baseline.paired(y, values[mask], p["logistic-tuned"][mask],
                                                      data.group[idx], data.generation[idx], args)
                                  for key, values in p.items()},
        }
    return info


def curve_metrics(inputs, test, curves, fixed, args):
    y = inputs.data.y[test]
    results = []
    base_mse = fixed["constant"]["metrics"]["reward_mse"]
    for arm, n, seed, logistic, fitted in curves:
        if n == 54546:
            row = fixed[arm]["metrics"]
        else:
            p = (neural_probability(fitted, logistic, test, args) if fitted is not None
                 else logistic.probabilities(test))
            row = baseline.metrics(y, p, base_mse, detail=False)
        if fitted is None:
            log = next(row for row in logistic.trials if row["alpha"] == logistic.alpha)
            validation, secs, epoch = log["validation"], logistic.fit.elapsed, None
        else:
            fit = fitted[0]
            validation, secs, epoch = fit.validation, fit.seconds, fit.epoch
        results.append({"arm": arm, "games": n, "seed": seed, "alpha": logistic.alpha,
                        "metrics": row, "validation": validation, "seconds": secs, "epoch": epoch})
    with (args.matrix / "matrix-learning-curve.json").open() as stream:
        legacy = json.load(stream)
    for row in legacy:
        if row["arm"] in ("count-mlp", "matrix-full", "count-logistic") and row["games"] in (
                1024, 4096, 8192, 16384, 32768, 54546):
            results.append({**row, "legacy": True})
    return results


def temporal_metrics(inputs, rows, args):
    data = inputs.data
    results = []
    for row in rows:
        test = row["indices"]
        logistic = row["logistic"]
        y = data.y[test]
        constant_guess = logistic.features.data.y[
            (data.dataset == "D1") & (data.update <= row["training_updates"][1])
        ]
        probabilities = np.repeat((baseline.counts(constant_guess) / len(constant_guess))[None], len(test), axis=0)
        base_mse = baseline.reference_mse(y, probabilities)
        p = logistic.probabilities(test)
        q = neural_probability(row["neural"], logistic, test, args)
        results.append({
            **{k: v for k, v in row.items() if k not in ("logistic", "neural", "indices")},
            "eval_games": len(test), "logistic_alpha": logistic.alpha,
            "selected_epoch": row["neural"][0].epoch,
            "tuned_logistic": baseline.metrics(y, p, base_mse, detail=False),
            "selected_architecture": baseline.metrics(y, q, base_mse, detail=False),
            "paired": baseline.paired(y, q, p, data.group[test], data.generation[test], args),
        })
    return results


def evaluate(result, inputs, splits, logistic, fits, selected, repeated, curves, chronology):
    """Bind the pre-Test selection to its saved executable weights before opening forecasts."""
    from tools.initial_hand_study.set_study import residual_summary

    args = inputs.args
    seal = args.output / "set-selection.json"
    selection = json.loads(seal.read_text())
    manifest_path = args.output / "models" / "manifest.json"
    selection["checkpoint_manifest_sha256"] = sha_file(manifest_path)
    baseline.write_json(seal, selection)
    result["selection"]["sha256"] = sha_file(seal)
    data = inputs.data
    _, _, test = splits
    p, swaps, sources = legacy_forecasts(args, data, test)
    result["dataset"]["prior_test_sha256"] = sources
    order, residual = {}, {}
    p["logistic-tuned"], swaps["logistic-tuned"] = logistic.probabilities(test), logistic.probabilities(test, True)
    base_logits = logistic.logits(test).astype(np.float32)
    for name, fitted in fits.items():
        logits = neural_logits(fitted, logistic, test, args)
        p[name] = probabilities(logits)
        swaps[name] = neural_probability(fitted, logistic, test, args, swapped=True)
        order[name] = order_test(fitted, logistic, test, args, p[name])
        fit = fitted[0]
        if fit.spec.kind == "residual_pairwise":
            residual[name] = residual_summary(logits.cpu().numpy(), base_logits)
            residual[name]["epoch"] = fit.epoch
            residual[name]["zero_validation_logit_parity_max"] = fit.zero_parity_max

    symmetry = f"{selected}-symmetry"
    p[symmetry] = (p[selected] + swaps[selected][:, ::-1]) / 2
    swaps[symmetry] = p[symmetry][:, ::-1]
    result["order"] = order
    result["residual"] = residual
    result["fixed"] = fixed_metrics(data, test, p, swaps, args)
    base = "deepsets-paired-profile" if "deepsets-paired-profile" in p else "deepsets"
    pairs = [("shared-flat", "matrix-static"), ("shared-flat", "matrix-full"),
             ("shared-flat", "matrix-full-random"), ("deepsets", "shared-flat"),
             ("pairwise", base), ("pair-within", base), ("pair-cross", base),
             ("pairwise", "pair-within"), ("pairwise", "pair-cross"), ("attention", "pairwise"),
             ("residual", "logistic-tuned"), (selected, "logistic-tuned"), (symmetry, selected)]
    if "residual-positive" in p:
        pairs.append(("residual-positive", "logistic-tuned"))
    for name in fits:
        if name.endswith("-full") and (id_name := name.removesuffix("-full") + "-id") in p:
            static_name = name.removesuffix("-full")
            pairs.extend(((name, static_name), (static_name, id_name), (name, id_name)))
    result["paired"] = contrasts(data, test, p, pairs, args)
    result["rare"] = rare_metrics(inputs, splits, p, args)
    base_mse = result["fixed"]["constant"]["metrics"]["reward_mse"]
    result["seed_repeats"] = {}
    repeated_probabilities = {}
    for name, candidates in repeated.items():
        result["seed_repeats"][name] = []
        for seed, fitted in candidates.items():
            values = p[name] if seed == args.seed else neural_probability(fitted, logistic, test, args)
            repeated_probabilities[f"{name}-seed-{seed}"] = values
            result["seed_repeats"][name].append({
                "seed": seed, "validation": fitted[0].validation, "epoch": fitted[0].epoch,
                "metrics": baseline.metrics(data.y[test], values, base_mse, detail=False),
                "vs_tuned_logistic": baseline.paired(data.y[test], values, p["logistic-tuned"],
                                                      data.group[test], data.generation[test], args),
            })
    result["learning_curve"] = curve_metrics(inputs, test, curves, result["fixed"], args)
    result["temporal"] = temporal_metrics(inputs, chronology, args)
    prior = json.loads((args.matrix / "matrix-study.json").read_text())
    matrix_raw = prior["fixed"]["matrix-full"]["metrics"]["log_loss"]
    result["previous_permutation_ensemble"] = {
        "log_loss": matrix_raw + prior["order"]["ensemble_vs_raw"]["log_loss_delta"]["estimate"],
        "forwards": prior["order"]["permutations"],
        "source": str(args.matrix / "matrix-study.json"),
    }
    _, rare = rare_cohort(inputs.raw[:len(splits[0])], inputs.raw[-len(test):], inputs.static.ids)
    np.savez_compressed(args.output / "set-predictions-D1.npz", index=test, y=data.y[test],
                        group=data.group[test], generation=data.generation[test] + 1, rare=rare,
                        **p, **repeated_probabilities,
                        **{f"swapped_{key}": value for key, value in swaps.items()})
    baseline.write_json(args.output / "set-learning-curve.json", result["learning_curve"])


def add_previous_static(data, test, args, result):
    """Add a same-feature legacy contrast when recovering a prior study output."""
    if "matrix-static" in result["fixed"]:
        return
    selection = args.output / "set-selection.json"
    if result["selection"]["sha256"] != sha_file(selection):
        raise ValueError("previous results differ from the frozen main selection")
    prior, swaps, source = legacy_forecasts(args, data, test)
    if result["dataset"]["prior_test_sha256"] != source:
        raise ValueError("archived Test probabilities changed")
    prediction_file = args.output / "set-predictions-D1.npz"
    with np.load(prediction_file, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["index"], test)
        contents = {key: archive[key] for key in archive.files}
    p = {key: prior[key] for key in ("constant", "count-logistic", "matrix-static")}
    p["logistic-tuned"] = contents["logistic-tuned"]
    result["fixed"]["matrix-static"] = fixed_metrics(data, test, p, swaps, args)["matrix-static"]
    p["shared-flat"] = contents["shared-flat"]
    result["paired"].update(contrasts(data, test, p, [("shared-flat", "matrix-static")], args))
    if "rare" not in contents:
        with np.load(args.matrix / "matrix-predictions-D1.npz", allow_pickle=False) as archive:
            contents["rare"] = archive["rare"]
    for key, mask in (("contains_rare", contents["rare"]), ("no_rare", ~contents["rare"])):
        idx = test[mask]
        y = data.y[idx]
        base_mse = baseline.reference_mse(y, p["constant"][mask])
        result["rare"][key]["metrics"]["matrix-static"] = baseline.metrics(
            y, p["matrix-static"][mask], base_mse, detail=False
        )
        result["rare"][key]["vs_tuned_logistic"]["matrix-static"] = baseline.paired(
            y, p["matrix-static"][mask], p["logistic-tuned"][mask],
            data.group[idx], data.generation[idx], args
        )
    pending = prediction_file.with_suffix(".pending.npz")
    np.savez_compressed(pending, **contents, **{
        "matrix-static": p["matrix-static"], "swapped_matrix-static": swaps["matrix-static"],
    })
    pending.replace(prediction_file)


def supplement_small_data(inputs, splits):
    """Recreate only the predeclared 1,024 and 4,096-game controls on a completed fit."""
    from tools.initial_hand_study.set_fitting import train_logistic
    from tools.initial_hand_study.set_study import describe_fit, fit_info, sample_orders, variant

    args = inputs.args
    data = inputs.data
    train, valid, test = splits
    selection_file = args.output / "set-selection.json"
    selection = json.loads(selection_file.read_text())
    selected = selection["selected"]
    if selection["checkpoint_manifest_sha256"] != sha_file(args.output / "models" / "manifest.json"):
        raise ValueError("checkpoint manifest changed after main selection")
    configs = {name: selection["fixed"][name] for name in ("residual", "shared-flat", "deepsets-id")
               if name in selection["fixed"] and name != selected}
    orders = sample_orders(data, train, args.seed)
    controls = []
    for games in (1024, 4096):
        for seed, order in orders.items():
            sample = baseline.cap_order(order, data.group, games)
            if len(sample) != games:
                raise ValueError(f"{games} games would cut an archived seed group")
            logistic = train_logistic(data, sample, valid, args)
            for name, config in configs.items():
                fitted = variant(inputs, (sample, valid, logistic), config["feature"], config["spec"]["kind"],
                                 config["profile"], args.seed)
                describe_fit(f"supplement {name} games={games} sample_seed={seed}", fitted)
                controls.append((name, games, seed, logistic, fitted))
    seal = args.output / "set-small-data-selection.json"
    baseline.write_json(seal, {
        "parent_selection_sha256": sha_file(selection_file),
        "conditions": [{"arm": n, "games": games, "seed": seed, "alpha": base.alpha, "fit": fit_info(fitted)}
                       for n, games, seed, base, fitted in controls],
    })
    print(f"Small-data control selection frozen: {seal}", flush=True)
    result_file = args.output / "set-study.json"
    result = json.loads(result_file.read_text())
    if result["selection"]["sha256"] != sha_file(selection_file):
        raise ValueError("previous results differ from the frozen main selection")
    add_previous_static(data, test, args, result)
    new_records = curve_metrics(inputs, test, controls, result["fixed"], args)
    new_records = [row for row in new_records if not row.get("legacy", False)]
    for name in configs:
        fit = selection["fixed"][name]
        new_records.append({"arm": name, "games": len(train), "seed": args.seed,
                            "alpha": selection["logistic_alpha"], "metrics": result["fixed"][name]["metrics"],
                            "validation": fit["validation"], "seconds": fit["seconds"], "epoch": fit["epoch"]})
    keys = {(row["arm"], row["games"], row["seed"]) for row in new_records}
    result["learning_curve"] = [row for row in result["learning_curve"]
                                if (row["arm"], row["games"], row["seed"]) not in keys] + new_records
    result["supplementary_small_data"] = {"selection_sha256": sha_file(seal), "fit_rows": len(controls)}
    baseline.write_json(args.output / "set-learning-curve.json", result["learning_curve"])
    baseline.write_json(result_file, result)
