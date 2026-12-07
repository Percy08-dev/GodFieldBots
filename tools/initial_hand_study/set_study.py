"""Select and assess per-card architectures on the verified offline v9 D1 archive."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from tools.initial_hand_study import study as baseline
from tools.initial_hand_study.card_matrix import encode_hands, load_catalog, make_static, make_table
from tools.initial_hand_study.matrix_fitting import MatrixGames
from tools.initial_hand_study.matrix_study import ARCHIVE_SHA256, sha_file
from tools.initial_hand_study.set_fitting import (
    ALPHAS,
    PROFILES,
    CardDesign,
    selection_key,
    train_logistic,
    train_neural,
)

ORIGINAL = Path("runs/initial-hand-v9")
MATRIX = Path("runs/initial-hand-matrix-v9")
OUTPUT = Path("runs/initial-hand-architecture-v9")
STATIC = "Matrix-Static"
FEATURES = {STATIC: "static", "Matrix-ID": "id", "Matrix-Full": "full"}
MODELS = {
    "shared-flat": "shared_flatten",
    "deepsets": "deep_sets",
    "pairwise": "pair_both",
    "residual": "residual_pairwise",
}
ABLATIONS = {"pair-within": "pair_within", "pair-cross": "pair_cross"}
LEARNING_SIZES = (1024, 4096, 8192, 16384, 32768)


def load_archive(path):
    if sha_file(path) != ARCHIVE_SHA256:
        raise ValueError("unexpected verified v9 game archive")
    data = baseline.read_games(path)
    splits = baseline.select_rows(baseline.fixed_split(data), data.dataset == "D1")
    if tuple(map(len, splits)) != (54546, 6464, 6464):
        raise ValueError("unexpected D1 archive split population")
    for i, left in enumerate(splits):
        if any(np.intersect1d(data.group[left], data.group[right]).size for right in splits[i + 1:]):
            raise ValueError("a seed group crosses the frozen split")
    if not np.all(data.learner[np.concatenate(splits)] == 1):
        raise ValueError("this v9 archive must evaluate D1 from the P1 perspective")
    return data, splits


class Inputs:
    def __init__(self, data, splits, catalog, args):
        self.data, self.args, self.catalog = data, args, catalog
        self.static = make_static(catalog)
        d1 = np.concatenate(splits)
        self.raw = encode_hands([data.hands[game] for game in d1], self.static.index)
        self.world = MatrixGames(data, d1, self.raw, args.device)

    def design(self, vocab, feature):
        table = make_table(self.catalog, vocab, feature, static=self.static)
        if table.ids != self.static.ids:
            raise ValueError("feature table changed the catalog order")
        return CardDesign(self.world, table)


def variant(inputs, fold, feature, kind, profile, seed):
    train, valid, logistic = fold
    design = inputs.design(logistic.features.keys, feature)
    model = train_neural(
        design, train, valid, inputs.args, kind=kind, profile=profile, seed=seed,
        logistic=logistic if kind == "residual_pairwise" else None,
    )
    return model, design, feature


def fit_info(fitted):
    fit, _, feature = fitted
    return {"spec": asdict(fit.spec), "feature": feature, "profile": fit.profile,
            "seed": fit.seed, "epoch": fit.epoch, "steps": fit.steps, "validation": fit.validation,
            "history": fit.history, "seconds": fit.seconds, "time_to_best_epoch": fit.time_to_best_epoch,
            "memory": fit.memory, "parameters": sum(parameter.numel() for parameter in fit.model.parameters()),
            "zero_validation_logit_parity_max": fit.zero_parity_max,
            "best_positive_epoch": fit.positive_epoch}


def describe_fit(name, fitted):
    fit, _, feature = fitted
    print(f"{name} {feature} {fit.profile} seed={fit.seed} epoch={fit.epoch} "
          f"validation_log_loss={fit.validation['log_loss']:.6f} "
          f"validation_reward_mse={fit.validation['reward_mse']:.6f} time={fit.seconds:.2f}s", flush=True)


def rank_fit(fitted):
    return selection_key(fitted[0].validation)


def screen(inputs, train, valid):
    args = inputs.args
    logistic = train_logistic(inputs.data, train, valid, args)
    best_logistic = next(row for row in logistic.trials if row["alpha"] == logistic.alpha)
    print(f"count-logistic selected alpha={logistic.alpha} "
          f"validation_log_loss={best_logistic['validation']['log_loss']:.6f}", flush=True)
    fold = train, valid, logistic
    runs, fits = {"logistic-tuned": logistic.trials}, {}
    for name, kind in MODELS.items():
        candidates = []
        for profile in PROFILES:
            fitted = variant(inputs, fold, STATIC, kind, profile, args.seed)
            describe_fit(name, fitted)
            candidates.append(fitted)
        fits[name] = min(candidates, key=rank_fit)
        runs[name] = [fit_info(fitted) for fitted in candidates]
        baseline.write_json(args.output / "set-validation-screen.json", runs)
    print("B–E Validation complete; running one predeclared compact attention comparison", flush=True)
    fits["attention"] = variant(inputs, fold, STATIC, "set_transformer", "compact", args.seed)
    describe_fit("attention", fits["attention"])
    runs["attention"] = [fit_info(fits["attention"])]

    same_profile = fits["pairwise"][0].profile
    for name, kind in ABLATIONS.items():
        fits[name] = variant(inputs, fold, STATIC, kind, same_profile, args.seed)
        describe_fit(name, fits[name])
        runs[name] = [fit_info(fits[name])]
    if fits["deepsets"][0].profile != same_profile:
        name = "deepsets-paired-profile"
        fits[name] = variant(inputs, fold, STATIC, "deep_sets", same_profile, args.seed)
        describe_fit(name, fits[name])
        runs[name] = [fit_info(fits[name])]

    focused = sorted([*MODELS, "attention"], key=lambda key: rank_fit(fits[key]))[:2]
    for name in focused:
        old, _, _ = fits[name]
        for feature in ("Matrix-ID", "Matrix-Full"):
            key = f"{name}-{FEATURES[feature]}"
            fits[key] = variant(inputs, fold, feature, old.spec.kind, old.profile, args.seed)
            describe_fit(key, fits[key])
            runs[key] = [fit_info(fits[key])]
    baseline.write_json(args.output / "set-validation-screen.json", runs)

    eligible = [*MODELS, "attention", *(f"{name}-{arm}" for name in focused for arm in ("id", "full"))]
    selected = min(eligible, key=lambda key: rank_fit(fits[key]))
    alternate = min((name for name in eligible if fits[name][0].spec.kind != fits[selected][0].spec.kind),
                    key=lambda key: rank_fit(fits[key]))
    repeated = {name: {args.seed: fits[name]} for name in (selected, alternate)}
    for name, values in repeated.items():
        old, _, feature = fits[name]
        for seed in (args.seed + 12, args.seed + 24):
            values[seed] = variant(inputs, fold, feature, old.spec.kind, old.profile, seed)
            describe_fit(name, values[seed])
    return logistic, runs, fits, selected, repeated


def sample_orders(data, train, seed):
    strata = np.array([f"{g}/{role}" for g, role in zip(data.generation, data.role, strict=True)])
    return {s: baseline.nested_order(train, data.group, strata, seed=s) for s in (seed, seed + 12, seed + 24)}


def fit_curves(inputs, train, valid, logistic, fits, selected):
    args = inputs.args
    data = inputs.data
    orders = sample_orders(data, train, args.seed)
    # Give learning curves to the winner, the set-only reference, and a pair interaction.
    keys = tuple(dict.fromkeys((selected, "deepsets", "pairwise")))
    curves = [("logistic-tuned", len(train), args.seed, logistic, None)]
    curves.extend((name, len(train), args.seed, logistic, fits[name]) for name in keys)
    for size in LEARNING_SIZES:
        for seed in (orders if size <= 4096 else (args.seed,)):
            sample = baseline.cap_order(orders[seed], data.group, size)
            if len(sample) != size:
                raise ValueError(f"{size} games would cut an archived seed group")
            fitted_logistic = train_logistic(data, sample, valid, args)
            print(f"learning count-logistic games={size} sample_seed={seed} alpha={fitted_logistic.alpha}", flush=True)
            curves.append(("logistic-tuned", size, seed, fitted_logistic, None))
            for name in keys:
                old, _, feature = fits[name]
                fitted = variant(inputs, (sample, valid, fitted_logistic), feature,
                                 old.spec.kind, old.profile, args.seed)
                describe_fit(f"learning {name} games={size} sample_seed={seed}", fitted)
                curves.append((name, size, seed, fitted_logistic, fitted))
    return curves


def small_data_controls(inputs, train, valid, logistic, fits, selected, curves):
    args = inputs.args
    orders = sample_orders(inputs.data, train, args.seed)
    controls = {
        "residual": fits["residual"],
        "shared-flat": fits["shared-flat"],
    }
    if "deepsets-id" in fits:
        controls["deepsets-id"] = fits["deepsets-id"]
    controls.pop(selected, None)
    added = []
    for key, full in controls.items():
        old, _, feature = full
        added.append((key, len(train), args.seed, logistic, full))
        for arm, n, seed, fold_logistic, _ in curves:
            if arm != "logistic-tuned" or n not in (1024, 4096):
                continue
            sample = baseline.cap_order(orders[seed], inputs.data.group, n)
            fit = variant(inputs, (sample, valid, fold_logistic), feature,
                          old.spec.kind, old.profile, args.seed)
            describe_fit(f"small-data control {key} games={n} sample_seed={seed}", fit)
            added.append((key, n, seed, fold_logistic, fit))
    return added


def temporal_split(data, idx, end_train, end_eval):
    earlier = idx[data.update[idx] <= end_train]
    later = idx[(data.update[idx] > end_train) & (data.update[idx] <= end_eval)]
    later = later[~np.isin(data.group[later], data.group[earlier])]
    return earlier, later


def temporal_checks(inputs, train, selected_fit):
    data = inputs.data
    args = inputs.args
    old, _, feature = selected_fit
    result = []
    for cutoff, validation_end, evaluation_end in ((350, 400, 500), (600, 650, 750)):
        inner_train, inner_validation = temporal_split(data, train, cutoff, validation_end)
        _, evaluation = temporal_split(data, train, validation_end, evaluation_end)
        logistic = train_logistic(data, inner_train, inner_validation, args)
        model = variant(inputs, (inner_train, inner_validation, logistic), feature,
                        old.spec.kind, old.profile, args.seed)
        describe_fit(f"train-only chronology through update {cutoff}", model)
        result.append({
            "training_updates": [1, cutoff], "validation_updates": [cutoff + 1, validation_end],
            "evaluation_updates": [validation_end + 1, evaluation_end], "logistic": logistic,
            "neural": model, "indices": evaluation, "training_games": len(inner_train),
            "validation_games": len(inner_validation),
        })
    return result


def best_positive(fitted):
    fit, design, feature = fitted
    if fit.epoch or fit.positive_state is None:
        return None
    from tools.initial_hand_study.set_models import make_model

    model = make_model(fit.spec).to(design.world.device)
    model.load_state_dict(fit.positive_state)
    record = fit.history[fit.positive_epoch]
    return replace(fit, model=model, epoch=fit.positive_epoch, steps=record["steps"],
                   validation=record["validation"], time_to_best_epoch=record["seconds"]), design, feature


def save_checkpoints(args, fits, logistic, selected):
    directory = args.output / "models"
    directory.mkdir(exist_ok=True)
    file = directory / "logistic-tuned.npz"
    weights, bias = logistic.fit.payload
    np.savez(file, weights=weights, bias=bias)
    logit_record = {"file": file.name, "vocabulary": list(logistic.features.keys),
                    "sha256": sha_file(file), "bytes": file.stat().st_size, "alpha": logistic.alpha,
                    "parameters": int(weights.size + bias.size),
                    "steps": logistic.fit.steps, "seconds": logistic.fit.elapsed}
    models = {}
    for name, fitted in fits.items():
        fit, design, feature = fitted
        file = directory / f"{name}.pt"
        torch.save({key: value.detach().cpu() for key, value in fit.model.state_dict().items()}, file)
        vocab = [name.removeprefix("id:") for name in design.table.columns if name.startswith("id:")]
        models[name] = {"file": file.name, "bytes": file.stat().st_size, "sha256": sha_file(file),
                        "vocabulary": vocab, "feature": feature,
                        "base": "logistic-tuned" if fit.spec.kind == "residual_pairwise" else None,
                        **fit_info(fitted)}
    manifest = {"selected": selected, "archive_sha256": ARCHIVE_SHA256, "catalog_sha256": sha_file(args.catalog),
                "logistic": logit_record, "models": models}
    baseline.write_json(directory / "manifest.json", manifest)
    return manifest


def residual_summary(predicted, base):
    delta = predicted - base
    centered = delta - delta.mean(axis=1, keepdims=True)
    return {"rms": float(np.sqrt(np.square(delta).mean())),
            "centered_rms": float(np.sqrt(np.square(centered).mean())),
            "max_abs": float(np.abs(delta).max()),
            "max_abs_centered": float(np.abs(centered).max()),
            "p95_largest_class_delta": float(np.quantile(np.abs(centered).max(axis=1), .95))}


def screen_record(logistic, screen_rows, fits, selected, repeated, curves, chronology, args):
    return {
        "selection_rule": "minimum Validation multiclass Log Loss, exact ties use reward MSE",
        "selected": selected, "logistic_alpha": logistic.alpha, "screen": screen_rows,
        "fixed": {key: fit_info(value) for key, value in fits.items()},
        "seed_repeats": {key: {seed: fit_info(fitted) for seed, fitted in values.items()}
                         for key, values in repeated.items()},
        "learning_curve": [{"arm": key, "games": n, "seed": seed, "alpha": fold_logistic.alpha,
                            "fit": fit_info(fitted) if fitted is not None else fold_logistic.trials}
                           for key, n, seed, fold_logistic, fitted in curves],
        "temporal": [{**{k: v for k, v in row.items() if k not in ("neural", "logistic", "indices")},
                      "logistic_alpha": row["logistic"].alpha, "fit": fit_info(row["neural"])}
                     for row in chronology],
        "legacy": {"a1537cb": str(args.baseline), "0083ee5": str(args.matrix)},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=Path, default=ORIGINAL / "games.jsonl.gz")
    parser.add_argument("--baseline", type=Path, default=ORIGINAL / "results")
    parser.add_argument("--matrix", type=Path, default=MATRIX)
    parser.add_argument("--catalog", type=Path, default=MATRIX / "public-ja-v4.json")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--stage", choices=("screen", "full", "small-controls"), default="full")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    started = perf_counter()
    data, splits = load_archive(args.games)
    train, valid, test = splits
    inputs = Inputs(data, splits, load_catalog(args.catalog), args)
    if args.stage == "small-controls":
        from tools.initial_hand_study.set_eval import supplement_small_data

        supplement_small_data(inputs, splits)
        return
    logistic, screen_rows, fits, selected, repeated = screen(inputs, train, valid)
    learned = best_positive(fits["residual"])
    if learned is not None:
        fits["residual-positive"] = learned
    if args.stage == "screen":
        baseline.write_json(args.output / "screen-selection.json",
                            screen_record(logistic, screen_rows, fits, selected, repeated, [], [], args))
        return

    curves = fit_curves(inputs, train, valid, logistic, fits, selected)
    curves.extend(small_data_controls(inputs, train, valid, logistic, fits, selected, curves))
    chronology = temporal_checks(inputs, train, fits[selected])
    checkpoint = save_checkpoints(args, fits, logistic, selected)
    seal = args.output / "set-selection.json"
    baseline.write_json(seal, screen_record(logistic, screen_rows, fits, selected, repeated,
                                           curves, chronology, args))
    print(f"Selection frozen before opening old Test forecasts: {seal}", flush=True)
    settings = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "logistic_grid": ALPHAS, "profiles": {name: asdict(p) for name, p in PROFILES.items()},
                "torch_version": torch.__version__, "numpy_version": np.__version__}
    result = {"dataset": {"split": dict(zip(("train", "validation", "test"), map(len, splits), strict=True)),
                          "prior_test_reused": True, "seed_clusters": len(np.unique(data.group[test])),
                          "archive_sha256": ARCHIVE_SHA256, "catalog_sha256": checkpoint["catalog_sha256"]},
              "settings": settings, "selection": {"selected": selected, "logistic_alpha": logistic.alpha,
                                                   "sha256": sha_file(seal)},
              "screen": screen_rows, "models": checkpoint["models"], "logistic": checkpoint["logistic"]}
    from tools.initial_hand_study import set_eval

    set_eval.evaluate(result, inputs, splits, logistic, fits, selected, repeated, curves, chronology)
    result["elapsed"] = perf_counter() - started
    result["memory"] = baseline.rss_stats()
    baseline.write_json(args.output / "set-study.json", result)


if __name__ == "__main__":
    main()
