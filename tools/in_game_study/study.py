"""Train and assess fair D1 in-game forecasts on verified same-revision shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from tools.in_game_study import eval as evaluate
from tools.in_game_study import fitting
from tools.initial_hand_study import study as prior
from tools.initial_hand_study.card_matrix import load_catalog, make_static
from tools.initial_hand_study.matrix_study import ARCHIVE_SHA256

RUN = Path("runs/in-game-v9")
GAMES = Path("runs/initial-hand-v9/games.jsonl.gz")
CATALOG = Path("runs/initial-hand-matrix-v9/public-ja-v4.json")
FORECASTS = Path("runs/initial-hand-matrix-v9/matrix-predictions-D1.npz")
META = ("game", "actor", "decision", "revision", "journal_decision", "turn", "choice", "reward",
        "refill", "refill_card", "critic")
KEYS = (*META, "public", "cards", "learned_public", "attack", "dream")
FAMILIES = ("logistic", "count-mlp", "deep-sets")
FEATURE_GRID = ("F1", "F2", "F3", "F2a", "F4")
STRENGTHS = (0.0001, 0.001)
TRANSFER_UPDATES = (901, 934, 967, 1000)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_rows(path, *, pilot, transfer=False):
    audit_path = path / "extraction-audit.json"
    audit = json.loads(audit_path.read_text())
    expected_schema = "v9-d2-d3-transfer-decisions-v1" if transfer else "v9-d1-decisions-v1"
    if audit["schema"] != expected_schema or audit["initial_sha256"] != ARCHIVE_SHA256:
        raise ValueError("extraction audit has an unexpected source or schema")
    if transfer and audit["attempted_games"] != audit["games"]:
        raise ValueError("transfer extraction receipt is incomplete")
    if not transfer and not pilot and not (audit["attempted_games"] == audit["games"] == 67474):
        raise ValueError("full D1 extraction receipt is incomplete")
    chunks = {name: [] for name in KEYS}
    reconciled = []
    files = sorted((path / "shards").glob("*.npz"))
    if pilot:
        files = [file for file in files if int(file.stem) <= 800]
    if not files:
        raise ValueError("no decision shards")
    if not pilot:
        expected_updates = TRANSFER_UPDATES if transfer else tuple(range(1, 1001))
        if tuple(int(f.stem) for f in files) != expected_updates:
            raise ValueError("decision shards miss expected updates")
    receipts = {row["update"]: row for row in audit["batches"]}
    if pilot:
        receipts = {update: row for update, row in receipts.items() if update <= 800}
    if set(receipts) != {int(f.stem) for f in files}:
        raise ValueError("decision shards disagree with the audit population")
    for file in files:
        receipt = receipts[int(file.stem)]
        if receipt["failures"] or file.stat().st_size != receipt["bytes"] or sha(file) != receipt["sha256"]:
            raise ValueError(f"unverified decision shard {file.name}")
        with np.load(file, allow_pickle=False) as loaded:
            if len(loaded["game"]) != receipt["rows"] or len(loaded["reconciled_games"]) != receipt["games"]:
                raise ValueError(f"decision shard {file.name} count disagrees with receipt")
            for key in KEYS:
                chunks[key].append(loaded[key])
            reconciled.append(loaded["reconciled_games"])
    rows = {key: np.concatenate(parts) for key, parts in chunks.items()}
    lengths = {len(array) for array in rows.values()}
    if lengths != {len(rows["game"])} or not len(rows["game"]):
        raise ValueError("inconsistent decision shard lengths")
    if (rows["cards"].dtype != np.uint16 or rows["learned_public"].dtype != np.uint16
            or rows["cards"].shape[1:] != (2, 18) or rows["learned_public"].shape[1:] != (18,)):
        raise ValueError("unexpected compact card schema")
    return rows, audit, sha(audit_path), np.concatenate(reconciled)


def split_rows(rows, games, reconciled, *, pilot):
    game = rows["game"]
    if game.min() < 0 or game.max() >= len(games.y) or not np.all(games.dataset[game] == "D1"):
        raise ValueError("a decision does not refer to an audited D1 game")
    actor = rows["actor"]
    if not np.all(np.isin(actor, (1, 2))):
        raise ValueError("invalid acting seat")
    reward = games.reward[game] * np.where(actor == 1, 1, -1)
    np.testing.assert_array_equal(rows["reward"], reward, err_msg="actor-perspective terminal reward")
    initial = rows["revision"] == 0
    np.testing.assert_array_equal(actor[initial], games.first[game[initial]], err_msg="initial acting seat")
    first = games.critic_first[game[initial]]
    comparable = np.isfinite(first) & np.isfinite(rows["critic"][initial])
    np.testing.assert_allclose(rows["critic"][initial][comparable], first[comparable], rtol=1e-6, atol=1e-7,
                               err_msg="revision-zero Critic parity with prior study")
    if pilot:
        observed = games.update[game]
        if observed.max() > 800 or len(np.unique(observed)) < 2:
            raise ValueError("pilot needs at least two updates entirely within the original Train")
        train, valid = (np.flatnonzero(observed == observed.min()),
                        np.flatnonzero(observed > observed.min()))
        if np.intersect1d(games.group[game[train]], games.group[game[valid]]).size:
            raise ValueError("a seed crosses the pilot time split")
        return (train, valid, np.array([], dtype=np.intp)), ()
    splits = prior.select_rows(prior.fixed_split(games), games.dataset == "D1")
    row_splits = tuple(np.flatnonzero(np.isin(game, split)) for split in splits)
    if sum(map(len, row_splits)) != len(game):
        raise ValueError("some decisions fell outside their seed-coherent split")
    if not np.isin(game, reconciled).all():
        raise ValueError("decision for a game not present in the extraction receipt")
    if not pilot:
        np.testing.assert_array_equal(np.sort(reconciled), np.sort(np.concatenate(splits)),
                                      err_msg="complete D1 game coverage")
        if tuple(map(len, splits)) != (54546, 6464, 6464):
            raise ValueError("unexpected full D1 game population")
    if min(map(len, row_splits)) < 1:
        raise ValueError("need observed games in all three update ranges")
    return row_splits, splits


def variant_name(family, feature, objective):
    return f"{family}-{feature}-{objective}"


class Experiment:
    def __init__(self, args, rows, games, splits, static):
        self.args, self.rows, self.games, self.static = args, rows, games, static
        self.train, self.valid, self.test = splits
        self.world = fitting.DeviceRows(rows, args.device)
        self.models = {}
        self.grid = {}

    def run(self, family, feature, objective, strength, *, seed=None, train=None, identity_ids=()):
        spec = fitting.Spec(family, feature, objective, self.rows["public"].shape[1],
                            self.rows["attack"].shape[1], len(self.static), identity_ids)
        idx = self.train if train is None else train
        actual_seed = self.args.seed if seed is None else seed
        name = variant_name(f"{family}-full" if identity_ids else family, feature, objective)
        result = fitting.fit_model(self.world, self.static, idx, self.valid, spec, self.args,
                                   seed=actual_seed, strength=strength)
        print(f"{name} games={len(np.unique(self.rows['game'][idx]))} rows={len(idx)} seed={actual_seed} "
              f"l2={strength:g} epoch={result.best_epoch} val_mse={result.validation_mse:.6f} "
              f"seconds={result.fit_seconds:.2f}", flush=True)
        return result

    def fit_all(self):
        fits = self.models
        # Tune the count logistic penalty on the mean of its matched legal
        # and privileged validations, so the feature contrast uses one L2.
        pairs = {}
        for strength in STRENGTHS:
            candidate = tuple(self.run("logistic", feature, "ce", strength) for feature in ("F2a", "F4"))
            pairs[strength] = candidate
            self.grid[str(strength)] = [fit.record() for fit in candidate]
        strength = min(pairs, key=lambda key: np.mean([fit.validation_mse for fit in pairs[key]]))
        for fit in pairs[strength]:
            fits[variant_name("logistic", fit.spec.feature, "ce")] = fit
        for family in FAMILIES:
            for feature in FEATURE_GRID:
                key = variant_name(family, feature, "ce")
                if key not in fits and (family != "deep-sets" or feature != "F1"):
                    fits[key] = self.run(family, feature, "ce", strength if family == "logistic" else 0.01)
        neural = min(("count-mlp", "deep-sets"), key=lambda family: np.mean(
            [fits[variant_name(family, condition, "ce")].validation_mse for condition in ("F2a", "F4")]))
        static_best = min((fit for fit in fits.values() if fit.spec.family == "deep-sets"),
                          key=lambda fit: fit.validation_mse)
        observed = np.zeros(1 + 3 * len(self.static), dtype=bool)
        observed[self.rows["cards"][self.train, 0]] = True
        observed[self.rows["learned_public"][self.train]] = True
        if static_best.spec.private:
            observed[self.rows["cards"][self.train, 1]] = True
        ids = tuple(int(i) for i in np.unique(np.flatnonzero(observed[1:]) % len(self.static)))
        feature = static_best.spec.feature
        fits[variant_name("deep-sets-full", feature, "ce")] = self.run(
            "deep-sets", feature, "ce", static_best.strength, identity_ids=ids)
        for family in ("logistic", neural):
            for feature in ("F2a", "F4"):
                fits[variant_name(family, feature, "mse")] = self.run(
                    family, feature, "mse", strength if family == "logistic" else 0.01)
        return strength

    def select(self):
        selected = {}
        for subtype in ("all", "ce", "direct"):
            for label, features in (("legal", {"F1", "F2", "F2a"}), ("privileged", {"F3", "F4"})):
                candidates = [name for name, fit in self.models.items()
                              if fit.spec.feature in features and not fit.spec.identity_ids
                              and (subtype == "all" or fit.spec.objective == ("ce" if subtype == "ce" else "mse"))]
                if candidates:
                    selected[f"{subtype}_{label}"] = min(
                        candidates, key=lambda key: (self.models[key].validation_mse,
                                                     self.models[key].validation_log_loss or 0))
        return selected

    def repetitions(self, selected):
        repeated = {}
        for key in ("all_legal", "all_privileged"):
            name = selected[key]
            current = self.models[name]
            repeated[name] = [current]
            for seed in self.args.repeat_seeds:
                repeated[name].append(self.run(current.spec.family, current.spec.feature,
                                               current.spec.objective, current.strength, seed=seed))
        return repeated

    def curves(self, selected):
        game_idx = np.unique(self.rows["game"][self.train])
        base = game_idx[np.argsort(self.games.update[game_idx], kind="stable")]
        strata = np.array([f"{g}/{r}" for g, r in zip(self.games.generation, self.games.role, strict=True)])
        sizes = [size for size in self.args.curve_sizes if size < len(base)]
        sample_seeds = (self.args.seed, self.args.seed + 12, self.args.seed + 24)
        order = {s: prior.nested_order(base, self.games.group, strata, seed=s) for s in sample_seeds}
        result = []
        for side in ("legal", "privileged"):
            name = selected[f"all_{side}"]
            fit = self.models[name]
            result.append((side, name, len(base), len(self.train), self.args.seed, fit))
            for size in sizes:
                seeds = sample_seeds if size == min(sizes) else sample_seeds[:1]
                for seed in seeds:
                    selected_games = prior.cap_order(order[seed], self.games.group, size)
                    take = self.train[np.isin(self.rows["game"][self.train], selected_games)]
                    trial = self.run(fit.spec.family, fit.spec.feature, fit.spec.objective, fit.strength, train=take)
                    result.append((side, name, len(selected_games), len(take), seed, trial))
        return result


def save_models(out, models, selected):
    directory = out / "models"
    directory.mkdir(exist_ok=True)
    records = {}
    for name, fit in models.items():
        file = directory / f"{name}.pt"
        torch.save(fitting.snapshot(fit.model), file)
        records[name] = {"file": str(file.relative_to(out)), "size_bytes": file.stat().st_size,
                         "sha256": sha(file), **fit.record()}
    manifest = {"models": records, "selected": selected}
    prior.write_json(out / "model-manifest.json", manifest)
    return manifest


def record_test_performance(rows, test, p):
    stats = evaluate.reward_metrics(rows["reward"][test], evaluate.value(p), rows["game"][test])
    if p.ndim == 2:
        stats.update(evaluate.probability_metrics(rows["reward"][test], p, detailed=False))
    return stats


def pilot_run(exp, audit_sha, public, started, ready):
    for family in FAMILIES:
        for feature in ("F2a", "F4"):
            outcome = "ce"
            key = variant_name(family, feature, outcome)
            exp.models[key] = exp.run(family, feature, outcome, 0.0001 if family == "logistic" else 0.01)
    key = "deep-sets-F4-mse"
    exp.models[key] = exp.run("deep-sets", "F4", "mse", 0.01)
    manifest = save_models(exp.args.output, exp.models, exp.select())
    turn, state = evaluate.cohort_masks(exp.rows, exp.valid, public)
    prior.write_json(exp.args.output / "pilot-study.json", {
        "source_audit_sha256": audit_sha,
        "purpose": "bounded extraction/model smoke; only original Train updates",
        "train_update": int(exp.games.update[exp.rows["game"][exp.train]].min()),
        "later_validation_update": int(exp.games.update[exp.rows["game"][exp.valid]].min()),
        "train_rows": len(exp.train), "later_validation_rows": len(exp.valid),
        "models": manifest["models"], "turn_bands": {k: int(m.sum()) for k, m in turn.items()},
        "state_bands": {k: int(m.sum()) for k, m in state.items()},
        "runtime": {"wall_seconds": perf_counter() - started, "load_seconds": ready - started,
                    "memory": fitting.accelerator_usage(exp.world.device), "process_memory": prior.rss_stats()},
    })


def run(args):
    if sha(args.games) != ARCHIVE_SHA256:
        raise ValueError("unexpected prior D1 game archive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    rows, audit, audit_sha, reconciled = load_rows(args.input, pilot=args.pilot)
    games = prior.read_games(args.games)
    splits, game_splits = split_rows(rows, games, reconciled, pilot=args.pilot)
    public = tuple(audit["public_columns"])
    if len(public) != rows["public"].shape[1]:
        raise ValueError("public feature names do not match their stored shape")
    table = make_static(load_catalog(args.catalog))
    if (tuple(audit["catalog_ids"]) != table.ids
            or max(rows["cards"].max(), rows["learned_public"].max()) > 3 * len(table.ids)):
        raise ValueError("unknown pinned card code")
    ready = perf_counter()
    print(f"rows train/validation/test={tuple(map(len, splits))}; load_seconds={ready-started:.2f}", flush=True)
    exp = Experiment(args, rows, games, splits, table.values)
    if args.pilot:
        pilot_run(exp, audit_sha, public, started, ready)
        return
    strength = exp.fit_all()
    selected = exp.select()
    print(f"Validation selections={selected}", flush=True)
    repeat = exp.repetitions(selected)
    curves = exp.curves(selected)
    manifest = save_models(args.output, exp.models, selected)
    before_test = {
        "selection_rule": "minimum decision-weighted Validation terminal reward MSE; then Log Loss",
        "selected": selected, "logistic_shared_strength": strength, "logistic_strength_grid": exp.grid,
        "selection_history": {name: fit.record() for name, fit in exp.models.items()},
        "repeat_seeds": {k: [fit.record() for fit in v] for k, v in repeat.items()},
        "curve_settings": [{"visibility": side, "name": name, "n_games": n, "n_decisions": d,
                            "sampling_seed": seed, "fit": fit.record()}
                           for side, name, n, d, seed, fit in curves],
        "model_manifest_sha256": sha(args.output / "model-manifest.json"),
        "source_audit_sha256": audit_sha,
        "test_reused": True,
    }
    prior.write_json(args.output / "selection.json", before_test)
    train, _, test = splits
    pred = {name: fitting.forecast(fit, exp.world, test, args.batch_size) for name, fit in exp.models.items()}
    pred.update(evaluate.constant_probabilities(rows, train, test))
    pred["F0"] = evaluate.prior_predictions(games, rows["game"][test], rows["actor"][test], args.prior_test)
    pred["critic"] = rows["critic"][test]
    report = evaluate.test_report(rows, test, games, pred, selected, args, public)
    inspect = [{"visibility": side, "name": name, "n_games": n, "n_decisions": d, "sampling_seed": seed,
                "validation_mse": fit.validation_mse, "metrics": record_test_performance(
                    rows, test, pred[name] if fit is exp.models[name] else fitting.forecast(
                        fit, exp.world, test, args.batch_size))}
               for side, name, n, d, seed, fit in curves]
    repeats = {name: [{"seed": fit.seed, "validation_mse": fit.validation_mse,
                       "metrics": record_test_performance(
                           rows, test, pred[name] if fit is exp.models[name] else fitting.forecast(
                               fit, exp.world, test, args.batch_size))}
                      for fit in fits] for name, fits in repeat.items()}
    game = rows["game"][test]
    np.savez_compressed(args.output / "value-predictions-D1.npz", **{key: rows[key][test] for key in META},
                        update=games.update[game], group=games.group[game],
                        **{name: val for name, val in pred.items() if name != "critic"},
                        selected_legal_value=evaluate.value(pred[selected["all_legal"]]),
                        selected_privileged_value=evaluate.value(pred[selected["all_privileged"]]))
    source = {
        "games": str(args.games), "game_archive_sha256": ARCHIVE_SHA256, "static_catalog": table.metadata,
        "pilot": args.pilot, "decision_shards": str(args.input), "extraction_audit_sha256": audit_sha,
        "prior_forecasts": str(args.prior_test), "prior_forecast_sha256": sha(args.prior_test),
        "population": {name: {"n_decisions": len(idx), "n_games": len(np.unique(rows["game"][idx])),
                              "catalog_games": len(gs), "critic_available": int(np.isfinite(rows["critic"][idx]).sum()),
                              "class_counts": dict(zip(prior.CLASSES,
                                  prior.counts(rows["reward"][idx].astype(np.intp) + 1).tolist(), strict=True))}
                       for name, idx, gs in zip(("train", "validation", "test"), splits, game_splits, strict=True)},
        "public_columns": public,
    }
    settings = {key: str(v) if isinstance(v, Path) else v for key, v in vars(args).items()}
    benchmark = {"wall_seconds": perf_counter() - started, "load_seconds": ready - started,
                 "memory": fitting.accelerator_usage(exp.world.device), "process_memory": prior.rss_stats(),
                 "compact_bytes": sum(x.nbytes for x in rows.values())}
    prior.write_json(args.output / "value-study.json",
                     {"source": source, "settings": settings, "selection": before_test,
                      "models": manifest["models"], **report, "learning_curve": inspect,
                      "seed_repeats": repeats, "runtime": benchmark,
                      "environment": {"python": sys.version, "numpy": np.__version__, "torch": torch.__version__,
                                      "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu"}})
    print(f"completed in {benchmark['wall_seconds']:.2f}s", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, default=RUN)
    parser.add_argument("--games", type=Path, default=GAMES)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--prior-test", type=Path, default=FORECASTS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--repeat-seeds", type=int, nargs="*", default=(29, 41))
    parser.add_argument("--curve-sizes", type=int, nargs="*", default=(2048, 8192, 32768))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
