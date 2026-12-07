"""Run and benchmark the frozen-v9 D1 initial-hand matrix comparison."""

import argparse
import hashlib
import json
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from tools.initial_hand_study import study as baseline
from tools.initial_hand_study.matrix_fitting import (
    CONFIGS,
    MatrixDesign,
    MatrixGames,
    accelerator_usage,
    initial_context,
    interaction,
    make_mlp,
    matched_width,
    mlp_parameters,
    predict,
    train,
)

ORIGINAL = Path("runs/initial-hand-v9")
OUTPUT = Path("runs/initial-hand-matrix-v9")
MATRIX = {"matrix-id": "Matrix-ID", "matrix-static": "Matrix-Static", "matrix-full": "Matrix-Full"}
COUNTS = {"count-logistic": "logistic", "count-mlp": "mlp"}
SIZES = (256, 1024, 2048, 4096, 8192, 16384, 32768)
ARCHIVE_SHA256 = "4ecc731224aa6ba85551d44218625aead7bfb71eac1ce0cd41758913ee23ec05"


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_data(args):
    if sha_file(args.games) != ARCHIVE_SHA256:
        raise ValueError("unexpected verified v9 games archive")
    data = baseline.read_games(args.games)
    splits = baseline.select_rows(baseline.fixed_split(data), data.dataset == "D1")
    if tuple(map(len, splits)) != (54546, 6464, 6464):
        raise ValueError("unexpected archived D1 split population")
    test = splits[2]
    if any(np.intersect1d(data.group[a], data.group[b]).size
           for a, b in ((splits[0], splits[1]), (splits[0], test), (splits[1], test))):
        raise ValueError("a D1 seed group crosses the time split")
    with np.load(args.baseline / "predictions-D1.npz") as saved:
        fields = {"index": test, "y": data.y[test], "group": data.group[test],
                  "generation": data.generation[test] + 1}
        for label, expected in fields.items():
            if not np.array_equal(expected, saved[label]):
                raise ValueError(f"prior Test predictions differ on {label}")
        predictions = {key: saved[f"{family}-F3"] for key, family in COUNTS.items()}
        predictions["constant"] = saved["constant"]
    return data, splits, predictions


def rare_cohort(train, test, card_ids):
    frequencies = np.bincount(train.ravel(), minlength=len(card_ids))
    observed = frequencies[frequencies > 0]
    threshold = int(np.quantile(observed, 0.10))
    rare = (frequencies > 0) & (frequencies <= threshold)
    seen_in_test = np.bincount(test.ravel(), minlength=len(card_ids)) > 0
    return {
        "definition": "Train occurrence counts for both physical hands, prior to viewpoint augmentation; "
                      "positive counts through floor of the 10th percentile inclusive",
        "threshold_count": threshold,
        "definitions": [card for card, keep in zip(card_ids, rare, strict=True) if keep],
        "unseen_in_test": [card for card, keep in zip(card_ids, seen_in_test & (frequencies == 0), strict=True)
                           if keep],
        "training_dealt_cards": int(frequencies.sum()),
    }, rare[test].any(axis=(1, 2))


def build_design(world, catalog, static, vocabulary, arm, args):
    from tools.initial_hand_study.card_matrix import make_table

    table = make_table(catalog, vocabulary, arm, static=static, seed=args.seed)
    return MatrixDesign(world, table.values, table.sort_rank), table


def model_info(fitted):
    return {"profile": fitted.config, "first_hidden": fitted.width, "train_order": fitted.train_order,
            "eval_order": fitted.eval_order, "best_epoch": fitted.epochs,
            "validation_log_loss": fitted.validation_log_loss, "validation_history": fitted.history,
            "train_seconds": fitted.elapsed, "gpu_memory": fitted.memory,
            "parameters": sum(param.numel() for param in fitted.model.parameters())}


def save_model(key, arm, fit, design, card_table, out):
    directory = out / "matrix-models"
    directory.mkdir(exist_ok=True)
    file = directory / f"{key}.pt"
    torch.save({name: value.detach().cpu() for name, value in fit.model.state_dict().items()}, file)
    return {"table_arm": arm, "file": file.name, "model_bytes": file.stat().st_size,
            "model_sha256": sha_file(file),
            "hands_shape": [2, design.world.hands.shape[-1], design.card_width],
            "initial_state_width": design.world.state.shape[-1], "model_input_width": design.width,
            "columns": list(card_table.columns),
            **model_info(fit)}


def get_fits(world, catalog, static, train_idx, valid, vocab, args):
    artifacts, candidates, selected = {}, {}, {}
    designs = {}
    for key, arm in MATRIX.items():
        design, table = build_design(world, catalog, static, vocab, arm, args)
        designs[key] = design, table
        trials = {}
        for profile in CONFIGS:
            fits = train(design, train_idx, valid, args, profile=profile)
            trials[profile] = fits
            print(f"{key} {profile} validation={fits.validation_log_loss:.6f} "
                  f"({fits.elapsed:.2f}s)", flush=True)
        candidates[key] = {name: model_info(fits) for name, fits in trials.items()}
        selected[key] = min(trials.values(), key=lambda fit: fit.validation_log_loss)
        artifacts[key] = save_model(key, arm, selected[key], design, table, args.output)
    full, full_table = designs["matrix-full"]
    full_profile = selected["matrix-full"].config
    id_params = mlp_parameters(designs["matrix-id"][0].width, 128)
    shuffled, shuffled_table = build_design(world, catalog, static, vocab, "Full-shuffled", args)
    for key, design, table, arm, hidden, order in (
        ("matrix-full-shuffled", shuffled, shuffled_table, "Full-shuffled", 128, "raw"),
        ("matrix-full-matched", full, full_table, MATRIX["matrix-full"],
         matched_width(full.width, id_params), "raw"),
        ("matrix-full-canonical", full, full_table, MATRIX["matrix-full"], 128, "canonical"),
        ("matrix-full-random", full, full_table, MATRIX["matrix-full"], 128, "random"),
    ):
        fit = train(design, train_idx, valid, args, profile=full_profile, hidden=hidden, order=order)
        selected[key], designs[key] = fit, (design, table)
        artifacts[key] = save_model(key, arm, fit, design, table, args.output)
        print(f"{key} validation={fit.validation_log_loss:.6f} ({fit.elapsed:.2f}s)", flush=True)
    return selected, candidates, designs, artifacts


def mean_tv(a, b):
    distance = np.abs(a - b).sum(axis=1) / 2
    return {"mean_total_variation": float(distance.mean()),
            "p95_total_variation": float(np.percentile(distance, 95)),
            "max_total_variation": float(distance.max())}


def evaluate(data, test, predictions, swaps, args):
    y, groups, generations = data.y[test], data.group[test], data.generation[test]
    logreg = predictions["count-logistic"]
    reference_mse = baseline.reference_mse(y, predictions["constant"])
    clusters = baseline.linked_updates(data.update[test], groups)
    fixed = {}
    for key, probability in predictions.items():
        swap = swaps.get(key)
        fixed[key] = {
            "metrics": baseline.metrics(y, probability, reference_mse),
            "vs_logistic": baseline.paired(y, probability, logreg, groups, generations, args),
            "vs_logistic_update_cluster": baseline.paired(y, probability, logreg, clusters,
                                                          generations, args),
            "score_bins": baseline.score_bins(y, probability, groups, generations, args),
            "swap": mean_tv(probability, swap[:, ::-1]) if swap is not None else None,
            "by_generation": {
                str(int(g + 1)): baseline.metrics(y[generations == g], probability[generations == g],
                                                  baseline.reference_mse(y[generations == g],
                                                                         predictions["constant"][generations == g]),
                                                  detail=False)
                for g in np.unique(generations)
            },
        }
    contrasts = (("matrix-full", "matrix-id"), ("matrix-full", "matrix-static"),
                 ("matrix-static", "matrix-id"), ("matrix-full", "matrix-full-shuffled"),
                 ("matrix-full-matched", "matrix-id"), ("matrix-full-canonical", "matrix-full"),
                 ("matrix-full-random", "matrix-full"), ("matrix-full", "count-mlp"),
                 ("matrix-static", "count-mlp"))
    paired = {f"{left}_minus_{right}": baseline.paired(y, predictions[left], predictions[right],
                                                       groups, generations, args)
              for left, right in contrasts}
    return fixed, paired


def order_evaluation(data, design, fit, test, raw, args):
    y = data.y[test]
    position = design.world.locate(test)
    rng = torch.Generator(device=design.world.device).manual_seed(args.seed + 2)
    predictions = [predict(fit.model, design, position, args.batch_size, order="random", generator=rng)
                   for _ in range(8)]
    log_loss = [float(baseline.loss_rows(y, probability).mean()) for probability in predictions]
    all_tv = mean_tv(np.tile(raw, (len(predictions), 1)), np.concatenate(predictions))
    averaged = np.mean(predictions, axis=0)
    return {"permutations": len(predictions), "raw_log_loss": float(baseline.loss_rows(y, raw).mean()),
            **all_tv, "per_permutation_log_loss": log_loss,
            "ensemble_vs_raw": baseline.paired(y, averaged, raw, data.group[test],
                                                data.generation[test], args)}


def make_curve(data, splits, selected, full_results, world, catalog, static, args):
    train_idx, valid, test = splits
    strata = np.array([f"{g}/{role}" for g, role in zip(data.generation, data.role, strict=True)])
    orders = {seed: baseline.nested_order(train_idx, data.group, strata, seed=seed)
              for seed in (args.seed, args.seed + 12, args.seed + 24)}
    y_valid, y_test = data.y[valid], data.y[test]
    constant = np.broadcast_to(baseline.counts(data.y[train_idx]) / len(train_idx), (len(test), 3))
    reference = baseline.reference_mse(y_test, constant)
    test_pos = world.locate(test)
    result = []
    for key in list(COUNTS) + list(MATRIX):
        for target in SIZES:
            seeds = tuple(orders) if target <= 4096 else (args.seed,)
            for seed in seeds:
                sample = baseline.cap_order(orders[seed], data.group, target)
                if len(sample) != target:
                    raise ValueError(f"{target} games would cut an archived seed group")
                features = baseline.Features(data, sample)
                if key in COUNTS:
                    x, y = baseline.design(features, "F3", sample, True)
                    xv, xt = features.make("F3", valid), features.make("F3", test)
                    fits = baseline.fit_model(COUNTS[key], x, y, xv, y_valid, args, seed=args.seed)
                    probability = fits.predict(xt)
                    val = float(baseline.loss_rows(y_valid, fits.predict(xv)).mean())
                    timing = fits.elapsed
                else:
                    design, _ = build_design(world, catalog, static, features.keys, MATRIX[key], args)
                    fits = train(design, sample, valid, args, profile=selected[key].config)
                    probability = predict(fits.model, design, test_pos, args.batch_size)
                    val, timing = fits.validation_log_loss, fits.elapsed
                metrics = baseline.metrics(y_test, probability, reference, detail=False)
                result.append({"arm": key, "games": target, "seed": seed,
                               "metrics": metrics, "validation_log_loss": val,
                               "train_seconds": timing, "train_vocabulary_size": len(features.keys)})
                print(f"curve {key} {target} sampling_seed={seed} log_loss={metrics['log_loss']:.6f}",
                      flush=True)
        result.append({"arm": key, "games": len(train_idx), "seed": args.seed,
                       **full_results[key]})
        baseline.write_json(args.output / "matrix-learning-curve.json", result)
    return result


def rare_evaluation(data, test, rare, predictions, args):
    result = {}
    for name, mask in (("contains_rare", rare), ("no_rare", ~rare)):
        idx = test[mask]
        y = data.y[idx]
        base_mse = baseline.reference_mse(y, predictions["constant"][mask])
        result[name] = {"games": len(idx), "seeds": len(np.unique(data.group[idx])),
                        "metrics": {key: baseline.metrics(y, p[mask], base_mse)
                                    for key, p in predictions.items()},
                        "paired": {}}
        for key, left, right in (
            ("static_minus_id", "matrix-static", "matrix-id"),
            ("full_minus_id", "matrix-full", "matrix-id"),
            ("full_minus_static", "matrix-full", "matrix-static"),
            ("full_minus_logistic", "matrix-full", "count-logistic"),
            ("static_minus_logistic", "matrix-static", "count-logistic"),
        ):
            result[name]["paired"][key] = baseline.paired(y, predictions[left][mask], predictions[right][mask],
                                                         data.group[idx], data.generation[idx], args)
    return result


def campaign(args, data, splits, predictions, catalog, static):
    from tools.initial_hand_study.card_matrix import encode_hands

    started = perf_counter()
    train_idx, valid, test = splits
    d1 = np.concatenate(splits)
    prior = json.loads((args.baseline / "study.json").read_text())["fixed"]["D1"]
    previous_dir = args.baseline / "models"
    prior_manifest = json.loads((previous_dir / "manifest.json").read_text())
    features = baseline.Features(data, train_idx)
    if list(features.keys) != prior_manifest["features"]:
        raise ValueError("prior F3 feature columns differ from the archived Train vocabulary")
    vocab = features.keys
    card_ids = tuple(sorted(catalog))
    index = {card: i for i, card in enumerate(card_ids)}
    raw = encode_hands([data.hands[i] for i in d1], index)
    if raw.shape != (len(d1), 2, 9):
        raise ValueError("the archived D1 data must contain two complete nine-card hands")
    world = MatrixGames(data, d1, raw, args.device)
    rare, observed_rare = rare_cohort(raw[:len(train_idx)], raw[-len(test):], card_ids)

    selected, candidates, designs, artifacts = get_fits(world, catalog, static, train_idx, valid, vocab, args)
    for _, card_table in designs.values():
        if tuple(card_table.ids) != card_ids:
            raise ValueError("card matrix lookup rows do not match the catalog order")
    manifest = {"vocabulary": vocab, "fit_seed": args.seed, "models": artifacts,
                "catalog_transport_sha256": sha_file(args.catalog)}
    baseline.write_json(args.output / "matrix-models" / "manifest.json", manifest)
    swaps, full_results = {}, {}
    for key, family in COUNTS.items():
        model_entry = prior_manifest["models"][family]
        model = baseline.load_fit(family, model_entry, previous_dir,
                                  2 * len(vocab) + world.state.shape[-1], "cpu", args.threads)
        np.testing.assert_allclose(model.predict(features.make("F3", test)), predictions[key], atol=1e-6)
        swaps[key] = model.predict(features.make("F3", test, swapped=True))
        old = prior["fits"][f"{family}-F3"]
        full_results[key] = {"validation_log_loss": old["validation"]["log_loss"],
                             "train_seconds": old["train_seconds"], "selected_on": "prior Validation"}
    position = world.locate(test)
    for key, fit in selected.items():
        design, _ = designs[key]
        predictions[key] = predict(fit.model, design, position, args.batch_size, order=fit.eval_order)
        swaps[key] = predict(fit.model, design, position, args.batch_size, swapped=True,
                             order=fit.eval_order)
        full_results[key] = {"validation_log_loss": fit.validation_log_loss,
                             "train_seconds": fit.elapsed, "selected_on": "current Validation"}
    fixed, contrasts = evaluate(data, test, predictions, swaps, args)
    for key, row in full_results.items():
        row["metrics"] = fixed[key]["metrics"]
    result = {
        "dataset": {"split": {"train": len(train_idx), "validation": len(valid), "test": len(test)},
                    "test_seed_clusters": len(np.unique(data.group[test])),
                    "same_previous_test_indices_labels_seed_groups": True,
                    "test_previously_examined": True,
                    "archive_sha256": ARCHIVE_SHA256,
                    "prior_test_sha256": sha_file(args.baseline / "predictions-D1.npz")},
        "catalog": {"transport_sha256": sha_file(args.catalog),
                    "feature_metadata": designs["matrix-full"][1].metadata},
        "settings": {**{key: str(value) if isinstance(value, Path) else value
                         for key, value in vars(args).items()},
                     "profiles": {key: asdict(value) for key, value in CONFIGS.items()},
                     "torch_version": torch.__version__, "numpy_version": np.__version__},
        "candidates": candidates,
        "selected_matrix_arm": min(MATRIX, key=lambda key: selected[key].validation_log_loss),
        "baselines": {key: {**value, **full_results[key]}
                      for key, family in COUNTS.items() if (value := prior_manifest["models"][family])},
        "matrix_models": artifacts,
        "fixed": fixed, "paired": contrasts,
        "rare": {**rare, **rare_evaluation(data, test, observed_rare, predictions, args)},
        "order": order_evaluation(data, designs["matrix-full"][0], selected["matrix-full"],
                                  test, predictions["matrix-full"], args),
        "interaction": {
            key: {name: interaction(selected[key].model, designs[key][0], test, train_idx, args.seed,
                                    same_hand=name == "within_hand")
                  for name in ("within_hand", "between_hands")}
            for key in MATRIX
        },
    }
    np.savez_compressed(args.output / "matrix-predictions-D1.npz", index=test, y=data.y[test],
                        group=data.group[test], generation=data.generation[test] + 1, rare=observed_rare,
                        **predictions, **{f"swapped_{key}": p for key, p in swaps.items()})
    baseline.write_json(args.output / "matrix-study.json", result)
    result["learning_curve"] = make_curve(data, splits, selected, full_results, world, catalog, static, args)
    result["study_seconds"] = perf_counter() - started
    result["memory"] = baseline.rss_stats()
    baseline.write_json(args.output / "matrix-study.json", result)
    print(f"study completed in {result['study_seconds']:.1f}s", flush=True)


def benchmark_matrix_features(idx, data, device, index, encoder, order):
    from tools.initial_hand_study.card_matrix import encode_hands

    hands = encode_hands([data.hands[i] for i in idx], index)
    state = initial_context(data, idx, False)
    return encoder.features(torch.as_tensor(hands, dtype=torch.long, device=device),
                            torch.as_tensor(state, device=device), order)


def infer_matrix(model, batch):
    return model(batch).softmax(dim=1).cpu().numpy()


def timed_batches(make, infer, repetitions, device):
    def wait():
        if device == "cuda":
            torch.cuda.synchronize()
    def assemble():
        values = make()
        wait()
        return values
    def end_to_end():
        return infer(make())
    features = assemble()
    return {"feature": baseline.timed(assemble, repetitions),
            "predict": baseline.timed(partial(infer, features), repetitions),
            "total": baseline.timed(end_to_end, repetitions)}


@torch.inference_mode()
def benchmark(args, data, splits, catalog, static):
    from tools.initial_hand_study.card_matrix import encode_hands, make_table

    device = args.benchmark_device
    if device == "cuda" and not torch.cuda.is_available():
        return {"device": device, "available": False}
    train_idx, _, test = splits
    root = args.output / "matrix-models"
    manifest = json.loads((root / "manifest.json").read_text())
    if sha_file(args.catalog) != manifest["catalog_transport_sha256"]:
        raise ValueError("benchmark catalog differs from the trained-model catalog")
    baseline_dir = args.baseline / "models"
    previous = json.loads((baseline_dir / "manifest.json").read_text())
    features = baseline.Features(data, train_idx)
    result = {"device": device, "available": True, "threads": args.threads,
              "device_name": torch.cuda.get_device_name() if device == "cuda" else cpu_name(),
              "memory_initial": baseline.rss_stats(), "models": {}}
    for key in (*COUNTS, *MATRIX, "matrix-full-canonical", "matrix-full-random"):
        if key in COUNTS:
            family = COUNTS[key]
            record = previous["models"][family]
            if device == "cuda" and family == "logistic":
                result["models"][key] = {"status": "SciPy CPU path only"}
                continue
            model = baseline.load_fit(family, record, baseline_dir,
                                      2 * len(features.keys) + initial_context(data, test[:1], False).shape[1],
                                      device, args.threads)
            make_for_ids = partial(features.make, "F3")
            infer = partial(model.predict, device=device)
        else:
            record = manifest["models"][key]
            table = make_table(catalog, manifest["vocabulary"], record["table_arm"], static=static,
                               seed=manifest["fit_seed"])
            mini = MatrixGames(data, test[:1], encode_hands([data.hands[test[0]]], table.index), device)
            encoder = MatrixDesign(mini, table.values, table.sort_rank)
            model = make_mlp(encoder.width, record["first_hidden"], CONFIGS[record["profile"]].dropout)
            path = root / record["file"]
            if sha_file(path) != record["model_sha256"]:
                raise ValueError(f"saved model {key} changed before benchmarking")
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            model.to(device).eval()

            make_for_ids = partial(benchmark_matrix_features, data=data, device=device,
                                   index=table.index, encoder=encoder, order=record["eval_order"])
            infer = partial(infer_matrix, model)

        entry = {"model": record["file"], "memory_resident": baseline.rss_stats(), "batches": {}}
        for size in (1, 256, 1024):
            source = np.random.default_rng(args.seed).choice(test, size=size, replace=False)
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            entry["batches"][str(size)] = {
                **timed_batches(partial(make_for_ids, source), infer, args.repetitions, device),
                "gpu_memory": accelerator_usage(torch.device(device)),
            }
        entry["memory_after"] = baseline.rss_stats()
        result["models"][key] = entry
    result["memory_final"] = baseline.rss_stats()
    return result


def cpu_name():
    with Path("/proc/cpuinfo").open() as stream:
        return next(row.split(":", 1)[1].strip() for row in stream if row.startswith("model name"))


def main(argv=None):
    from tools.initial_hand_study.card_matrix import load_catalog, make_static

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=Path, default=ORIGINAL / "games.jsonl.gz")
    parser.add_argument("--baseline", type=Path, default=ORIGINAL / "results")
    parser.add_argument("--catalog", type=Path, default=OUTPUT / "public-ja-v4.json")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--benchmark-device", choices=("cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=0.001)
    args = parser.parse_args(argv)
    if args.output.resolve().is_relative_to(ORIGINAL.resolve()):
        parser.error("the matrix experiment output must not overlap the original run")
    if min(args.threads, args.epochs, args.batch_size, args.bootstrap, args.repetitions) < 1:
        parser.error("thread count, epochs, batch size, bootstrap count and repetitions must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA fitting requested without a CUDA device")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    data, splits, predictions = load_data(args)
    catalog = load_catalog(args.catalog)
    static = make_static(catalog)
    if args.benchmark_device is not None:
        result = benchmark(args, data, splits, catalog, static)
        baseline.write_json(args.output / f"matrix-benchmark-{args.benchmark_device}.json", result)
        print(f"benchmarked {args.benchmark_device}, available={result['available']}", flush=True)
    else:
        campaign(args, data, splits, predictions, catalog, static)


if __name__ == "__main__":
    main()
