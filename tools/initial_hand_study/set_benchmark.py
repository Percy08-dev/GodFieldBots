"""Measure offline hand-set forecasts from host-side card IDs to returned probabilities."""

import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import softmax

from tools.initial_hand_study import study
from tools.initial_hand_study.card_matrix import encode_hands, load_catalog, make_static, make_table
from tools.initial_hand_study.matrix_fitting import accelerator_usage, initial_context
from tools.initial_hand_study.matrix_study import ARCHIVE_SHA256, cpu_name, sha_file

DEFAULT_OUTPUT = Path("runs/initial-hand-architecture-v9")
DEFAULT_ORIGINAL = Path("runs/initial-hand-v9")
DEFAULT_BASELINE = DEFAULT_ORIGINAL / "results"
DEFAULT_CATALOG = Path("runs/initial-hand-matrix-v9/public-ja-v4.json")
SIZES = (1, 256, 1024)
PRIMARY = ("shared-flat", "deepsets", "pairwise", "residual", "attention")


class SetPipeline:
    def __init__(self, data, model, index, table, device, base_logits=None):
        self.data = data
        self.model = model
        self.index = index
        self.table = torch.as_tensor(table, device=device)
        self.device = device
        self.base_logits = base_logits

    @torch.inference_mode()
    def encode_catalog(self):
        return self.model.encode(self.table)

    def prepare(self, idx, *, encoded=None, symmetric=False):
        row_ids = encode_hands([self.data.hands[i] for i in idx], self.index)
        card_ids = torch.as_tensor(row_ids, device=self.device)
        table = self.table if encoded is None else encoded
        cards = table[card_ids]
        views = []
        for swapped in (False, True) if symmetric else (False,):
            state = torch.as_tensor(initial_context(self.data, idx, swapped), device=self.device)
            base = (None if self.base_logits is None else
                    torch.as_tensor(self.base_logits(idx, swapped),
                                    dtype=torch.float32, device=self.device))
            views.append((cards.flip(1) if swapped else cards, state, base))
        return tuple(views)

    @torch.inference_mode()
    def predict(self, views, *, use_encoded=False):
        forward = self.model.forward_encoded if use_encoded else self.model
        predictions = forward(*views[0]).softmax(dim=-1)
        if len(views) == 2:
            other = forward(*views[1]).softmax(dim=-1).flip(-1)
            predictions = (predictions + other) * 0.5
        return predictions.cpu().numpy()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_batches(make, infer, repetitions, device):
    def assemble():
        result = make()
        synchronize(device)
        return result

    def end_to_end():
        return infer(make())

    preparation = study.timed(assemble, repetitions)
    inputs = assemble()
    prediction = study.timed(partial(infer, inputs), repetitions)
    del inputs
    # The end-to-end peak includes the resident model and table, plus only the
    # temporary arrays of one serving call. The preceding timed call is released.
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    gpu_before = accelerator_usage(device)
    rss_before = study.rss_stats()
    total = study.timed(end_to_end, repetitions)
    gpu_after = accelerator_usage(device)
    return {"feature": preparation, "predict": prediction, "total": total,
            "gpu_memory_before": gpu_before, "gpu_memory": gpu_after,
            "gpu_incremental_peak_allocated_bytes": (None if gpu_after is None else
                                                       gpu_after["peak_allocated_bytes"]
                                                       - gpu_before["allocated_bytes"]),
            "rss_before_total": rss_before, "rss_after_total": study.rss_stats()}


def measure_sizes(make, infer, samples, repetitions, device):
    return {str(len(indices)): measure_batches(partial(make, indices), infer, repetitions, device)
            for indices in samples}


class CountLogistic:
    def __init__(self, data, train, model_dir, record):
        self.path = model_dir / record["file"]
        if "sha256" in record and sha_file(self.path) != record["sha256"]:
            raise ValueError("saved logistic checkpoint differs from its SHA-256")
        with np.load(self.path) as archive:
            self.weights = archive["weights"]
            self.bias = archive["bias"]
        self.features = study.Features(data, train)
        if tuple(record["vocabulary"]) != self.features.keys:
            raise ValueError("saved logistic vocabulary differs from the D1 training vocabulary")

    def make(self, idx):
        return self.features.make("F3", idx)

    def predict(self, features):
        return softmax(self._logits(features), axis=1)

    def make_logits(self, idx, swapped):
        return self._logits(self.features.make("F3", idx, swapped))

    def _logits(self, features):
        return features @ self.weights + self.bias


def measure_logistic(logistic, samples, reps, device):
    result = {"file_bytes": logistic.path.stat().st_size,
              "parameters": logistic.weights.size + logistic.bias.size}
    if device.type == "cuda":
        return result | {"status": "existing scipy logistic path measured on CPU"}
    return result | {"batches": measure_sizes(logistic.make, logistic.predict, samples, reps, device)}


def load_pipeline(data, key, record, root, catalog, static, logistic, device):
    from tools.initial_hand_study.set_models import ModelSpec, make_model

    model_path = root / record["file"]
    if "sha256" in record and sha_file(model_path) != record["sha256"]:
        raise ValueError(f"saved set checkpoint changed before benchmarking: {key}")
    spec = ModelSpec(**record["spec"])
    table = make_table(catalog, record["vocabulary"], record["feature"], static=static)
    model = make_model(spec)
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.to(device).eval()
    base_logits = logistic.make_logits if record["base"] == "logistic-tuned" else None
    pipeline = SetPipeline(data, model, table.index, table.values, device, base_logits)
    return pipeline, {"file": record["file"], "file_bytes": model_path.stat().st_size,
                      "parameters": sum(param.numel() for param in model.parameters()),
                      "card_features": record["feature"], "model_spec": record["spec"],
                      "frozen_base": record["base"], "card_table_bytes": table.values.nbytes}


def measure_cache(pipeline, samples, repetitions, device):
    synchronize(device)
    started = perf_counter()
    encoded = pipeline.encode_catalog()
    synchronize(device)
    prep_seconds = perf_counter() - started

    # Compare both application views at the three measured serving batch sizes.
    parity = {}
    for idx in samples:
        raw_views = pipeline.prepare(idx, symmetric=True)
        cached_views = pipeline.prepare(idx, encoded=encoded, symmetric=True)
        errors = []
        for raw_inputs, cached_inputs in zip(raw_views, cached_views, strict=True):
            raw = pipeline.predict((raw_inputs,))
            reuse = pipeline.predict((cached_inputs,), use_encoded=True)
            np.testing.assert_allclose(raw, reuse, rtol=2e-6, atol=2e-6)
            errors.append(float(np.max(np.abs(reuse - raw))))
        parity[str(len(idx))] = max(errors)

    # Release verification batches before measuring the cached steady state.
    del raw_views, cached_views, raw_inputs, cached_inputs, raw, reuse

    return {"setup_seconds": prep_seconds,
            "encoded_table_bytes": encoded.numel() * encoded.element_size(),
            "max_abs_probability_error_by_batch": parity,
            "raw_table_retained_during_measurement": True,
            "batches": measure_sizes(partial(pipeline.prepare, encoded=encoded),
                                     partial(pipeline.predict, use_encoded=True),
                                     samples, repetitions, device)}


@torch.inference_mode()
def run_benchmark(args):
    started = perf_counter()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device unavailable for the requested benchmark")
    manifest_dir = args.output / "models"
    manifest = json.loads((manifest_dir / "manifest.json").read_text())
    if sha_file(args.games) != manifest.get("archive_sha256", ARCHIVE_SHA256):
        raise ValueError("the benchmark game archive differs from the fitted-model archive")
    if "catalog_sha256" in manifest and sha_file(args.catalog) != manifest["catalog_sha256"]:
        raise ValueError("the benchmark card catalog differs from the fitted-model catalog")
    data = study.read_games(args.games)
    train, validation, test = study.select_rows(study.fixed_split(data), data.dataset == "D1")
    if (len(train), len(validation), len(test)) != (54546, 6464, 6464):
        raise ValueError("unexpected D1 partition sizes")
    # In this archive D1's ordinary view is P1 everywhere; the paired view used
    # for symmetry has P2's hand, initial status, seat and first-actor indicator.
    if np.any(data.learner[test] != 1):
        raise ValueError("expected the saved D1 Test perspective to be P1")
    catalog = load_catalog(args.catalog)
    static = make_static(catalog)
    samples = tuple(np.random.default_rng(args.seed).choice(test, size=n, replace=False)
                    for n in SIZES)
    repetitions = args.repetitions or (100 if device.type == "cuda" else 50)
    result = {
        "device": args.device,
        "available": True,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else cpu_name(),
        "threads": args.threads,
        "sample_seed": args.seed,
        "warmup_calls_per_stage": 5,
        "memory_initial": study.rss_stats(),
        "models": {},
    }
    previous = args.baseline / "models"
    old = json.loads((previous / "manifest.json").read_text())
    logistic = CountLogistic(data, train, manifest_dir, manifest["logistic"])
    reference = CountLogistic(data, train, previous,
                              old["models"]["logistic"] | {"vocabulary": old["features"]})
    result["models"]["count-logistic-old"] = measure_logistic(reference, samples, repetitions, device)
    result["models"]["count-logistic-tuned"] = measure_logistic(logistic, samples, repetitions, device)

    records = manifest["models"]
    selected = manifest["selected"]
    if selected not in records:
        raise ValueError("missing Validation-selected benchmark model")
    selected_nonresidual = min(
        (name for name, record in records.items() if record["base"] is None),
        key=lambda name: (records[name]["validation"]["log_loss"],
                          records[name]["validation"]["reward_mse"]))
    result["selected_nonresidual_model"] = selected_nonresidual
    result["symmetrized_model"] = selected
    benchmarks = tuple(dict.fromkeys((*PRIMARY, "pair-within", "pair-cross", "residual-positive",
                                      selected, selected_nonresidual)))
    for name in benchmarks:
        if name not in records:
            continue  # Attention and the additional learned residual checkpoint are optional.
        pipeline, entry = load_pipeline(data, name, records[name], manifest_dir, catalog,
                                        static, logistic, device)
        entry["memory_resident"] = study.rss_stats()
        entry["batches"] = measure_sizes(pipeline.prepare, pipeline.predict,
                                         samples, repetitions, device)
        if name in {selected_nonresidual, "pairwise", selected}:
            entry["cached"] = measure_cache(pipeline, samples, repetitions, device)
        if name == selected:
            entry["symmetric"] = {"forward_passes": 2, "batches": measure_sizes(
                partial(pipeline.prepare, symmetric=True), pipeline.predict,
                samples, repetitions, device)}
        entry["memory_after"] = study.rss_stats()
        result["models"][name] = entry
        batch256 = entry["batches"]["256"]["total"]["median_us"]
        print(f"{args.device} {name} batch 256 total median {batch256 / 1000:.3f} ms", flush=True)
        # Only the saved case being measured owns a model and device table.
        del pipeline
    result["memory_final"] = study.rss_stats()
    result["elapsed_seconds"] = perf_counter() - started
    study.write_json(args.output / f"architecture-benchmark-{args.device}.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--games", type=Path, default=DEFAULT_ORIGINAL / "games.jsonl.gz")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--repetitions", type=int)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    run_benchmark(args)


if __name__ == "__main__":
    main()
