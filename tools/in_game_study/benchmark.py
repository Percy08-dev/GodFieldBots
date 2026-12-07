"""Time offline in-game inference from compact host observations to scores on CPU."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from tools.in_game_study.fitting import Spec, make_model
from tools.initial_hand_study.card_matrix import load_catalog, make_static
from tools.initial_hand_study.matrix_study import cpu_name, sha_file
from tools.initial_hand_study.set_benchmark import measure_batches, synchronize
from tools.initial_hand_study.study import rss_stats, timed, write_json

DEFAULT_OUTPUT = Path("runs/in-game-v9")
DEFAULT_CATALOG = Path("runs/initial-hand-matrix-v9/public-ja-v4.json")
SIZES = (1, 32, 256)
INPUT_FIELDS = ("public", "cards", "learned_public", "attack")
REPRESENTATIVES = ("logistic-F1-ce", "logistic-F4-ce", "count-mlp-F4-ce", "deep-sets-F4-ce",
                   "deep-sets-full-F4-ce")


def sample_rows(paths, sizes, seed):
    lengths = []
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            lengths.append(len(shard["game"]))
    offsets = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))
    total = int(offsets[-1])
    count = max(sizes)
    if total < count:
        raise ValueError(f"benchmark requires {count} observed decisions, only {total} available")
    points = np.random.default_rng(seed).choice(total, size=count, replace=False)
    owner = np.searchsorted(offsets[1:], points, side="right")
    samples = {}
    for shard_id in np.unique(owner):
        locations = np.flatnonzero(owner == shard_id)
        local = points[locations] - offsets[shard_id]
        with np.load(paths[shard_id], allow_pickle=False) as shard:
            for field in INPUT_FIELDS:
                chunk = shard[field][local]
                if field not in samples:
                    samples[field] = np.empty((count, *chunk.shape[1:]), dtype=chunk.dtype)
                samples[field][locations] = chunk
    return samples, sizes, total


def records_at_size(rows, size):
    return {k: v[:size] for k, v in rows.items()}


class Pipeline:
    def __init__(self, model, device):
        self.model = model
        self.spec = model.spec
        self.device = device

    def transfer(self, rows):
        spec, device = self.spec, self.device
        public = torch.from_numpy(rows["public"]).to(device, dtype=torch.float32)
        attack = (torch.from_numpy(rows["attack"]).to(device, dtype=torch.float32)
                  if spec.attack else public.new_zeros((len(public), spec.attack_width)))
        if not spec.own:
            return public, None, None, attack
        codes = rows["cards"] if spec.private else rows["cards"][:, :1]
        cards = torch.from_numpy(codes.view(np.int16)).to(device, dtype=torch.long)
        if not spec.private:
            cards = cards.expand(-1, 2, -1)
        learned = torch.from_numpy(rows["learned_public"].view(np.int16)).to(device, dtype=torch.long)
        return public, cards, learned, attack

    def prepare(self, rows, *, static_projection=None):
        return self.model.features(*self.transfer(rows), static_projection=static_projection)

    def predict(self, features):
        output = self.model.predict_features(features)
        if self.spec.objective == "ce":
            output = output.softmax(1)
        return output.cpu().numpy()


def cache_parity(pipeline, rows, sizes):
    device = pipeline.device
    synchronize(device)
    started = perf_counter()
    table = pipeline.model.static_projection()
    synchronize(device)
    setup = perf_counter() - started
    errors = {}
    for size in sizes:
        subset = records_at_size(rows, size)
        raw = pipeline.predict(pipeline.prepare(subset))
        cached = pipeline.predict(pipeline.prepare(subset, static_projection=table))
        np.testing.assert_allclose(raw, cached, atol=2e-6, rtol=2e-6)
        errors[str(size)] = float(np.max(np.abs(raw - cached)))
    return {"table": table, "table_bytes": table.numel() * table.element_size(),
            "setup_seconds": setup, "max_abs_output_error_by_batch": errors}


def synchronized_transfer(pipeline, rows):
    result = pipeline.transfer(rows)
    synchronize(pipeline.device)
    return result


def measure_model(pipeline, rows, sizes, repetitions, *, static_projection=None, include_host=True):
    batches = {}
    for size in sizes:
        subset = records_at_size(rows, size)
        make = partial(pipeline.prepare, subset, static_projection=static_projection)
        timing = measure_batches(make, pipeline.predict, repetitions, pipeline.device)
        if include_host:
            timing["host_to_model_inputs"] = timed(
                partial(synchronized_transfer, pipeline, subset), repetitions,
            )
        batches[str(size)] = timing
    return batches


def validate_sample(pipeline, rows):
    features = pipeline.prepare(rows)
    out = pipeline.predict(features)
    batch = len(features)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite benchmark sample values")
    if pipeline.spec.objective == "ce":
        if out.shape != (batch, 3) or (out < 0).any():
            raise ValueError("invalid benchmark class predictions")
        np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=2e-6)
    elif out.shape != (batch,) or np.abs(out).max() > 1:
        raise ValueError("invalid bounded value predictions")
    return {"head_features": list(features.shape), "predictions": list(out.shape)}


def model_cases(manifest):
    return tuple(dict.fromkeys((*manifest["selected"].values(),
                                *(name for name in REPRESENTATIVES if name in manifest["models"]))))


def verify_inputs(paths, audit_path, manifest_path, selection_path):
    audit = json.loads(audit_path.read_bytes())
    audit_hash = sha_file(audit_path)
    manifest_hash = sha_file(manifest_path)
    selected_hash = None
    if selection_path.is_file():
        selection = json.loads(selection_path.read_bytes())
        if (selection["source_audit_sha256"], selection["model_manifest_sha256"]) != (audit_hash, manifest_hash):
            raise ValueError("benchmark inputs differ from the frozen Validation selection")
        selected_hash = sha_file(selection_path)
    receipts = {record["update"]: record["sha256"] for record in audit["batches"]}
    for path in paths:
        if sha_file(path) != receipts.get(int(path.stem)):
            raise ValueError(f"benchmark shard differs from the extraction audit: {path.name}")
    return {"extraction_audit_sha256": audit_hash, "model_manifest_sha256": manifest_hash,
            "selection_sha256": selected_hash, "verified_shards": len(paths)}


def load_model(output, name, record, static, device):
    path = output / record["file"]
    if sha_file(path) != record["sha256"] or path.stat().st_size != record["size_bytes"]:
        raise ValueError(f"saved model {name} differs from its fitted-model record")
    spec = Spec(**record["spec"])
    model = make_model(spec, static)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.to(device).eval()
    parameters = sum(param.numel() for param in model.parameters())
    if parameters != record["parameters"]:
        raise ValueError(f"saved model {name} differs from its declared parameter count")
    return Pipeline(model, device), {
        "file": record["file"], "file_bytes": record["size_bytes"], "parameters": parameters,
        "spec": record["spec"], "fit_seconds": record["fit_seconds"],
    }


@torch.inference_mode()
def run_benchmark(args):
    started = perf_counter()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the requested benchmark process")
    manifest_path = args.output / "model-manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    shards = args.shards or args.output / "shards"
    paths = [shards / f"{update:06d}.npz" for update in range(args.test_start, args.test_end + 1)]
    if not paths:
        raise ValueError("benchmark update range is empty")
    provenance = verify_inputs(paths, shards.parent / "extraction-audit.json",
                               manifest_path, args.output / "selection.json")
    rows, sizes, population = sample_rows(paths, SIZES, seed=args.seed)
    static = make_static(load_catalog(args.catalog)).values
    repetitions = args.repetitions or (100 if device.type == "cuda" else 50)
    result = {
        "device": args.device,
        "available": True,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else cpu_name(),
        "threads": args.threads,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "updates": [args.test_start, args.test_end],
        "decision_population": population,
        "sample_seed": args.seed,
        "sample": "nested uniform sample of actual recorded decisions across the requested update window",
        **provenance,
        "memory_initial": rss_stats(),
        "feature_scope": "compact host rows through transfer, current Count or masked learned card "
                         "aggregation, and public/attack feature assembly",
        "prediction_scope": "final model head, softmax for CE, and synchronous CPU return",
        "cache_scope": "first static card affine only; dynamic card state, masks and game state "
                       "are assembled every call",
        "memory_scope": "process host RSS and CUDA Torch allocator only; incremental CUDA by "
                        "batch excludes model/static table baseline allocation",
        "input_boundary": "the benchmark begins with certified compact host rows and ends with "
                          "host predictions; integrated PPO collection is not measured",
        "warmup_calls_per_stage": 5,
        "models": {},
    }
    for name in model_cases(manifest):
        pipeline, entry = load_model(args.output, name, manifest["models"][name], static, device)
        entry["validated_sample_shapes"] = validate_sample(pipeline, rows)
        entry["memory_resident"] = rss_stats()
        entry["batches"] = measure_model(pipeline, rows, sizes, repetitions)
        if pipeline.spec.family == "deep-sets":
            cache = cache_parity(pipeline, rows, sizes)
            entry["cached"] = cache
            table = cache.pop("table")
            cache["batches"] = measure_model(
                pipeline, rows, sizes, repetitions, static_projection=table, include_host=False,
            )
            del table
        entry["memory_after"] = rss_stats()
        result["models"][name] = entry
        ms = entry["batches"]["32"]["total"]["median_us"] / 1000
        print(f"{args.device} {name} batch 32 total median {ms:.3f} ms", flush=True)
        del pipeline
    result["memory_final"] = rss_stats()
    result["elapsed_seconds"] = perf_counter() - started
    write_json(args.output / f"benchmark-{args.device}.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--shards", type=Path)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--test-start", type=int, default=901)
    parser.add_argument("--test-end", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--repetitions", type=int)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    run_benchmark(args)


if __name__ == "__main__":
    main()
