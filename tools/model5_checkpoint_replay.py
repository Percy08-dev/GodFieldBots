"""Measure frozen W8 requests through the production Native formation and W8 scoring paths."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import statistics
import time
from contextlib import closing, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from gf_cli.hpo_config import RustPPODataCampaign, load_hpo_config
from gf_common.performance_metrics import Histogram
from gf_common.rust_player import BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE
from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as LAYOUT
from gf_models.pt import read_pt
from gf_models.rust_player import RustPlayerInference
from gf_models.rust_player_batch import BatchInputs, BatchShape
from gf_models.rust_player_device import CudaCheckpointProfile, RustPlayerDeviceAccount
from gf_models.sharded_arrays import read_json_with_digest, rollout_manifest_path
from gf_models.structured_network import make_network
from gf_models.torch_runtime import torch_runtime
from tools.model5_fixed_inference import replay_rows


def source_schedule(database: Path, snapshot: str, policy: str) -> tuple[dict[Any, int], dict[str, Any]]:
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro&immutable=1", uri=True)) as db:
        row = db.execute("SELECT data, sha256 FROM controls WHERE name = 'manifest.json'").fetchone()
    if row is None or hashlib.sha256(row[0]).hexdigest() != row[1]:
        raise ValueError("Originals collection manifest hash missing or invalid")
    manifest = json.loads(row[0])
    if manifest["status"] != "complete" or manifest["snapshot_identity"] != snapshot:
        raise ValueError("sealed Numeric and Originals refer to different collections")
    seeds = {
        (game["episode_id"], viewer): seed
        for pair in manifest["schedule"]
        for game in pair["episodes"]
        for viewer, (version, seed) in enumerate(zip(game["policies"], game["sampling_seeds"], strict=True), 1)
        if version == policy
    }
    return seeds, {
        "originals_manifest_sha256": row[1],
        "source_bots_revision": manifest["bots_revision"],
        "simulator_revision": manifest["simulator_revision"],
        "journal_schema_version": manifest["journal_schema_version"],
        "candidate_codec": manifest["candidate_codec"],
    }


def preload(args: argparse.Namespace) -> tuple[Any, Any, Any, list[Any], dict[str, Any]]:
    config = load_hpo_config(args.config).config
    if not isinstance(config, RustPPODataCampaign):
        raise TypeError("fixed checkpoint replay requires a Native HPO6 campaign configuration")
    runtime = config.runtime
    if runtime["inference_recipe"] != BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE:
        raise ValueError("fixed checkpoint comparison needs the published Model5 W8 recipe")
    binding = replace(config.inference, device="cpu")
    network = make_network(config.model, config.learning_seeds[0], binding, layout=LAYOUT).eval()
    manifest, checkpoint = read_json_with_digest(args.checkpoint / "inference.json")
    numeric, _ = read_json_with_digest(rollout_manifest_path(args.numeric))
    policy = numeric["policy_version"]
    if policy.split("-")[-2] != checkpoint or manifest["architecture_identity"] != numeric["architecture_identity"]:
        raise ValueError("replay inputs do not bind the original scoring checkpoint")
    network.load_state_dict(read_pt(args.checkpoint, "weights", manifest["weights"], verify_hashes=True), strict=True)
    source_hash, episodes = replay_rows(args.numeric, network)
    seeds, originals = source_schedule(args.originals, numeric["snapshot_identity"], policy)
    if sum(len(rows) for rows in episodes) != numeric["selection"]["collected_decisions"]:
        raise ValueError("replay requires full participant decision sequences")
    aliases = [checkpoint]
    if args.versions == 2:
        aliases.append(hashlib.sha256(b"model5-identical-weights-replay-v1" + bytes.fromhex(checkpoint)).hexdigest())
    wave_count = max(map(len, episodes))
    waves: list[list[Any]] = [[] for _ in range(wave_count)]
    positions = config.model.max_positions
    fields = {f.name: f.dtype for f in BatchInputs.compile(BatchShape(1, 1, 0),
        positions=positions, layout=LAYOUT).fields if f.name not in ("last_event", "mask")}
    for slot, rows in enumerate(episodes):
        if not rows:
            continue
        current = aliases[slot % len(aliases)]
        for index, row in enumerate(rows):
            identity = row["identity"]
            key = (identity["game"], identity["player"], identity["request"])
            if row["inputs"].keys() != fields.keys():
                raise ValueError("replay row fields differ from the production scoring contract")
            row["inputs"] = {name: np.ascontiguousarray(value, dtype=fields[name])
                             for name, value in row["inputs"].items()}
            lengths = (row["inputs"]["references"].reshape(-1, positions) != 18).sum(axis=1)
            offsets = [0, *(int(x) for x in lengths.cumsum())]
            waves[index].append((key, dict(identity, checkpoint=current), row, offsets, seeds[key[:2]]))
    return config, network, aliases, waves, originals | {
        "checkpoint_manifest_sha256": checkpoint, "weights_sha256": manifest["weights"]["sha256"],
        "numeric_manifest_sha256": source_hash, "numeric_schema_version": numeric["schema_version"],
        "collection_games": len(episodes), "learning_seed": config.learning_seeds[0],
    }


def quantiles(data: dict[str, Any]) -> dict[str, Any]:
    hist = Histogram()
    hist.count, hist.counts, hist.overflow = data["count"], data["counts"], data["overflow_count"]
    return {
        "samples": hist.count, "mean_ns": data["sum_seconds"] * 1e9 / hist.count if hist.count else None,
        **{f"p{rank}_ns_bounds": hist.quantile_bounds(rank, 100) for rank in (50, 95, 99)},
    }


def run(
    service: RustPlayerInference, aliases: list[str], waves: list[list[Any]], runtime: dict[str, Any],
    *, record: bool = False, profiler: Any = None, profile_batches: int = 0,
) -> tuple[dict[str, Any], dict[Any, Any], list[Any]]:
    import gf_native

    capacity, width = runtime["game_concurrency"], runtime["max_batch_size"]
    dispatcher = gf_native.PlayerInferenceDispatcher._new_numeric_replay(
        capacity, width, runtime["formation_wait_ms"], service.runtime, len(aliases) > 1,
    )
    scope = b'{"phase":"collection","batch_id":"fixed-w8-replay"}'
    service.bind_collection(tuple(aliases), game_concurrency=capacity, max_batch_size=width,
        scheduled_sequence_seats=len(waves[0]))
    service.begin_collection_metrics()
    before = service.timings.copy()
    dispatcher.measurement_begin(scope)
    answers: dict[Any, Any] = {}
    exported = []
    launch_waiting = []
    last_wave = {key[:2]: index for index, wave in enumerate(waves) for key, *_ in wave}
    enqueued = 0.0
    served = 0
    point = time.monotonic()
    deadline = point + 600
    profile_on = profiler is not None

    def span(name: str) -> Any:
        if profile_on:
            import torch

            return torch.profiler.record_function(name)
        return nullcontext()

    try:
        for index, wave in enumerate(waves):
            tick = time.monotonic()
            handles = {}
            with span("gf-replay-admit-wave"):
                for key, identity, row, offsets, seed in wave:
                    token = dispatcher._enqueue_numeric_replay(
                        json.dumps(dict(identity, deadline=deadline)).encode(), row["inputs"],
                        row["event_start"], row["event_end"], offsets, seed,
                    )
                    handles[key] = token
            enqueued += time.monotonic() - tick
            while handles:
                tick = time.monotonic()
                with span("gf-replay-next-native-batch"):
                    batch = dispatcher.next_work(deadline)
                launch_waiting.append(time.monotonic() - tick)
                with span("gf-replay-score-production-w8"):
                    rows, pending = service.evaluate_sequence(batch)
                with span("gf-replay-native-submit-and-accept"):
                    accepted = dispatcher.submit_rows(batch["batch_id"], rows)
                    if not all(accepted):
                        raise ValueError("Native rejected a replay row")
                    service.accept_sequence(pending, accepted)
                    batch_keys = []
                    for row in rows:
                        identity = json.loads(row["identity"])
                        key = (identity["game"], identity["player"], identity["request"])
                        result = dispatcher.wait_result(handles.pop(key), deadline)
                        if json.loads(result["identity"]) != identity or result["sample"] != row["sample"]:
                            raise ValueError("Native replay result identity or draw differs from submitted answer")
                        if record:
                            answers[key] = (result["logs"], result["value"], result["sample"],
                                            hashlib.sha256(row["next_state"]).hexdigest())
                            batch_keys.append(key)
                        if last_wave[key[:2]] == index:
                            service.retire_sequence_game((identity["run"], identity["trial"], identity["game"]))
                    if record:
                        exported.append(batch_keys)
                served += len(rows)
                if profile_on:
                    profiler.step()
                    profile_on = len(launch_waiting) < profile_batches
        elapsed = time.monotonic() - point
        metrics = json.loads(dispatcher.measurement_end(scope))
        inference = service.end_collection_metrics()
    finally:
        dispatcher.close()
        service.settle_joined_sequence_service(dispatcher=dispatcher)
    queue = metrics["native_checkpoint_queues"]
    queue["checkpoints"] = {
        key: {**part, "wait_summary": quantiles(part["wait"])}
        for key, part in queue["checkpoints"].items()
    }
    n_batches = len(launch_waiting)
    return {
        "seconds": elapsed, "decisions": served, "decisions_per_second": served / elapsed,
        "native_batches": n_batches, "native_batch_sizes": metrics["batch_rows"]["batch_size_counts"],
        "native_checkpoint_queues": queue, "peak_admitted_rows": max(map(len, waves)),
        "max_concurrent_scoring_groups": 1, "waves": len(waves),
        "admission_seconds": enqueued, "native_dequeue_seconds": sum(launch_waiting),
        "native_dequeue_mean_seconds": statistics.mean(launch_waiting),
        "production_scoring": inference,
        "scoring_host_seconds": {name: value - before[name] for name, value in service.timings.items()},
    }, answers, exported


def answer_file(output: Path, answers: dict[Any, Any]) -> None:
    ordered = sorted(answers)
    values = [answers[key] for key in ordered]
    lengths = [len(entry[0]) for entry in values]
    np.savez_compressed(
        output, keys=np.array([json.dumps(key) for key in ordered]), lengths=lengths,
        logs=np.concatenate([entry[0] for entry in values]), values=[entry[1] for entry in values],
        samples=[entry[2] for entry in values], rng=[entry[3] for entry in values],
    )


def compare_answers(a: Path, b: Path) -> dict[str, Any]:
    with np.load(a) as left, np.load(b) as right:
        for field in ("keys", "lengths", "samples", "rng"):
            np.testing.assert_array_equal(left[field], right[field], err_msg=field)
        for field in ("logs", "values"):
            np.testing.assert_allclose(left[field], right[field], rtol=1e-5, atol=1e-5, err_msg=field)
        return {"rows": len(left["keys"]), "sample_and_rng_exact": True,
                "max_log_probability_difference": float(np.max(np.abs(left["logs"] - right["logs"]))),
                "max_value_difference": float(np.max(np.abs(left["values"] - right["values"])))}


def publish_replay_service(config: Any, network: Any, aliases: list[str],
                           device: str) -> tuple[Any, RustPlayerInference]:
    torch = torch_runtime(device)
    if device != "cpu":
        profile = CudaCheckpointProfile(config.model, config.inference, layout=LAYOUT)
        account = RustPlayerDeviceAccount.serving_only(profile, global_bytes=config.operating.managed_cuda_bytes)
    else:
        account = None
    service = RustPlayerInference(device=device, cache_entries=len(aliases),
        cache_weight_bytes=len(aliases) * sum(p.numel() * p.element_size() for p in network.parameters()),
        device_account=account, inference_recipe=BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE)
    for identity in aliases:
        service.publish(network, identity)
    modules = [service.registry.networks[identity] for identity in aliases]
    storage = [{v.untyped_storage().data_ptr() for v in m.parameters()} for m in modules]
    if len(modules) == 2 and (modules[0] is modules[1] or not storage[0].isdisjoint(storage[1])):
        raise ValueError("comparison requires independently resident module storage")
    return torch, service


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--numeric", required=True, type=Path)
    parser.add_argument("--originals", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--versions", required=True, choices=(1, 2), type=int)
    parser.add_argument("--device", default="cuda:0", choices=("cpu", "cuda:0"))
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--repetitions", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory already exists")
    if args.repetitions < 1 or (args.profile is not None and args.device == "cpu"):
        parser.error("positive repetition count and CUDA for profiling required")
    start = time.monotonic()
    config, network, aliases, waves, source = preload(args)
    prepared = time.monotonic()
    torch, service = publish_replay_service(config, network, aliases, args.device)
    published = time.monotonic()
    args.output.mkdir()
    cold, answers, groups = run(service, aliases, waves, config.runtime, record=True)
    answer_file(args.output / "answers.npz", answers)
    (args.output / "native_batches.json").write_text(json.dumps(groups) + "\n")
    checked = compare_answers(args.reference, args.output / "answers.npz") if args.reference else None
    report = {
        **source, "checkpoint_identities": aliases, "checkpoint_modules_distinct": True, "profiled": False,
        "scope": "fixed decision-depth waves, no simulator, training, or publication in measured interval",
        "load_seconds": prepared - start, "service_and_publication_seconds": published - prepared,
        "configured_game_concurrency": config.runtime["game_concurrency"],
        "native_batch_width": config.runtime["max_batch_size"], "formation_wait_ms": config.runtime["formation_wait_ms"],
        "device": args.device, "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
        "cuda_name": torch.cuda.get_device_name(args.device) if args.device != "cpu" else None,
        "cold_scoring": cold, "parity": checked,
        "warm_scoring": [run(service, aliases, waves, config.runtime)[0] for _ in range(args.repetitions)],
    }
    if args.profile is not None:
        profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA], schedule=torch.profiler.schedule(wait=0, warmup=0, active=24, repeat=1),
            on_trace_ready=lambda result: result.export_chrome_trace(str(args.profile)))
        with profiler:
            run(service, aliases, waves, config.runtime, profiler=profiler, profile_batches=24)
        report["profile_artifact"] = str(args.profile)
    with (args.output / "report.json").open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
