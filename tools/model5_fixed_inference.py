"""Replay sealed learner inputs as fixed-width Eager inference on one device."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from collections import defaultdict
from itertools import batched, pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from gf_cli.hpo_config import load_hpo_config
from gf_common.domain import ContractError
from gf_common.rust_ppo_source import (
    NATIVE_HPO_ROLLOUT_SCHEMA,
    NATIVE_ROLLOUT_SCHEMA,
    native_rollout_schema,
)
from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as LAYOUT
from gf_models.pt import read_pt, unpack_rollout
from gf_models.rust_player import _sample_prepared_cpu, sampling_runtime_identity
from gf_models.rust_player_batch import (
    BatchGeometry,
    BatchInputs,
    pack_native_rows,
    score_batch_heads,
)
from gf_models.rust_player_sequence import SequenceState, grouped_step
from gf_models.sharded_arrays import read_json_with_digest, rollout_manifest_path
from gf_models.structured_config import (
    temporal_window_size,
    uses_padded_event_lengths,
    uses_parallel_window,
)
from gf_models.structured_learning import FRAME_FIELDS
from gf_models.structured_network import make_network
from gf_models.torch_runtime import torch_runtime


def replay_rows(directory: Path, network: Any) -> tuple[str, list[list[dict[str, Any]]]]:
    manifest, physical_digest = read_json_with_digest(rollout_manifest_path(directory))
    schema = manifest.get("schema_version")
    native = "ppo_source" in manifest or schema in (7, 8, NATIVE_ROLLOUT_SCHEMA, NATIVE_HPO_ROLLOUT_SCHEMA)
    if native:
        schema = native_rollout_schema(manifest, hpo="selection" in manifest)
    compact = schema in (NATIVE_ROLLOUT_SCHEMA, NATIVE_HPO_ROLLOUT_SCHEMA)
    arrays = unpack_rollout(read_pt(directory, "rollout", manifest["data"], verify_hashes=True))
    derived = {"opponent_mask", "card_category_suffix", "card_order"}
    episodes = []
    for owner, episode in enumerate(manifest["episodes"]):
        rows = []
        for index, frame in enumerate(episode["frames"]):
            if compact:
                token, events = f"e.{owner}.f.{index}", f"e.{owner}.event-tokens.{index}"
            else:
                token, events = frame["token_prefix"], frame["event_token_prefix"]
            if native and not compact and (token, events) != (f"e.{owner}.f.{index}", f"e.{owner}.event-tokens.{index}"):
                raise ContractError("frame/token ownership path mismatch")
            saved = SimpleNamespace(**{
                name: arrays[f"{events if name.startswith('interval_') else token}.{name}"]
                for name in FRAME_FIELDS if name not in derived
            })
            inputs = {name: network._frame_operand_values(saved, name) for name in FRAME_FIELDS}
            for name in ("interval_numerics", "interval_present", "interval_categories"):
                width = len(LAYOUT.event_categories if name == "interval_categories" else LAYOUT.event_numeric_fields)
                inputs[name] = inputs[name].reshape(-1, width)
            inputs.update({name: arrays[f"{token}.candidate.{name}"]
                           for name in ("kinds", "targets", "numerics", "present")})
            offsets = arrays[f"{token}.candidate.offsets"]
            slots = arrays[f"{token}.candidate.slots"]
            references = np.full((len(inputs["kinds"]), network.config.max_positions), 18, np.int64)
            for candidate, (start, stop) in enumerate(pairwise(offsets)):
                references[candidate, :stop - start] = slots[start:stop]
            inputs["references"] = references
            rows.append({
                "inputs": inputs, "candidate_count": len(inputs["kinds"]),
                "event_length": len(inputs["interval_numerics"]),
                "event_start": frame["interval_start"], "event_end": frame["boundary"]["end"],
                "identity": {
                    "run": "replay", "trial": "replay", "game": frame["episode"],
                    "player": frame["actor"], "epoch": 0, "checkpoint": "replay",
                    "request": index, "revision": frame["revision"],
                },
            })
        episodes.append(rows)
    return physical_digest, episodes


def replay_schedule(episodes: list[list[dict[str, Any]]], geometry: BatchGeometry, *, positions: int) -> list[Any]:
    schedule: list[Any] = []
    for offset in range(max(map(len, episodes))):
        groups: dict[Any, list[Any]] = defaultdict(list)
        for episode in episodes:
            if offset < len(episode):
                row = episode[offset]
                groups[geometry.shape(row["candidate_count"], row["event_length"])].append(row)
        for shape, rows in groups.items():
            inputs = BatchInputs.compile(shape, positions=positions, layout=LAYOUT)
            schedule.extend((inputs, list(chunk)) for chunk in batched(rows, shape.rows))
    return schedule


def benchmark(network: Any, torch: Any, schedule: list[Any], *, seed: int,
              cuda_events: bool = False) -> dict[str, Any]:
    sequences = SequenceState()
    window = temporal_window_size(network.config)
    parallel = uses_parallel_window(network.config)
    rngs: dict[str, bytes] = {}
    shape_counts: dict[str, int] = defaultdict(int)
    stages: dict[str, float] = defaultdict(float)
    device_stages: dict[str, float] = defaultdict(float)
    durations = []
    decisions = candidates = events = candidate_slots = event_slots = 0
    runtime = sampling_runtime_identity()
    if torch.device(network.device).type == "cuda":
        torch.cuda.synchronize(network.device)
        torch.cuda.reset_peak_memory_stats(network.device)
    start = time.perf_counter()
    with torch.no_grad():
        for blueprint, rows in schedule:
            tick = time.perf_counter()
            packed = pack_native_rows(rows, blueprint, pooling=uses_padded_event_lengths(network.config))
            after_pack = time.perf_counter()
            roots: dict[Any, Any] = {}
            if cuda_events:
                timing = [torch.cuda.Event(enable_timing=True) for _ in range(7)]
                timing[0].record()
            raw = packed.transfer(device=str(network.device), roots=roots)
            after_transfer = time.perf_counter()
            if cuda_events:
                timing[1].record()
            context, cards = network._encode_frame_operands(None, raw.__getitem__,
                                                           fixed_event_indices=raw["last_event"])
            if cuda_events:
                timing[2].record()
            actor = network._prepare_batched_actor(raw, cards, project_single_chunk=True) if parallel else None
            if cuda_events:
                timing[3].record()
            pending = []
            if window is not None:
                pending = [sequences.stage(row, row["identity"], network) for row in rows]
                context = grouped_step(network, context, pending)
            if cuda_events:
                timing[4].record()
            logs, probabilities, values = score_batch_heads(network, raw, context, cards, actor_operands=actor)
            if cuda_events:
                timing[5].record()
            width = logs.shape[1]
            ewidth = raw["interval_numerics"].shape[1]
            output = torch.cat((logs, probabilities, values[:, None]), dim=1).to("cpu", non_blocking=False)
            after_result = time.perf_counter()
            if cuda_events:
                timing[6].record()
                timing[6].synchronize()
                for index, label in enumerate(("h2d", "frames", "early_actor", "temporal", "heads", "d2h")):
                    device_stages[label] += timing[index].elapsed_time(timing[index + 1])
            for index, row in enumerate(rows):
                key = row["identity"]["game"]
                count = row["candidate_count"]
                _, rngs[key] = _sample_prepared_cpu(output[index, width:width + count],
                    state=rngs.get(key), seed=seed, runtime=runtime)
            if pending:
                sequences.accept(pending, [True] * len(rows))
            after_sample = time.perf_counter()
            stages["packing_seconds"] += after_pack - tick
            stages["blocking_h2d_seconds"] += after_transfer - after_pack
            stages["forward_and_blocking_d2h_seconds"] += after_result - after_transfer
            stages["cpu_sampling_and_acceptance_seconds"] += after_sample - after_result
            durations.append(after_sample - tick)
            shape_counts[f"{len(logs)}x{width}x{ewidth}"] += 1
            decisions += len(rows)
            candidates += sum(row["candidate_count"] for row in rows)
            events += sum(row["event_length"] for row in rows)
            candidate_slots += len(logs) * width
            event_slots += len(logs) * ewidth
    wall = time.perf_counter() - start
    quantiles = statistics.quantiles(durations, n=100, method="inclusive")
    return {
        "wall_seconds": wall, "decisions_per_second": decisions / wall, "decisions": decisions,
        "candidates": candidates, "events": events, "candidate_slots": candidate_slots, "event_slots": event_slots,
        "batches": len(schedule), "shapes": shape_counts, "host_timing": stages,
        "cuda_stage_milliseconds": device_stages if cuda_events else None,
        "batch_latency_seconds": {name: quantiles[index - 1] for name, index in
                                  (("p50", 50), ("p95", 95), ("p99", 99))},
        "peak_allocated_bytes": (torch.cuda.max_memory_allocated(network.device)
                                 if torch.device(network.device).type == "cuda" else None),
        "peak_reserved_bytes": (torch.cuda.max_memory_reserved(network.device)
                                if torch.device(network.device).type == "cuda" else None),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--numeric", type=Path, required=True, help="Sealed numeric rollout directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--cuda-events", action="store_true", help="Add a separate instrumented pass")
    parser.add_argument("--fine-buckets", action="store_true", help="Replay the original finite-window schedule")
    args = parser.parse_args()
    from dataclasses import asdict, replace

    config = load_hpo_config(args.config).config
    binding = replace(config.inference, device=args.device)
    rows = config.runtime["max_batch_size"]
    candidate_floor, event_floor = (1, 1) if args.fine_buckets else (64, 16)
    geometry = BatchGeometry(rows, binding.max_candidates, config.model.event.max_interval,
                             candidate_floor, event_floor)
    started = time.perf_counter()
    torch = torch_runtime(args.device)
    seed = config.learning_seeds[0]
    network = make_network(config.model, seed, binding, layout=LAYOUT).eval()
    if args.device != "cpu":
        torch.cuda.synchronize(args.device)
    initialize_seconds = time.perf_counter() - started
    source_hash, episodes = replay_rows(args.numeric, network)
    schedule = replay_schedule(episodes, geometry, positions=config.model.max_positions)
    report = {
        "scope": "fixed numeric replay, Eager bins, no simulator, queue or publication",
        "geometry": {"rows": rows, "candidate_floor": candidate_floor, "event_floor": event_floor},
        "source_sha256": source_hash, "seed": seed, "config": asdict(config.model),
        "parameters": sum(p.numel() for p in network.parameters()), "torch": torch.__version__,
        "compiled_cuda": torch.version.cuda, "device": args.device,
        "gpu": torch.cuda.get_device_name(args.device) if args.device != "cpu" else None,
        "python": platform.python_version(), "initialize_seconds": initialize_seconds,
        "cold": benchmark(network, torch, schedule, seed=seed),
        "warm": [benchmark(network, torch, schedule, seed=seed) for _ in range(args.repetitions)],
    }
    if args.cuda_events:
        if args.device == "cpu":
            parser.error("--cuda-events requires CUDA")
        report["diagnostic_cuda_events"] = benchmark(network, torch, schedule, seed=seed, cuda_events=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
