"""Compare one and two CUDA streams on the same observed W8 Eager groups."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gf_models.rust_player import RustPlayerInference, _sample_prepared_cpu, _score_eager_group
from gf_models.rust_player_batch import BatchEstimate, BatchShape, pack_native_rows
from gf_models.rust_player_sequence import SequenceState, pending_step_bytes, temporal_scratch
from gf_models.structured_config import temporal_window_size, uses_padded_event_lengths
from gf_models.torch_runtime import serialized_torch
from tools.model5_checkpoint_replay import (
    answer_file,
    compare_answers,
    preload,
    publish_replay_service,
)


@dataclass
class WorkGroup:
    checkpoint: str
    shape: BatchShape
    estimate: BatchEstimate
    scratch_bytes: int
    rows: list[Any]
    games: set[str]


def pair_groups(groups: list[WorkGroup]) -> list[list[WorkGroup]]:
    """Pair adjacent disjoint groups with independently resident weights and banks."""
    planned = []
    index = 0
    while index < len(groups):
        first = groups[index]
        pair = [first]
        if index + 1 < len(groups):
            following = groups[index + 1]
            if (first.checkpoint != following.checkpoint and first.games.isdisjoint(following.games)):
                pair.append(following)
        planned.append(pair)
        index += len(pair)
    return planned


def work_groups(batch_file: Path, waves: list[Any], service: RustPlayerInference) -> list[WorkGroup]:
    rows_by_key = {key: (key, identity, row, seed) for wave in waves
                   for key, identity, row, _, seed in wave}
    groups = []
    for batch in json.loads(batch_file.read_bytes()):
        by_shape: dict[Any, list[Any]] = {}
        for key in batch:
            item = rows_by_key.pop(tuple(key))
            _, identity, row, _ = item
            checkpoint = identity["checkpoint"]
            geometry, _ = service._sequence_groups[checkpoint]
            shape = geometry.shape(row["candidate_count"], row["event_length"])
            by_shape.setdefault((checkpoint, shape), []).append(item)
        for (checkpoint, shape), rows in by_shape.items():
            estimate, _ = service._sequence_groups[checkpoint][1][shape]
            model = service.registry.networks[checkpoint].config
            temporal, _ = temporal_scratch(model, rows=shape.rows, position=0, grouped=True)
            groups.append(WorkGroup(checkpoint, shape, estimate, temporal,
                                    rows, {identity["game"] for _, identity, _, _ in rows}))
    if rows_by_key:
        raise ValueError("observed Native batch file lacks part of the fixed inference tape")
    return groups


def run_lanes(torch: Any, service: RustPlayerInference, workload: list[list[WorkGroup]],
              streams: list[Any], *, record: bool = False) -> tuple[dict[str, Any], dict[Any, Any]]:
    account = service.device_account
    stream_count = len(streams)
    sequence = SequenceState()
    rngs: dict[Any, bytes] = {}
    answers: dict[Any, Any] = {}
    group_counts: Counter[Any] = Counter()
    durations = []
    n_decisions = 0
    model = service.registry.networks[workload[0][0].checkpoint].config
    pooling = uses_padded_event_lengths(model)
    pending = pending_step_bytes(model)
    if temporal_window_size(model) != 8:
        raise ValueError("W8 Eager profile required")
    planned_gpu_peak = max(sum(group.estimate.peak_bytes + group.scratch_bytes
                               for group in pair) + pending * len(pair[-1].rows) * (len(pair) - 1)
                           for pair in workload)
    dual = sum(len(pair) == 2 for pair in workload)
    if not dual:
        raise ValueError("no independent adjacent groups to exercise the second lane")
    torch.cuda.synchronize(service.device)
    torch.cuda.reset_peak_memory_stats(service.device)
    reserved_before = torch.cuda.memory_reserved(service.device)
    started = time.perf_counter()
    with serialized_torch(), torch.inference_mode():
        for pair in workload:
            tick = time.perf_counter()
            held = account.begin_batch(
                sum(group.estimate.peak_bytes + group.scratch_bytes for group in pair)
                + pending * len(pair[-1].rows) * (len(pair) - 1), owner=service,
            )
            submitted: list[list[Any]] = []
            held.references = submitted
            try:
                # Both modes pack and launch both groups before consuming results.
                # Each group owns its CPU, input, provisional history and output.
                for lane, group in enumerate(pair):
                    stream = streams[lane % stream_count]
                    network = service.registry.networks[group.checkpoint]
                    packed = pack_native_rows([row for _, _, row, _ in group.rows],
                                              group.estimate.inputs, pooling=pooling)
                    host = {dtype: torch.from_numpy(bank).pin_memory()
                            for dtype, bank in packed.banks.items()}
                    steps = [sequence.stage(row, identity, network) for _, identity, row, _ in group.rows]
                    # Keep original roots through any launch or transfer failure.
                    device: dict[Any, Any] = {}
                    launch: list[Any] = [stream, host, device, steps]
                    submitted.append(launch)
                    with torch.cuda.stream(stream):
                        for dtype, bank in host.items():
                            device[dtype] = bank.to(service.device, non_blocking=True)
                        inputs = packed.inputs.views(device)
                        logs, probabilities, values = _score_eager_group(network, inputs, steps)
                        combined = torch.cat((logs, probabilities, values[:, None]), dim=1)
                        launch.append(combined)
                for group, (stream, _, _, steps, combined) in zip(pair, submitted, strict=True):
                    with torch.cuda.stream(stream):
                        output = combined.to("cpu", non_blocking=False)
                    for index, (key, _, row, seed) in enumerate(group.rows):
                        count = row["candidate_count"]
                        width = group.shape.candidates
                        sample, state = _sample_prepared_cpu(output[index, width:width + count],
                            state=rngs.get(key[:2]), seed=seed, runtime=service.runtime)
                        rngs[key[:2]] = state
                        if record:
                            answers[key] = (output[index, :count].numpy(), float(output[index, -1]),
                                            sample, hashlib.sha256(state).hexdigest())
                    sequence.accept(steps, [True] * len(steps))
                    n_decisions += len(group.rows)
                    group_counts[f"{group.shape.rows}x{group.shape.candidates}x{group.shape.events}"] += 1
                # The ordered blocking copies fenced both separate streams.
                del stream, host, device, steps, launch, inputs, logs, probabilities, values, combined
                submitted.clear()
                held.references = None
                held.complete()
            except BaseException as exc:
                held.fail(exc, references=submitted)
                torch.cuda.synchronize(service.device)
                raise
            durations.append(time.perf_counter() - tick)
    elapsed = time.perf_counter() - started
    return {
        "seconds": elapsed, "decisions": n_decisions, "decisions_per_second": n_decisions / elapsed,
        "scoring_group_shapes": dict(group_counts), "groups": sum(group_counts.values()), "pairs": dual,
        "compute_stream_count": stream_count, "max_groups_submitted_before_result": 2,
        "max_modeled_total_cuda_temporary_bytes": planned_gpu_peak,
        "maximum_cuda_allocated_bytes": torch.cuda.max_memory_allocated(service.device),
        "maximum_cuda_reserved_bytes": torch.cuda.max_memory_reserved(service.device),
        "cuda_reserved_before_bytes": reserved_before,
        "mean_pair_or_single_seconds": statistics.mean(durations),
    }, answers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--numeric", required=True, type=Path)
    parser.add_argument("--originals", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--observed", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    args.versions = 2
    args.output.mkdir()
    config, network, aliases, waves, source = preload(args)
    torch, service = publish_replay_service(config, network, aliases, "cuda:0")
    service.bind_collection(tuple(aliases), game_concurrency=config.runtime["game_concurrency"],
        max_batch_size=config.runtime["max_batch_size"], scheduled_sequence_seats=len(waves[0]))
    batch_file = args.observed / "native_batches.json"
    workload = pair_groups(work_groups(batch_file, waves, service))
    streams = [torch.cuda.Stream(device=service.device) for _ in range(2)]
    cold = {}
    qualification = {}
    for count in (1, 2):
        cold[count], answers = run_lanes(torch, service, workload, streams[:count], record=True)
        saved = args.output / f"answers-{count}.npz"
        answer_file(saved, answers)
        qualification[count] = compare_answers(args.observed / "answers.npz", saved)
    parity = compare_answers(args.output / "answers-1.npz", args.output / "answers-2.npz")
    results = [{"streams": count, **run_lanes(torch, service, workload, streams[:count])[0]}
               for count in (1, 2, 2, 1, 1, 2)]
    if args.profile:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA]) as traced:
            run_lanes(torch, service, workload[:24], streams)
        traced.export_chrome_trace(str(args.output / "streams-2-chrome.json"))
    report = {
        **source, "checkpoint_identities": aliases, "observed_batches_sha256": hashlib.sha256(batch_file.read_bytes()).hexdigest(),
        "cold": cold, "alternating": results, "qualification_against_production_eager": qualification,
        "one_and_two_stream_parity": parity, "device": torch.cuda.get_device_name(service.device),
        "scope": "fixed observed Native batch groups; no simulator, Native enqueue, training, or publication in interval",
    }
    with (args.output / "report.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    service.end_collection()


if __name__ == "__main__":
    main()
