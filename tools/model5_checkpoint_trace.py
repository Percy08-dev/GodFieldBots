"""Summarize separate CUDA traces and collection lifecycle diagnostics."""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import statistics
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any

from gf_common.domain import digest

Interval = tuple[float, float]


def merge(intervals: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        else:
            merged.append((start, end))
    return merged


def intersection(left: list[Interval], right: list[Interval]) -> list[Interval]:
    overlaps: list[Interval] = []
    i = j = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        x, y = right[j]
        start, end = max(a, x), min(b, y)
        if start < end:
            overlaps.append((start, end))
        if b <= y:
            i += 1
        else:
            j += 1
    return overlaps


def duration(intervals: list[Interval]) -> float:
    return sum(end - start for start, end in intervals)


def cuda_trace(path: Path) -> dict[str, Any]:
    kernels: dict[str, list[Interval]] = defaultdict(list)
    activity, h2d, cpu, launches = [], [], [], []
    labels: dict[str, list[Interval]] = defaultdict(list)
    document = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    for entry in json.loads(document)["traceEvents"]:
        if entry.get("ph") != "X":
            continue
        kind = entry.get("cat")
        start = float(entry["ts"])
        span = (start, start + float(entry["dur"]))
        if kind in ("kernel", "gpu_memcpy", "gpu_memset"):
            activity.append(span)
        if kind == "kernel":
            stream = entry["args"]
            kernels[f'{stream["device"]}:{stream["context"]}:{stream["stream"]}'].append(span)
        elif kind == "gpu_memcpy" and "HtoD" in entry["name"]:
            h2d.append(span)
        elif kind == "cpu_op":
            cpu.append(span)
        elif kind in ("cuda_runtime", "cuda_driver") and "Launch" in entry["name"]:
            launches.append(span)
        if kind == "user_annotation" and entry["name"].startswith("gf-replay-"):
            labels[entry["name"]].append(span)
    intervals = merge(activity)
    if not intervals:
        raise ValueError("trace contains no CUDA device activity")
    merged_kernels = {key: merge(value) for key, value in kernels.items()}
    kernel_union = merge([interval for stream in merged_kernels.values() for interval in stream])
    physical_overlap = merge([
        segment for first, second in itertools.combinations(merged_kernels.values(), 2)
        for segment in intersection(first, second)
    ])
    window = intervals[-1][1] - intervals[0][0]
    return {
        "trace": str(path), "time_unit": "microseconds", "cuda_active_window": window,
        "cuda_busy": duration(intervals), "cuda_idle": window - duration(intervals),
        "kernel_activity": duration(kernel_union), "kernels_by_stream": {key: len(value) for key, value in kernels.items()},
        "cross_stream_kernel_overlap": duration(physical_overlap),
        "kernel_h2d_overlap": duration(intersection(kernel_union, merge(h2d))),
        "cuda_activity_at_aten_host_op": duration(intersection(intervals, merge(cpu))),
        "cuda_activity_at_host_launch": duration(intersection(intervals, merge(launches))),
        "native_host_annotations": {key: {"count": len(value), "wall": duration(merge(value)),
            "cuda_activity_overlap": duration(intersection(intervals, merge(value)))} for key, value in labels.items()},
    }


def distribution(values: list[int]) -> dict[str, Any]:
    ordered = sorted(values)
    count = len(ordered)
    return {"samples": count, "mean_seconds": statistics.mean(ordered) / 1e9 if count else None,
            **{f"p{rank}_seconds": ordered[(rank * count + 99) // 100 - 1] / 1e9 if count else None
               for rank in (50, 95, 99)}}


def collections(directory: Path) -> list[dict[str, Any]]:
    runs = []
    for path in sorted(directory.glob("rust-player-phase-metrics-v1-*.json")):
        row = json.loads(path.read_bytes())
        games = list(row.get("native_game_lifecycle", {}).values())
        if not games:
            continue
        admissions = sorted(game["admitted_ns"] for game in games if "admitted_ns" in game)
        ack = sorted(game["terminal_storage_ack_ns"] for game in games if "terminal_storage_ack_ns" in game)
        sealed = row.get("collection_sealed_ns")
        started = sorted(game["joined_ns"] for game in games if "joined_ns" in game)
        terminals = [game["terminal_ns"] for game in games if "terminal_ns" in game]

        def elapsed(begin: str, end: str, games: list[Any] = games) -> list[int]:
            return [game[end] - game[begin] for game in games if begin in game and end in game]

        def first_after(events: list[int], prior: list[int]) -> list[int]:
            from bisect import bisect_right

            indices = ((instant, bisect_right(events, instant)) for instant in prior)
            return [events[index] - instant for instant, index in indices if index < len(events)]

        runs.append({
            "collection": row["scope"], "complete": row["complete"], "games_observed": len(games),
            "admission_to_join": distribution(elapsed("admitted_ns", "joined_ns")),
            "terminal_to_game_ack": distribution(elapsed("terminal_ns", "terminal_storage_ack_ns")),
            "terminal_to_next_join_observed": distribution(first_after(started, terminals)),
            "game_ack_to_next_admission_observed": distribution(first_after(admissions, ack)),
            "last_terminal_to_seal_seconds": ((sealed - max(terminals)) / 1e9
                                               if sealed is not None and terminals else None),
            "last_game_ack_to_seal_seconds": (sealed - ack[-1]) / 1e9 if sealed is not None and ack else None,
            "first_admission_monotonic_ns": admissions[0] if admissions else None,
            "seal_monotonic_ns": sealed,
        })
    return sorted(runs, key=lambda row: row["first_admission_monotonic_ns"] or 0)


def evaluation_handoffs(directory: Path, measured: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records = []
    for path in sorted(directory.glob("live-resume-*.json")):
        key = path.stem.removeprefix("live-resume-")
        resumed = json.loads(path.read_bytes())
        parked = json.loads((directory / f"live-park-{key}.json").read_bytes())
        retired = json.loads((directory / f"live-evaluation-{key}.json").read_bytes())
        if (resumed["boundary_sha256"] != digest(parked) or retired["boundary_sha256"] != digest(parked)
                or resumed["retirement_sha256"] != digest(retired) or parked["evaluation_id"] != key
                or retired["result"]["error"] is not None or not retired["result"]["cleanup_confirmed"]
                or not retired["evaluator_retirement"]["descendants_reaped"]):
            raise ValueError("evaluation timing requires its linked positive retirement and resume")
        end = struct.unpack(">d", bytes.fromhex(retired["retired_monotonic_bits"]))[0]
        start = struct.unpack(">d", bytes.fromhex(retired["started_monotonic_bits"]))[0]
        following = next((row for row in measured if row["collection"]["run_id"] == parked["run_id"]
            and row["collection"]["invocation_id"] == parked["invocation_id"]
            and row["first_admission_monotonic_ns"] is not None
            and row["first_admission_monotonic_ns"] / 1e9 >= end), None)
        records.append({"evaluation_id": key, "generation": parked["generation"],
            "supervised_evaluation_seconds": end - start,
            "next_collection_batch_id": following["collection"]["batch_id"] if following else None,
            "retirement_to_next_game_admission_seconds": (following["first_admission_monotonic_ns"] / 1e9 - end
                                                           if following else None)})
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", nargs="*", type=Path)
    parser.add_argument("--diagnostics", type=Path)
    parser.add_argument("--live-supervision-dir", type=Path)
    args = parser.parse_args()
    if args.cuda is None and args.diagnostics is None:
        parser.error("supply a CUDA trace or diagnostics directory")
    if args.live_supervision_dir is not None and args.diagnostics is None:
        parser.error("evaluation handoff measurement requires collection diagnostics")
    report = {}
    if args.cuda is not None:
        report["cuda"] = [cuda_trace(path) for path in args.cuda]
    if args.diagnostics is not None:
        report["collections"] = collections(args.diagnostics)
        if args.live_supervision_dir is not None:
            report["live_evaluation_handoffs"] = evaluation_handoffs(args.live_supervision_dir, report["collections"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
