"""Test reuse of weight-independent window inputs with the same padded event extent."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from gf_models.structured_config import dimensions, packed_frame_tensor_bytes, temporal_window_size
from gf_models.structured_learning import PackedLearningWindow, pack_frames
from gf_training.hpo_update_planning import admit_execution_plan
from tools import model5_fixed_ppo as fixed

_FIELD = "prepared_parallel_window"


def _slab_bytes(value: PackedLearningWindow) -> int:
    return sum(tensor.nbytes for tensor in value.cpu_storage)


@contextmanager
def _install_inputs(learner: Any, rollout: Any, orders: list[list[int]], mode: str,
                    counters: dict[str, Any]) -> Iterator[None]:
    network, torch = learner.network, learner.torch
    config, layout = network.config, network.layout
    original_groups = fixed.execution.execution_groups
    original_encode = network._encode_frame_operands
    group_plans = {}
    frames_by_extent: dict[int, dict[int, Any]] = defaultdict(dict)
    width = learner.training.minibatch_size
    started = time.perf_counter()
    for order in orders:
        for offset in range(0, len(order), width):
            logical = tuple(order[offset:offset + width])
            planned = original_groups(learner, rollout, list(logical), fixed.SPEC)
            group_plans[logical] = planned
            for group in planned:
                plan = group.plan
                assert plan is not None and plan.history is not None and plan.staging is not None
                for chunk in plan.staging.suffix_chunks:
                    frames = [plan.history.frames[index] for index in chunk]
                    extent = max(len(frame.interval_numerics) for frame in frames)
                    frames_by_extent[extent].update((id(frame), frame) for frame in frames)
    counters["planning_seconds"] = time.perf_counter() - started
    counters["prepared_rows_possible"] = sum(len(owners) for owners in frames_by_extent.values())
    roots: dict[int, tuple[dict[int, int], tuple[Any, ...]]] = {}

    def measured_group(*args: Any, **kwargs: Any) -> Any:
        return group_plans[tuple(args[2])]

    def counted_pack(net: Any, frames: list[Any]) -> PackedLearningWindow:
        value = pack_frames(net, frames)
        counters["h2d_bytes"] += _slab_bytes(value)
        counters["h2d_calls"] += len(value.storage)
        return value

    def prepare() -> None:
        details = dimensions(config, layout=layout)
        # Fixed context excludes the joint-only existence column. Metadata
        # includes visible membership, slot presence, and possession position.
        row_widths = (details["frame"] - details["hand"] - 1,
                      18 * details["card_input"], 18 * (details["card_actor"] - config.card.output_size))
        row_sizes = (*(4 * value for value in row_widths), 18)
        charge = sum(sum(row_sizes) * len(frames) for frames in frames_by_extent.values())
        if max(len(frames) * max(row_sizes) for frames in frames_by_extent.values()) > config.resources.max_tensor_bytes:
            raise ValueError("fixed-input bank would exceed one tensor cap")
        free_device_bytes, _ = torch.cuda.mem_get_info(network.device)
        logical = min(learner._training_reservation_bytes, free_device_bytes)
        if charge >= logical:
            raise ValueError("fixed-input bank leaves no admitted learner capacity")
        learner._training_reservation_bytes = logical - charge
        for planned in group_plans.values():
            for group in planned:
                admit_execution_plan(group.plan, config, learner.binding,
                    reservation_bytes=learner._training_reservation_bytes, resident_bytes=rollout.resident_bytes)
        counters["bank_bytes"] = charge
        with torch.no_grad():
            for extent, owners in frames_by_extent.items():
                frames = list(owners.values())
                lookup = {key: index for index, key in enumerate(owners)}
                bank: tuple[Any, ...] | None = None
                for offset in range(0, len(frames), 16):
                    batch = frames[offset:offset + 16]
                    requested = packed_frame_tensor_bytes(config, layout, len(batch), extent)
                    if max(requested.values()) > config.resources.max_tensor_bytes:
                        raise ValueError("fixed-feature bank preparation exceeds one tensor cap")
                    raw = counted_pack(network, batch).operands
                    needed = extent - raw["interval_numerics"].shape[1]
                    if needed:
                        for key in ("interval_numerics", "interval_present", "interval_categories"):
                            raw[key] = torch.nn.functional.pad(raw[key], (0, 0, 0, needed))
                    arrays = network._prepare_packed_frame(raw.__getitem__, raw["event_lengths"])
                    if bank is None:
                        if tuple(array[0].nbytes for array in arrays) != row_sizes:
                            raise ValueError("prepared operands differ from admission geometry")
                        bank = tuple(torch.empty((len(frames), *array.shape[1:]), device=network.device,
                                                  dtype=array.dtype) for array in arrays)
                    for destination, value in zip(bank, arrays, strict=True):
                        destination[offset:offset + len(batch)].copy_(value)
                    counters["convert_calls"] += 1
                    counters["convert_rows"] += len(batch)
                assert bank is not None
                roots[extent] = lookup, bank
        learner.synchronize()

    def packed(net: Any, frames: list[Any]) -> PackedLearningWindow:
        if not roots:
            return counted_pack(net, frames)
        lengths = tuple(len(frame.interval_numerics) for frame in frames)
        lookup, bank = roots[max(lengths)]
        ids = torch.tensor([lookup[id(frame)] for frame in frames], device=network.device)
        counters["h2d_calls"] += 1
        counters["h2d_bytes"] += ids.nbytes
        counters["cache_reads"] += len(frames)
        data = tuple(array.index_select(0, ids) for array in bank)
        return PackedLearningWindow({_FIELD: data}, data, (), lengths, len(frames), 1)

    def encode(tokens: Any, raw: Any, **kwargs: Any) -> Any:
        if roots:
            return network._encode_prepared_frame(raw(_FIELD))
        return original_encode(tokens, raw, **kwargs)

    if mode == "bank":
        prepare()
    else:
        original_prepare = network._prepare_packed_frame

    def count_convert(raw: Any, lengths: Any) -> Any:
        counters["convert_calls"] += 1
        counters["convert_rows"] += lengths.numel()
        return original_prepare(raw, lengths)

    try:
        with (patch.object(fixed.execution, "execution_groups", measured_group),
              patch.object(fixed.execution, "pack_frames", packed),
              patch.object(network, "_encode_frame_operands", encode),
              patch.object(network, "_prepare_packed_frame",
                           network._prepare_packed_frame if mode == "bank" else count_convert)):
            yield
    finally:
        roots.clear()
        group_plans.clear()
        learner.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "policy", "output"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("positive repetitions required")
    source = fixed.ArchivedRun.read(args.source, {0, 1})
    policy = fixed.ArchivedRun.read(args.policy, {0})
    window = temporal_window_size(policy.model)
    if (window is None
            or policy.training != source.training or policy.config.actions != source.config.actions
            or policy.config.model.inference != source.config.model.inference
            or policy.model.event.aggregate_window != source.model.event.aggregate_window):
        parser.error("matching Parallel Window G0 and fixed tape contracts required")
    manifest, arrays, provenance = fixed.read_source(source, 1)
    rollout = fixed.checked_rollout(manifest, arrays, window)
    weights, checkpoint = fixed.initial_weights(policy)
    learner = fixed.fresh_learner(policy, "cuda:0", weights)
    torch = learner.torch
    signature = fixed.initial_state(learner)
    with fixed.packed_prefix(learner, "packed-eager"):
        rollout = rollout.with_frozen(fixed.frozen_predictions(learner, rollout, list(range(len(rollout)))))
    del learner
    rng = np.random.Generator(np.random.PCG64(policy.state["seed"]))
    orders = [rng.permutation(len(rollout)).tolist() for _ in range(policy.training.epochs)]
    results = []
    reference = None
    for repetition in range(args.repetitions):
        for mode in (("staged", "bank") if repetition % 2 == 0 else ("bank", "staged")):
            learner = fixed.fresh_learner(policy, "cuda:0", weights)
            if fixed.initial_state(learner) != signature:
                raise ValueError("initial weights or RNG changed")
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            counters = dict.fromkeys(("h2d_bytes", "h2d_calls", "convert_calls", "convert_rows", "bank_bytes",
                                      "cache_reads"), 0)
            start = time.perf_counter()
            with fixed.packed_prefix(learner, "packed-eager"), _install_inputs(learner, rollout, orders, mode, counters):
                learner._validate_singleton_capacity(rollout)
                prepared = time.perf_counter()
                metrics = learner._update_experimental(rollout, {"status": "replayed"}, prepared,
                                                       learner.network, fixed.SPEC, _singletons_checked=True)
                finish = time.perf_counter()
            if learner.shuffle.bit_generator.state != rng.bit_generator.state:
                raise ValueError("optimizer consumed a different schedule")
            row = {"mode": mode, "scope": "frame transfers; candidate path unchanged", "input": counters,
                   "total_seconds": time.perf_counter() - start, "setup_seconds": prepared - start,
                   "update_seconds": finish - prepared, "metrics": metrics,
                   "allocator_peak_allocated": torch.cuda.max_memory_allocated(),
                   "allocator_peak_reserved": torch.cuda.max_memory_reserved(),
                   "weights_and_adam_sha256": fixed.result_digest(learner)}
            expected_reads = learner._training_update_diagnostics["frame_encodes"]
            if counters["cache_reads" if mode == "bank" else "convert_rows"] != expected_reads:
                raise ValueError("fixed-input strategy did not supply all planned predecessor rows")
            params = {name: value.detach().cpu().clone() for name, value in fixed.outcome_tensors(learner)}
            if reference is None:
                reference = params
            try:
                row["parity"] = fixed.compare_outcomes(torch, reference, params) | {"status": "PASS"}
            except AssertionError as error:
                if mode == "staged":
                    raise
                row["parity"] = {"status": "FAIL", "details": str(error), "max_absolute_difference": {
                    prefix: max(float((value - reference[name]).abs().max())
                                for name, value in params.items() if name.startswith(prefix + "."))
                    for prefix in ("weight", "gradient", "adam")}}
            results.append(row)
            print(repetition + 1, mode, row["total_seconds"], row["parity"]["status"], flush=True)
    report = {"scope": "authorized read-only archive via Python pack, no publication", "source": provenance,
              "policy": checkpoint, "window": window, "training": asdict(policy.training), "samples": results,
              "medians": {mode: statistics.median(row["total_seconds"] for row in results if row["mode"] == mode)
                          for mode in ("staged", "bank")}}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
