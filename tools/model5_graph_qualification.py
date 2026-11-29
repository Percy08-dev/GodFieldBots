"""Qualify the existing CUDA Graph owners on fixed, sealed replay inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import time
from dataclasses import asdict
from itertools import chain
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from gf_cli.hpo_config import load_hpo_config
from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as LAYOUT
from gf_models._rust_player_graph import COLLECTION_GRAPH_SHAPE, CollectionCudaGraph
from gf_models.rust_player import _sample_prepared_cpu, sampling_runtime_identity
from gf_models.rust_player_batch import (
    BatchGeometry,
    estimate_batch,
    pack_native_rows,
    score_batch_heads,
)
from gf_models.rust_player_sequence import (
    SequenceState,
    detach_pending_projections,
    grouped_step,
    history_inputs,
    score_finite_graph,
)
from gf_models.structured_config import (
    temporal_window_size,
    uses_padded_event_lengths,
    uses_parallel_window,
)
from gf_models.structured_learning import pack_frames
from gf_models.structured_network import make_network
from gf_models.torch_runtime import torch_runtime
from gf_training._packed_hpo_frame_graph import PackedHpoFrameGraph
from tools.model5_fixed_inference import replay_rows, replay_schedule


def _evaluate_batch(network: Any, torch: Any, blueprint: Any, rows: list[Any],
                    sequence: SequenceState, graph: CollectionCudaGraph | None) -> tuple[Any, int, list[Any]]:
    width = temporal_window_size(network.config)
    pending = [sequence.stage(row, row["identity"], network) for row in rows] if width is not None else []
    packed = pack_native_rows(rows, blueprint, pooling=uses_padded_event_lengths(network.config))
    if graph is None:
        raw = packed.transfer(device=str(network.device), roots={})
        context, cards = network._encode_frame_operands(
            None, raw.__getitem__, fixed_event_indices=raw["last_event"],
        )
        actor = (network._prepare_batched_actor(raw, cards, project_single_chunk=True)
                 if uses_parallel_window(network.config) else None)
        if pending:
            context = grouped_step(network, context, pending)
        logs, probabilities, value = score_batch_heads(network, raw, context, cards, actor_operands=actor)
    else:
        extra = history_inputs(network, pending, COLLECTION_GRAPH_SHAPE.rows) if width is not None else None
        graph.transfer(torch, packed, auxiliary=extra)
        del extra
        logs, probabilities, value, *current = graph.replay()
        if width is not None:
            detach_pending_projections(current[0], pending, width)
    output = torch.cat((logs, probabilities, value[:, None]), dim=1).to("cpu", non_blocking=False)
    return output, logs.shape[1], pending


def _infer_replay(network: Any, torch: Any, schedule: list[Any], seed: int, target: Any, *,
                  graph: CollectionCudaGraph | None = None, record: bool = False) -> tuple[dict[str, Any], list[Any]]:
    sequence = SequenceState()
    rng: dict[Any, bytes] = {}
    runtime = sampling_runtime_identity()
    durations: list[float] = []
    eligible_durations: list[float] = []
    trace = []
    decisions = eligible_rows = 0
    torch.cuda.synchronize(network.device)
    torch.cuda.reset_peak_memory_stats(network.device)
    started = time.perf_counter()
    with torch.no_grad():
        for blueprint, rows in schedule:
            tick = time.perf_counter()
            eligible = blueprint == target
            output, padded_width, pending = _evaluate_batch(
                network, torch, blueprint, rows, sequence, graph if eligible else None,
            )
            for index, row in enumerate(rows):
                identity = row["identity"]
                key = identity["game"], identity["player"]
                count = row["candidate_count"]
                probabilities = output[index, padded_width:padded_width + count]
                sample, rng[key] = _sample_prepared_cpu(probabilities,
                    state=rng.get(key), seed=seed, runtime=runtime)
                if record:
                    if torch.count_nonzero(output[index, padded_width + count:2 * padded_width]):
                        raise ValueError("padding candidates received probability")
                    trace.append((output[index, :count].numpy().copy(), probabilities.numpy().copy(),
                                  float(output[index, -1]), sample, hashlib.sha256(rng[key]).hexdigest()))
            if pending:
                sequence.accept(pending, [True] * len(rows))
            seconds = time.perf_counter() - tick
            durations.append(seconds)
            decisions += len(rows)
            if eligible:
                eligible_durations.append(seconds)
                eligible_rows += len(rows)
    wall = time.perf_counter() - started
    percentiles = statistics.quantiles(durations, n=100, method="inclusive")
    graph_replays = len(eligible_durations) if graph is not None else 0
    return {
        "seconds": wall, "decisions": decisions, "decisions_per_second": decisions / wall,
        "groups": len(schedule), "graph_replays": graph_replays,
        "eager_groups": len(schedule) - graph_replays, "eligible_rows": eligible_rows,
        "eligible_groups": len(eligible_durations), "eligible_groups_seconds": sum(eligible_durations),
        "batch_latency_seconds": {key: percentiles[index - 1]
                                  for key, index in (("p50", 50), ("p95", 95), ("p99", 99))},
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(network.device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(network.device),
    }, trace


def compare_inference(reference: list[Any], actual: list[Any]) -> dict[str, Any]:
    max_logprob = max_prob = max_value = 0.
    for left, right in zip(reference, actual, strict=True):
        np.testing.assert_allclose(left[0], right[0], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(left[1], right[1], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(left[2], right[2], atol=1e-5, rtol=1e-5)
        if left[3:] != right[3:]:
            raise ValueError("replay changed a sampled action or its RNG state")
        max_logprob = max(max_logprob, float(np.abs(left[0] - right[0]).max()))
        max_prob = max(max_prob, float(np.abs(left[1] - right[1]).max()))
        max_value = max(max_value, abs(left[2] - right[2]))
    return {"rows": len(actual), "max_abs_logprob": max_logprob,
            "max_abs_probability": max_prob, "max_abs_value": max_value,
            "samples_and_rng_exact": True}


def qualify_inference(network: Any, torch: Any, schedule: list[Any], seed: int,
                      repetitions: int) -> dict[str, Any]:
    estimate = estimate_batch(network.config, network.binding, layout=LAYOUT,
                              shape=COLLECTION_GRAPH_SHAPE)
    target = estimate.inputs
    cold, _ = _infer_replay(network, torch, schedule, seed, target)
    eager = [_infer_replay(network, torch, schedule, seed, target)[0] for _ in range(repetitions)]
    _, reference = _infer_replay(network, torch, schedule, seed, target, record=True)
    graph = CollectionCudaGraph("diagnostic-frozen-network", estimate, str(network.device))
    try:
        started = time.perf_counter()
        if temporal_window_size(network.config) is None:
            reservations = graph.capture(torch, network)
        else:
            reservations = graph.capture(torch, network, score=score_finite_graph,
                static_inputs=lambda: history_inputs(network, [], COLLECTION_GRAPH_SHAPE.rows))
        capture_seconds = time.perf_counter() - started
        private = graph._pool_bytes(torch)
        graph_cold, _ = _infer_replay(network, torch, schedule, seed, target, graph=graph)
        mixed = [_infer_replay(network, torch, schedule, seed, target, graph=graph)[0]
                 for _ in range(repetitions)]
        _, output = _infer_replay(network, torch, schedule, seed, target, graph=graph, record=True)
        comparison = compare_inference(reference, output)
    finally:
        started = time.perf_counter()
        torch.cuda.synchronize(network.device)
        graph.retire(torch)
        retirement_seconds = time.perf_counter() - started
    return {
        "eager_cold": cold, "eager_warm": eager,
        "graph_cold_without_capture": graph_cold, "graph_warm": mixed,
        "capture_seconds": capture_seconds, "retirement_seconds": retirement_seconds,
        "private_pool_bytes": private, "static_input_bytes": reservations - private,
        "parity": comparison,
    }


def _train_prefix(network: Any, torch: Any, batches: list[Any], *, capture: bool) -> dict[str, Any]:
    graph = None
    requested_pool = 0
    times = []
    traces = []
    first_graph_forward = None
    replays = 0
    optimizer = torch.optim.Adam(network.parameters(), lr=0.0003)
    with network._packed_hpo_categories():
        if capture:
            graph = PackedHpoFrameGraph(network, torch, str(network.device))
            graph.prepare(16, packed=True, fits=True)
        try:
            for batch in batches:
                optimizer.zero_grad(set_to_none=True)
                raw = batch.operands.__getitem__
                torch.cuda.synchronize(network.device)
                tick = time.perf_counter()
                outputs = (graph.run(network, raw) if graph is not None and graph.ready else
                           network._encode_fixed_frame_operands(raw, True, _packed_hpo_mlp=True))
                if graph is not None and graph.retained:
                    replays += 1
                    if first_graph_forward is None:
                        torch.cuda.synchronize(network.device)
                        first_graph_forward = time.perf_counter() - tick
                loss = sum(value.square().mean() for value in outputs)
                loss.backward()
                if graph is not None:
                    graph.after_backward()
                optimizer.step()
                torch.cuda.synchronize(network.device)
                times.append(time.perf_counter() - tick)
                if graph is not None and graph.retained and not requested_pool:
                    requested_pool = graph._pool_bytes()
                traces.append((tuple(value.detach().cpu() for value in outputs), loss.detach().cpu(),
                               {name: parameter.grad.cpu() for name, parameter in network.named_parameters()
                                if parameter.grad is not None}))
                del outputs, loss
        finally:
            tick = time.perf_counter()
            if graph is not None:
                graph.retire(fenced=True)
            retirement = time.perf_counter() - tick
    return {"steps_seconds": times, "pool_bytes": requested_pool, "retirement_seconds": retirement,
            "capture_and_first_forward_seconds": first_graph_forward, "graph_replays": replays,
            "trace": traces,
            "weights": {name: parameter.detach().cpu() for name, parameter in network.named_parameters()},
            "adam": {name: {key: value.cpu() for key, value in optimizer.state[parameter].items()}
                     for name, parameter in network.named_parameters() if parameter in optimizer.state}}


def qualify_prefix(config: Any, torch: Any, episodes: list[Any], seed: int) -> dict[str, Any]:
    def replay(capture: bool) -> dict[str, Any]:
        network = make_network(config.model, seed, config.inference, layout=LAYOUT)
        rows = list(chain.from_iterable(episodes))[:48]
        if len(rows) < 48:
            raise ValueError("the prefix pilot needs three distinct 16-row groups")
        packed = [pack_frames(network, [SimpleNamespace(**row["inputs"]) for row in rows[index:index + 16]])
                  for index in range(0, len(rows), 16)]
        return _train_prefix(network, torch, packed, capture=capture)

    eager, graph = replay(False), replay(True)
    for field in ("trace", "weights", "adam"):
        torch.testing.assert_close(graph.pop(field), eager.pop(field), atol=1e-5, rtol=1e-5)
    if not graph["pool_bytes"]:
        raise ValueError("training graph fell back before a replay")
    return {"scope": "three width-16 fixed prefix groups and three Adam steps; no whole-PPO timing",
            "eager": eager, "graph": graph, "parity": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--numeric", type=Path, required=True, help="Sealed rollout directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--mode", choices=("both", "inference", "prefix"), default="both")
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    config = load_hpo_config(args.config).config
    if (config.inference.device != "cuda:0"
            or getattr(config, "runtime", {}).get("max_batch_size") != COLLECTION_GRAPH_SHAPE.rows):
        parser.error("qualification requires CUDA and the existing collection width")
    prefix_supported = config.model.version == "4" and config.model.model_id == "mlp"
    if args.mode == "prefix" and not prefix_supported:
        parser.error("the measured fixed-frame training prefix belongs to Model4 MLP")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch = torch_runtime("cuda:0")
    seed = config.learning_seeds[0]
    network = make_network(config.model, seed, config.inference, layout=LAYOUT).eval()
    source_hash, episodes = replay_rows(args.numeric, network)
    report = {"scope": "fixed diagnostic tape; no Source authority or publication",
              "source_sha256": source_hash, "seed": seed, "model": asdict(config.model),
              "torch": torch.__version__, "cuda": torch.version.cuda,
              "device": torch.cuda.get_device_name(), "python": platform.python_version()}
    if args.mode != "prefix":
        geometry = BatchGeometry(COLLECTION_GRAPH_SHAPE.rows, config.inference.max_candidates,
            config.model.event.max_interval, COLLECTION_GRAPH_SHAPE.candidates, COLLECTION_GRAPH_SHAPE.events)
        schedule = replay_schedule(episodes, geometry, positions=config.model.max_positions)
        report["inference"] = qualify_inference(network, torch, schedule, seed, args.repetitions)
    del network
    if args.mode != "inference":
        report["training_prefix"] = (qualify_prefix(config, torch, episodes, seed) if prefix_supported else
            {"status": "not-qualified", "reason": "no fixed-frame training prefix registered for this model"})
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
