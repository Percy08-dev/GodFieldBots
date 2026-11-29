"""Record tensor dependencies and a CUDA trace on a shared fixed-policy input batch."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from gf_cli.hpo_config import RustPlayerHPOCampaignConfig, load_hpo_config
from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as LAYOUT
from gf_models._rust_player_graph import COLLECTION_GRAPH_SHAPE
from gf_models.rust_player_batch import (
    BatchGeometry,
    BatchInputs,
    estimate_batch,
    pack_native_rows,
    score_batch_heads,
)
from gf_models.rust_player_sequence import _projected_window, history_inputs
from gf_models.structured_config import (
    temporal_window_size,
    uses_padded_event_lengths,
    uses_parallel_window,
)
from gf_models.structured_network import make_network
from gf_models.torch_runtime import torch_runtime
from tools.model5_fixed_inference import replay_rows, replay_schedule


def operation_graph(torch: Any, fn: Any, *operands: Any) -> dict[str, Any]:
    from torch.fx import Node
    from torch.fx.experimental.proxy_tensor import make_fx
    from torch.utils._pytree import tree_leaves

    with torch.no_grad():
        graph = make_fx(fn)(*operands)
    levels: dict[Node, int] = {}
    inventory: Counter[str] = Counter()
    operators = []
    outputs = []
    for node in graph.graph.nodes:
        if node.op == "output":
            outputs = [levels.get(item, 0) for item in tree_leaves(node.args[0])]
        elif node.op in ("call_function", "call_method", "call_module"):
            levels[node] = 1 + max((levels.get(parent, 0) for parent in node.all_input_nodes), default=0)
            name = str(node.target)
            inventory[name] += 1
            value = node.meta.get("val")
            shape = list(value.shape) if torch.is_tensor(value) else None
            input_shapes = [list(parent.meta["val"].shape) for parent in node.all_input_nodes
                            if torch.is_tensor(parent.meta.get("val"))]
            operators.append({"id": node.name, "operation": name, "input_shapes": input_shapes,
                              "output_shape": shape, "output_bytes": value.numel() * value.element_size()
                              if shape is not None else None,
                              "dependencies": [parent.name for parent in node.all_input_nodes],
                              "depth": levels[node]})
    return {"node_count": len(graph.graph.nodes), "operator_count": len(operators),
            "longest_dependencies_by_output": outputs,
            "operations": dict(inventory), "nodes": operators, "code": graph.code}


def run(config: Path, tape: Path, output: Path) -> None:
    loaded = load_hpo_config(config).config
    if not isinstance(loaded, RustPlayerHPOCampaignConfig) or loaded.inference.device != "cuda:0":
        raise ValueError("an HPO6 CUDA configuration is required for the operation profile")
    model = loaded.model
    packed_features = uses_parallel_window(model)
    torch = torch_runtime(loaded.inference.device)
    network = make_network(model, loaded.learning_seeds[0], loaded.inference, layout=LAYOUT).eval()
    width = temporal_window_size(model)
    source_hash, episodes = replay_rows(tape, network)
    geometry = BatchGeometry(loaded.runtime["max_batch_size"], loaded.inference.max_candidates,
                             model.event.max_interval, 64, 16)
    schedule = replay_schedule(episodes, geometry, positions=model.max_positions)
    target = BatchInputs.compile(COLLECTION_GRAPH_SHAPE, positions=model.max_positions, layout=LAYOUT)
    position, (blueprint, rows) = next((index, (plan, group)) for index, (plan, group) in enumerate(schedule)
        if plan == target and len(group) >= 16)
    packed = pack_native_rows(rows, blueprint, pooling=uses_padded_event_lengths(model))
    raw = packed.transfer(device=str(network.device), roots={})
    prior = history_inputs(network, [], COLLECTION_GRAPH_SHAPE.rows) if width is not None else {}
    if width is not None:
        # Fixed, reproducible mixture of left-padding patterns. Use synthetic
        # history here to isolate the tensor path from Python cache access.
        lengths = torch.arange(COLLECTION_GRAPH_SHAPE.rows, device=network.device) % width + 1
        prior["graph_window_mask"] = torch.arange(width, device=network.device)[None] >= width - lengths[:, None]
        if width > 1:
            template = prior["graph_window_prior"]
            prior["graph_window_prior"] = torch.full_like(template, 0.125).masked_fill(
                ~prior["graph_window_mask"][:, :-1, None], 0)

    def frame(operands: dict[str, Any]) -> Any:
        return network._encode_frame_operands(None, operands.__getitem__, fixed_event_indices=operands["last_event"])

    def prepare(operands: dict[str, Any]) -> Any:
        return network._prepare_packed_frame(operands.__getitem__, operands["last_event"] + 1)

    def learned_frame(operands: Any) -> Any:
        return network._encode_prepared_frame(operands)

    def temporal(current: Any, operands: dict[str, Any]) -> Any:
        if width is None:
            return current
        return network._mix_temporal_window(_projected_window(current, operands.get("graph_window_prior")))

    def full(operands: dict[str, Any], history: dict[str, Any]) -> Any:
        current, cards = frame(operands)
        actor = network._prepare_batched_actor(operands, cards, project_single_chunk=True) if packed_features else None
        context = temporal(current, history)
        logs, _, value = score_batch_heads(network, operands, context, cards, actor_operands=actor)
        return logs, value

    with torch.no_grad():
        current, _ = frame(raw)
        for _ in range(3):
            full(raw, prior)
    torch.cuda.synchronize(network.device)
    static = {"full": operation_graph(torch, full, raw, prior), "frame": operation_graph(torch, frame, raw),
              "mutation_free_full": operation_graph(torch, torch.func.functionalize(full), raw, prior)}
    dependencies = static["full"]["longest_dependencies_by_output"]
    if len(dependencies) != 2 or not all(dependencies):
        raise RuntimeError("expected traced Actor and Critic outputs")
    if prior:
        static["temporal"] = operation_graph(torch, temporal, current, prior)
    if packed_features:
        prepared = prepare(raw)
        static["fixed_input_preparation"] = operation_graph(torch, prepare, raw)
        static["learned_frame_from_prepared_inputs"] = operation_graph(torch, learned_frame, prepared)
    with torch.no_grad(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA], record_shapes=True, profile_memory=True) as trace:
        if packed_features:
            with torch.profiler.record_function("fixed_input_preparation"):
                data = prepare(raw)
            with torch.profiler.record_function("learned_frame"):
                current, cards = network._encode_prepared_frame(data)
        else:
            with torch.profiler.record_function("frame_encoder"):
                current, cards = frame(raw)
        actor = None
        if packed_features:
            with torch.profiler.record_function("early_candidate_and_current_card_projection"):
                actor = network._prepare_batched_actor(raw, cards, project_single_chunk=True)
        with torch.profiler.record_function("temporal_trunk"):
            context = temporal(current, prior)
        with torch.profiler.record_function("candidate_actor_critic"):
            score_batch_heads(network, raw, context, cards, actor_operands=actor)
        torch.cuda.synchronize(network.device)
    trace.export_chrome_trace(str(output.with_suffix(".trace.json")))
    events = trace.events()
    names = Counter(event.name for event in events)
    kernels = [event for event in events if event.device_type == torch.autograd.DeviceType.CUDA
               and not ("Memcpy" in event.name or "Memset" in event.name)]
    gemms = [{"name": event.key, "calls": event.count, "input_shapes": event.input_shapes,
              "self_device_us": event.self_device_time_total, "device_us": event.device_time_total}
             for event in trace.key_averages(group_by_input_shape=True)
             if event.key in ("aten::addmm", "aten::mm", "aten::bmm", "aten::matmul")]
    allocated = torch.cuda.max_memory_allocated(network.device)
    reserved = torch.cuda.max_memory_reserved(network.device)
    estimate = estimate_batch(model, loaded.inference, layout=LAYOUT, shape=COLLECTION_GRAPH_SHAPE)
    stage_ms = {}
    if prior:
        for name, training in (("temporal_forward", False), ("temporal_forward_backward", True)):
            with torch.set_grad_enabled(training):
                source = current.detach().requires_grad_(training)
                tick, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                tick.record()
                for _ in range(40):
                    result = temporal(source, prior)
                    if training:
                        result.square().mean().backward()
                        network.zero_grad(set_to_none=True)
                        source.grad = None
                end.record()
                end.synchronize()
                stage_ms[name] = tick.elapsed_time(end) / 40
    payload = {"config": str(config), "tape_source_sha256": source_hash, "schedule_position": position,
               "valid_rows": len(rows), "shape": [COLLECTION_GRAPH_SHAPE.rows, COLLECTION_GRAPH_SHAPE.candidates,
                                                    COLLECTION_GRAPH_SHAPE.events],
               "event_lengths": [row["event_length"] for row in rows], "window": width,
               "parameters": sum(parameter.numel() for parameter in network.parameters()),
               "torch": torch.__version__, "device": torch.cuda.get_device_name(network.device),
               "graphs": static, "kernel_events": len(kernels), "kernel_names": dict(Counter(e.name for e in kernels)),
               "peak_allocated_bytes": allocated, "peak_reserved_bytes": reserved,
               "batch_estimate": {"input_bytes": estimate.input_bytes, "peak_bytes": estimate.peak_bytes,
                                  "largest_tensor_bytes": estimate.largest_tensor_bytes},
               "runtime_calls": {name: count for name, count in names.items()
                                 if name.startswith(("cuda", "cuLaunch"))}, "gemms": gemms,
               "timed_stages_ms": stage_ms, "trace_time_unix": time.time()}
    with output.open("x") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--numeric", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.numeric, args.output)


if __name__ == "__main__":
    main()
