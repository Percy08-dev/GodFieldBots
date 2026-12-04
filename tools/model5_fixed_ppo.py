"""Compare PPO updates on one sealed Native rollout using Python packing."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from gf_cli.hpo_config import normalized_rust_player_hpo
from gf_common.card_instance_rules import card_instance_rules
from gf_common.domain import ContractError, Json, canonical, digest
from gf_common.hpo import checked_selection, optimizer_delta, selection_context
from gf_common.rust_ppo_source import native_rollout_schema, source_mode
from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as LAYOUT
from gf_models.hpo_config import validate_model_v5
from gf_models.learner_cuda import native_hpo_update_logical_bytes
from gf_models.pt import payload_files, read_pt, unpack_rollout
from gf_models.sharded_arrays import read_json, rollout_manifest_path
from gf_models.structured_artifacts import load_game_inference_v4
from gf_models.structured_config import (
    ModelConfigV4,
    ModelConfigV5,
    recorded_architecture_identity,
    temporal_window_size,
    uses_parallel_window,
)
from gf_models.torch_runtime import NUMERICS, runtime_metadata
from gf_training import hpo_update_execution as execution
from gf_training.hpo_config import hpo_training_config
from gf_training.hpo_numeric import HpoLearner
from gf_training.hpo_training_execution import TrainingExecutionSpec
from gf_training.hpo_update_planning import UpdateCapacityError, admit_execution_plan
from gf_training.hpo_update_storage import read_hpo_update
from gf_training.rust_player_lineage import validate_record_shape, validate_run
from gf_training.structured_rollout import _hpo_semantics, _RolloutContext

if __package__:
    from tools.model5_frozen_parity import saved_operands
else:
    from model5_frozen_parity import saved_operands

SPEC = TrainingExecutionSpec(variant="microbatch")
ATOL = RTOL = 1e-5
DIAGNOSTIC_WINDOWS = (1, 4, 8, 16, 32)


@dataclass(frozen=True)
class ArchivedRun:
    path: Path
    state: Json
    config: Any
    model: Any
    training: Any
    generations: dict[int, tuple[str, Json]]

    @classmethod
    def read(cls, path: Path, required: set[int]) -> ArchivedRun:
        state = validate_run(read_json(path / "run.json"), hpo=True)
        if state["status"] not in ("complete", "paused") or state["seed"] != 17:
            raise ContractError("fixed PPO requires a sealed seed-17 run")
        loaded = normalized_rust_player_hpo(state["effective_config"], inputs=tuple(state["config_inputs"]))
        if loaded.sha256 != state["config_sha256"] or max(required) > state["updates"]:
            raise ContractError("run config or generation extent differs from archived state")
        generation_hash = state["generation_sha256"]
        generations = {}
        for number in range(state["updates"], min(required) - 1, -1):
            record = validate_record_shape(read_json(path / "generations" / f"{number:06}.json",
                expected_digest=generation_hash), "generation", hpo=True)
            if (record["run_id"] != state["run_id"] or record["generation"] != number
                    or record["runtime_binding_sha256"] != state["runtime_binding_sha256"]
                    or (number == 0 and record["parent_sha256"] is not None)):
                raise ContractError("generation link differs from the archived run")
            if number in required:
                generations[number] = (generation_hash, record)
            generation_hash = record["parent_sha256"]
        config = loaded.config
        return cls(path, state, config, config.model.architecture(layout=LAYOUT),
                   hpo_training_config(config.hpo_spec["training_recipe"]), generations)


@dataclass(frozen=True)
class FixedRollout:
    saved: Any
    collected_decisions: int
    vectors: tuple[tuple[int, float, float, float, float], ...]

    @property
    def used_decisions(self) -> int:
        return len(self.vectors)

    @property
    def resident_bytes(self) -> int:
        return self.saved.resident_bytes

    def __len__(self) -> int:
        return len(self.vectors)

    def endpoint(self, index: int) -> tuple[Any, Any]:
        return self.saved.endpoint(index)

    def vector(self, index: int) -> tuple[int, float, float, float, float]:
        return self.vectors[index]

    def with_frozen(self, values: np.ndarray) -> FixedRollout:
        return replace(self, vectors=tuple(
            (action, float(logprob), float(value), advantage, target)
            for (action, _, _, advantage, target), (logprob, value) in zip(self.vectors, values, strict=True)
        ))


def read_source(run: ArchivedRun, number: int) -> tuple[Json, dict[str, Any], Json]:
    previous_hash, previous = run.generations[number - 1]
    publication_hash, publication = run.generations[number]
    update = validate_record_shape(read_hpo_update(run.path, number, run.state, publication["update_sha256"]),
                                   "update", hpo=True)
    numeric = f"numeric/batch-{number - 1:06}"
    if (run.model.version != "4" or run.model.model_id != "mlp" or update["status"] != "complete"
            or update["numeric"] != numeric or update["batch_id"] != f"batch-{number - 1:06}"
            or update["generation"] != number or update["run_id"] != run.state["run_id"]
            or update["parent_sha256"] != previous_hash or publication["parent_sha256"] != previous_hash
            or update["parent_snapshot_identity"] != previous["snapshot_identity"]
            or update["result_snapshot_identity"] != publication["snapshot_identity"]
            or update["runtime_binding_sha256"] != run.state["runtime_binding_sha256"]):
        raise ContractError("fixed PPO archive requires a committed Model4 PPO update")
    directory = run.path / numeric
    manifest_path = rollout_manifest_path(directory, update["numeric_files"])
    manifest = read_json(manifest_path, expected_digest=update["numeric_sha256"])
    mode = source_mode(run.state["effective_config"])
    native_rollout_schema(manifest, hpo=True, expected_source=mode)
    context = _RolloutContext(run.config.actions, card_instance_rules())
    classification = context.classification()
    expected = {
        **classification, **_hpo_semantics(run.model, context),
        "kind": "structured-rollout",
        "origin": "producer-owned-v1", "encoder": "canonical-rust",
        "action_config_hash": digest(asdict(run.config.actions)),
        "architecture_identity": recorded_architecture_identity(run.model, layout=LAYOUT),
        "snapshot_identity": previous["snapshot_identity"],
        "training_recipe": asdict(run.training), "ppo_source": mode,
    }
    if any(manifest[key] != value for key, value in expected.items()):
        raise ContractError("rollout architecture/action/token/snapshot binding differs")
    proof = validate_record_shape(update["source_proof"], "proof", hpo=True)
    selection = checked_selection(manifest["selection"])
    counts = [len(episode["frames"]) for episode in manifest["episodes"]]
    used = selection["used_decisions"]
    steps = optimizer_delta(used, epochs=run.training.epochs, minibatch_size=run.training.minibatch_size)
    expected_context = selection_context(decision_budget=run.config.hpo_spec["decision_budget"],
        used_before=previous["used_decisions"], learning_seed=run.state["seed"], batch=number - 1)
    if (selection != proof["selection"] or digest(selection) != proof["selection_sha256"]
            or selection["episode_counts"] != counts or selection["context"] != expected_context
            or used != update["used_decisions"] or used != manifest["decision_count"]
            or steps != manifest["expected_optimizer_step_delta"]
            or steps != update["expected_optimizer_step_delta"]
            or previous["optimizer_steps"] + steps != publication["optimizer_steps"]
            or proof["run_id"] != run.state["run_id"] or proof["generation"] != number - 1
            or proof["batch_id"] != update["batch_id"]
            or proof["replay_reconciled"] is not True
            or proof["snapshot_identity"] != previous["snapshot_identity"]
            or proof["ppo_source"] != expected["ppo_source"]
            or not manifest["policy_version"].startswith(f"mlp-ppo-v4-{previous['inference_sha256']}-")
            or {**payload_files(manifest["data"], "rollout"), manifest_path.name: update["numeric_sha256"]} != update["numeric_files"]):
        raise ContractError("archive selected endpoint, policy or tensor inventory differs")
    for episode in manifest["episodes"]:
        context.check({key: episode[key] for key in classification})
        if episode["end_kind"] != "natural":
            raise ContractError("archive window requires natural learner trajectories")
        end, revision = 0, -1
        for frame in episode["frames"]:
            context.check({key: frame[key] for key in classification})
            if (frame["actor"] != episode["actor"] or frame["episode"] != episode["episode"]
                    or frame["interval_start"] != end or frame["revision"] <= revision):
                raise ContractError("archive frame chronology or participant identity differs")
            end, revision = frame["boundary"]["end"], frame["revision"]
    arrays = unpack_rollout(read_pt(directory, "rollout", manifest["data"], verify_hashes=True,
        max_bytes=run.config.hpo_spec["operating"]["numeric_budget_bytes"]))
    return manifest, arrays, {
        "run": str(run.path), "config_sha256": run.state["config_sha256"], "update": number,
        "parent_generation_sha256": previous_hash, "generation_sha256": publication_hash,
        "update_sha256": publication["update_sha256"], "numeric_sha256": update["numeric_sha256"],
        "selection_sha256": proof["selection_sha256"], "indices_sha256": selection["indices_sha256"],
        "token_signature": manifest["token_signature"], "action_config_hash": manifest["action_config_hash"],
        "source_correspondence_sha256": digest(proof["source_correspondence"]),
        "simulator": asdict(run.config.actions.action_contract),
    }


def checked_rollout(manifest: Json, arrays: dict[str, Any], width: int) -> FixedRollout:
    saved = saved_operands(manifest, arrays, width)
    vectors = tuple(saved.vector(index) for index in range(saved.count))
    for index, (action, logprob, value, advantage, target) in enumerate(vectors):
        if (not 0 <= action < len(saved.endpoint(index)[1].kinds)
                or logprob > 0 or not np.isfinite((logprob, value, advantage, target)).all()):
            raise ContractError("archive action index or selected PPO vectors differ")
    return FixedRollout(saved, manifest["selection"]["collected_decisions"], vectors)


def frozen_predictions(learner: HpoLearner, rollout: FixedRollout, order: list[int]) -> np.ndarray:
    output: np.ndarray = np.full((len(rollout), 2), np.nan, dtype=np.float32)
    endpoint_terms = execution.endpoint_terms
    active: tuple[int, ...] = ()

    def record(logs: Any, values: Any, mask: Any, selected: Any, old: Any,
               advantage: Any, target: Any, *, training: Any) -> Any:
        chosen = logs.gather(1, selected[:, None]).squeeze(1)
        output[list(active)] = learner.torch.stack((chosen, values), dim=1).detach().cpu().numpy()
        return endpoint_terms(logs, values, mask, selected, chosen, advantage, target, training=training)

    with learner.torch.no_grad(), patch.object(execution, "endpoint_terms", record):
        width = learner.training.minibatch_size
        for start in range(0, len(order), width):
            for group in execution.execution_groups(learner, rollout, order[start:start + width], SPEC):
                active = group.indices
                execution.group_forward(learner, rollout, group, SPEC, learner.network)
    if not np.isfinite(output).all():
        raise ContractError("frozen checkpoint returned nonfinite selected statistics")
    return output


def diagnostic_model(model: ModelConfigV4, history_width: int | None, *,
                     match_f_widths: bool = False) -> ModelConfigV4:
    if history_width is None and not match_f_widths:
        return model
    if history_width is not None and history_width not in DIAGNOSTIC_WINDOWS:
        raise ContractError("diagnostic history width must be 1, 4, 8, 16 or 32")
    if not isinstance(model, ModelConfigV5) or temporal_window_size(model) is None:
        raise ContractError("diagnostic override requires a finite-window Model5 policy")
    selected = model
    if history_width is not None and history_width != model.temporal.window_size:
        selected = replace(selected, temporal=replace(selected.temporal, window_size=history_width))
    if match_f_widths:
        selected = replace(selected, card=replace(selected.card, output_size=64),
                           heads=replace(selected.heads, actor_hidden_sizes=(192,), critic_hidden_sizes=(192,)))
    validate_model_v5(selected, layout=LAYOUT)
    return selected


def fresh_learner(run: ArchivedRun, device: str, weights: Any, *,
                  model: ModelConfigV4 | None = None) -> HpoLearner:
    model = run.model if model is None else model
    binding = replace(run.config.model.inference, device=device)
    identity = run.state["resume_identity"] if weights is not None else digest({
        "kind": "fixed-ppo-in-memory-initialization",
        "template_config_sha256": run.state["config_sha256"],
        "architecture_identity": recorded_architecture_identity(model, layout=LAYOUT),
        "seed": run.state["seed"],
    })
    learner = HpoLearner(model, run.training, run.state["seed"], binding,
        identity, actions=run.config.actions, rules=card_instance_rules())
    learner._training_reservation_bytes = native_hpo_update_logical_bytes(
        model, binding, run.training.tbptt_length, layout=LAYOUT,
    )
    if weights is not None:
        learner.network.load_state_dict(weights)
    return learner


def initial_weights(run: ArchivedRun) -> tuple[Any, Json]:
    generation_hash, generation = run.generations[0]
    directory = run.path / "artifacts" / "000000"
    resume = read_json(directory / "resume.json", expected_digest=generation["resume_sha256"])
    network, inference = load_game_inference_v4(directory, expected_digest=generation["inference_sha256"],
        model=run.model, binding=replace(run.config.model.inference, device="cpu"),
        action_config_hash=digest(asdict(run.config.actions)), action_contract=run.config.actions.action_contract,
        rules=card_instance_rules())
    files = {**payload_files(inference["weights"], "weights"), **payload_files(resume["state"], "resume"),
             "inference.json": generation["inference_sha256"], "resume.json": generation["resume_sha256"]}
    initial_state = read_pt(directory, "resume", resume["state"], verify_hashes=True,
                            max_bytes=run.model.resources.max_owned_bytes)
    initial_shuffle = np.random.Generator(np.random.PCG64(run.state["seed"])).bit_generator.state
    if (files != generation["artifact_files"] or generation["optimizer_steps"] != 0
            or resume["optimizer_steps"] != 0 or resume["inference_digest"] != generation["inference_sha256"]
            or resume["resume_identity"] != run.state["resume_identity"]
            or canonical(resume["model"]) != canonical(asdict(run.model))
            or resume["training_recipe"] != asdict(run.training) or initial_state["shuffle_rng"] != initial_shuffle
            or initial_state["optimizer"]["state"]):
        raise ContractError("expected initial checkpoint with empty Adam and seed-matched PCG64")
    return network.state_dict(), {
        "run": str(run.path), "config_sha256": run.state["config_sha256"],
        "generation_sha256": generation_hash, "inference_sha256": generation["inference_sha256"],
        "resume_sha256": generation["resume_sha256"], "shuffle_rng_sha256": digest(initial_shuffle),
        "initial_torch_rng": "fresh seed-17 learner on the measured device",
        "architecture_identity": inference["architecture_identity"], "model": asdict(run.model),
        "parameters": sum(parameter.numel() for parameter in network.parameters()),
    }


def outcome_tensors(learner: HpoLearner) -> Iterator[tuple[str, Any]]:
    for name, parameter in learner.network.named_parameters():
        yield f"weight.{name}", parameter
        if parameter.grad is not None:
            yield f"gradient.{name}", parameter.grad
        for field, value in sorted(learner.optimizer.state.get(parameter, {}).items()):
            yield f"adam.{name}.{field}", value


def result_digest(learner: HpoLearner) -> str:
    checksum = hashlib.sha256()
    for name, tensor in outcome_tensors(learner):
        if name.startswith("gradient."):
            continue
        checksum.update(name.removeprefix("weight.").encode() + b"\0")
        checksum.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return checksum.hexdigest()


def initial_state(learner: HpoLearner) -> Json:
    if learner.steps != 0 or learner.optimizer.state:
        raise ContractError("fixed PPO requires empty Adam before each update")
    torch = learner.torch
    cpu = torch.get_rng_state().numpy().tobytes()
    cuda = (None if learner.binding.device == "cpu" else
            torch.cuda.get_rng_state(learner.binding.device).numpy().tobytes())
    return {
        "weights_sha256": result_digest(learner),
        "torch_cpu_rng_sha256": hashlib.sha256(cpu).hexdigest(),
        "torch_cuda_rng_sha256": None if cuda is None else hashlib.sha256(cuda).hexdigest(),
        "shuffle_rng_sha256": digest(learner.shuffle.bit_generator.state),
        "optimizer_steps": learner.steps,
    }


def compare_outcomes(torch: Any, expected: dict[str, Any], actual: dict[str, Any]) -> Json:
    if actual.keys() != expected.keys():
        raise ContractError("width-16 Graph changed PPO tensor ownership")
    maxima: dict[str, float] = {}
    for name, tensor in actual.items():
        step = name.endswith(".step")
        torch.testing.assert_close(tensor, expected[name], atol=0 if step else ATOL, rtol=0 if step else RTOL)
        family = name.split(".", 1)[0]
        maxima[family] = max(maxima.get(family, 0.0), float((tensor - expected[name]).abs().max()))
    return {"atol": ATOL, "rtol": RTOL, "max_absolute_difference": maxima, "tensors": len(actual)}


@contextmanager
def packed_prefix(learner: HpoLearner, mode: str) -> Iterator[Json]:
    """Use the production FP32 expansion and Graph owner on the archive's Python pack."""
    counts: Json = {}
    if mode == "ordinary":
        yield counts
        return
    network, torch = learner.network, learner.torch
    ordinary = network._learning_forward
    finite = execution.finite_window_forward
    group_forward = execution.group_forward

    def packed_forward(*args: Any, **kwargs: Any) -> Any:
        return ordinary(*args, **(kwargs | {"_packed_hpo_mlp": True}))

    def packed_finite(*args: Any, **kwargs: Any) -> Any:
        return finite(*args, **(kwargs | {"packed": True}))

    with network._packed_hpo_categories(), patch.object(network, "_learning_forward", packed_forward), \
            patch.object(execution, "finite_window_forward", packed_finite):
        if mode == "packed-eager":
            yield counts
            return
        from gf_models._rust_player_graph import _MODEL4, _graph_runtime_supported
        from gf_training._packed_hpo_frame_graph import _ROWS, PackedHpoFrameGraph

        device = learner.binding.device
        if (not _graph_runtime_supported(torch, device)
                or torch.cuda.get_device_name(device) != "NVIDIA GeForce RTX 5070 Ti"
                or any(getattr(learner.model, name) != getattr(_MODEL4, name) for name in ("state", "card", "hand"))):
            raise ContractError("archive prefix Graph requires the measured RTX and fixed frame profile")
        graph = PackedHpoFrameGraph(network, torch, device)
        free_device_bytes, _ = torch.cuda.mem_get_info(device)
        cap = min(learner._training_reservation_bytes, learner.model.resources.max_owned_bytes,
                  learner.binding.managed_budget_bytes)
        counts.update({"eligible_groups": 0, "prepared_groups": 0, "replays": 0, "peak_private_pool_bytes": 0,
                       "first_capture_seconds": 0.0, "retire_seconds": 0.0})
        run, retire = graph.run, graph.retire

        def observed_run(*args: Any) -> Any:
            first = not graph.retained
            started = time.perf_counter()
            output = run(*args)
            if first:
                counts["first_capture_seconds"] = time.perf_counter() - started
                if graph.has_pool:
                    counts["peak_private_pool_bytes"] = graph._pool_bytes()
            if graph.retained:
                counts["replays"] += 1
            return output

        def observed_retire(*, fenced: bool = False) -> None:
            started = time.perf_counter()
            retire(fenced=fenced)
            counts["retire_seconds"] += time.perf_counter() - started

        def prepare_group(owner: Any, rollout: Any, group: Any, spec: Any,
                          forward: Any, **kwargs: Any) -> Any:
            plan = group.plan
            assert plan is not None
            if plan.history is None:
                rows, eligible = len(group.indices), plan.staging is None
            else:
                chunks = plan.staging.suffix_chunks
                rows, eligible = len(plan.history.frames), len(chunks) == 1
            counts["eligible_groups"] += int(eligible and rows == _ROWS)
            fits = False
            if graph.needs_admission(rows, packed=eligible) and min(cap, free_device_bytes) > graph.charge_bytes:
                try:
                    admit_execution_plan(plan, learner.model, learner.binding,
                        reservation_bytes=cap - graph.charge_bytes, resident_bytes=rollout.resident_bytes,
                        device_bytes=free_device_bytes - graph.charge_bytes)
                except UpdateCapacityError:
                    pass
                else:
                    fits = True
            graph.prepare(rows, packed=eligible, fits=fits)
            counts["prepared_groups"] += int(graph.ready)
            return group_forward(owner, rollout, group, spec, forward, **kwargs)

        network._packed_hpo_frame_graph = graph
        try:
            with patch.object(execution, "group_forward", prepare_group), \
                    patch.object(graph, "run", observed_run), patch.object(graph, "retire", observed_retire):
                yield counts
            if graph.has_pool or counts["replays"] == 0:
                raise ContractError("archive Graph update did not replay and retire its private pool")
        finally:
            network._packed_hpo_frame_graph = None


def run_comparison(source: ArchivedRun, policy: ArchivedRun, manifest: Json, arrays: dict[str, Any],
                   device: str, repeat: int, *, verify_a: bool, mode: str,
                   history_width: int | None = None, match_f_widths: bool = False) -> Json:
    if (source.config.actions != policy.config.actions or source.training != policy.training
            or source.config.model.inference != policy.config.model.inference
            or source.model.event.aggregate_window != policy.model.event.aggregate_window
            or (source.training.epochs, source.training.minibatch_size) != (4, 64)):
        raise ContractError("fixed PPO comparison requires identical action, token and learning recipes")
    model = diagnostic_model(policy.model, history_width, match_f_widths=match_f_widths)
    width = temporal_window_size(model) or 1
    rollout = checked_rollout(manifest, arrays, width)
    load_start = time.perf_counter()
    if model is policy.model:
        weights, checkpoint = initial_weights(policy)
        checkpoint["provenance"] = "archived-generation-zero"
    else:
        weights = None
        checkpoint = {
            "provenance": "fresh-diagnostic-initialization",
            "template_run": str(policy.path),
            "template_config_sha256": policy.state["config_sha256"],
            "template_history_width": temporal_window_size(policy.model),
            "seed": policy.state["seed"],
            "architecture_identity": recorded_architecture_identity(model, layout=LAYOUT),
            "model": asdict(model),
        }
    learner = fresh_learner(policy, device, weights, model=model)
    signature = initial_state(learner)
    checkpoint["initial_state"] = signature
    if weights is None:
        checkpoint["parameters"] = sum(parameter.numel() for parameter in learner.network.parameters())
    learner.synchronize()
    checkpoint_seconds = time.perf_counter() - load_start
    parity_started = time.perf_counter()
    shuffle_probe = np.random.Generator(np.random.PCG64(policy.state["seed"]))
    orders = [shuffle_probe.permutation(len(rollout)).tolist() for _ in range(policy.training.epochs)]
    parity = {"atol": ATOL, "rtol": RTOL, "epoch_orders_checked": 1}
    with packed_prefix(learner, "ordinary" if mode == "ordinary" else "packed-eager"):
        frozen = frozen_predictions(learner, rollout, list(range(len(rollout))))
        if verify_a:
            recorded: np.ndarray = np.asarray([(row[1], row[2]) for row in rollout.vectors], dtype=np.float32)
            np.testing.assert_allclose(frozen, recorded, atol=ATOL, rtol=RTOL)
            archive_error = np.abs(frozen - recorded).max(axis=0)
            parity["max_archived_logprob_error"] = float(archive_error[0])
            parity["max_archived_value_error"] = float(archive_error[1])
        rollout = rollout.with_frozen(frozen)
        replay = frozen_predictions(learner, rollout, orders[0])
        ratio = np.exp(replay[:, 0].astype(np.float64) - frozen[:, 0])
        np.testing.assert_allclose(ratio, 1.0, atol=ATOL, rtol=RTOL)
        np.testing.assert_allclose(replay[:, 1], frozen[:, 1], atol=ATOL, rtol=RTOL)
        parity["max_preupdate_ratio_deviation"] = float(np.abs(ratio - 1).max())
    learner.synchronize()
    parity_seconds = time.perf_counter() - parity_started
    torch = learner.torch
    logical_bytes = learner._training_reservation_bytes
    context_occurrences = sum(len(rollout.endpoint(index)[0]) for index in range(len(rollout))) * policy.training.epochs
    del learner
    samples: list[Json] = []
    reference: dict[str, Any] = {}
    pair: Json = {}
    modes = ("packed-eager", "packed-graph") if mode == "packed-pair" else (mode,) * repeat
    for execution_mode in modes:
        learner = fresh_learner(policy, device, weights, model=model)
        if initial_state(learner) != signature:
            raise ContractError("fixed PPO repetition begins with different weights, optimizer or RNG")
        begin_admission = time.perf_counter()
        learner._validate_singleton_capacity(rollout)
        learner.synchronize()
        admission_seconds = time.perf_counter() - begin_admission
        if device != "cpu":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        with packed_prefix(learner, execution_mode) as graph:
            started = time.perf_counter()
            metrics = learner._update_experimental(rollout, {"status": "replayed", **parity},
                started, learner.network, SPEC, _singletons_checked=True)
            wall = time.perf_counter() - started
        if learner.shuffle.bit_generator.state != shuffle_probe.bit_generator.state:
            raise ContractError("fixed PPO shuffle state differs from the shared epoch schedule")
        use = dict(learner._training_update_diagnostics)
        if metrics["endpoint_evaluations"] != len(rollout) * policy.training.epochs or use["frame_encodes"] > context_occurrences:
            raise ContractError("fixed PPO decisions or unique frame totals differ")
        samples.append({"wall_seconds": wall, "singleton_admission_seconds": admission_seconds,
            "decisions_per_second": metrics["endpoint_evaluations"] / wall,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device != "cpu" else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device != "cpu" else None,
            "metrics": metrics, "execution": use, "fixed_frame_graph": graph,
            "weights_and_adam_sha256": result_digest(learner)})
        if mode == "packed-pair":
            actual = {name: value.detach().cpu().clone() for name, value in outcome_tensors(learner)}
            if execution_mode == "packed-eager":
                reference = actual
            else:
                pair = compare_outcomes(torch, reference, actual)
            samples[-1]["mode"] = execution_mode
        del learner
    if mode != "packed-pair" and len({sample["weights_and_adam_sha256"] for sample in samples}) != 1:
        raise ContractError("fixed PPO repeated updates produced different weights or Adam tensors")
    timings = [sample["wall_seconds"] for sample in samples]
    return {
        "checkpoint": checkpoint, "checkpoint_seconds": checkpoint_seconds,
        "frozen_replay_seconds": parity_seconds, "parity": parity, "history_width": width,
        "event_feature_pooling": uses_parallel_window(model), "used_decisions": len(rollout),
        "collected_decisions": rollout.collected_decisions, "context_occurrences": context_occurrences,
        "learner_logical_admission_bytes": logical_bytes,
        "frozen_selected_stats_sha256": hashlib.sha256(frozen.tobytes()).hexdigest(),
        "epoch_order_sha256": digest(orders), "samples": samples,
        **({"paired_numeric_check": pair} if mode == "packed-pair" else {
            "median_wall_seconds": statistics.median(timings), "min_wall_seconds": min(timings),
            "max_wall_seconds": max(timings),
        }),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-update", type=int, default=1)
    parser.add_argument("--policy", type=Path, required=True, help="Run with the matching archived generation zero")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--history-width", type=int, choices=DIAGNOSTIC_WINDOWS,
                        help="Finite Model5 window. A different width uses fresh seed-17 weights.")
    parser.add_argument("--match-f-widths", action="store_true",
                        help="Use a newly initialized Model5 with the retired F's card and head widths.")
    parser.add_argument("--mode", choices=("ordinary", "packed-eager", "packed-graph", "packed-pair"), default="ordinary")
    args = parser.parse_args()
    if args.source_update < 1 or args.repeat < 1:
        parser.error("source update and repetitions must be positive")
    if args.mode in ("packed-graph", "packed-pair") and args.device != "cuda:0":
        parser.error("packed-graph and packed-pair require CUDA")
    source = ArchivedRun.read(args.source, {args.source_update - 1, args.source_update})
    policy = ArchivedRun.read(args.policy, {0})
    started = time.perf_counter()
    manifest, arrays, archive = read_source(source, args.source_update)
    source_seconds = time.perf_counter() - started
    verify_a = policy.model.version == "4"
    if verify_a and (policy.path.resolve() != source.path.resolve() or args.source_update != 1):
        parser.error("Model4 numeric parity requires the source run's first update and original checkpoint")
    result = run_comparison(source, policy, manifest, arrays, args.device, args.repeat,
                            verify_a=verify_a, mode=args.mode, history_width=args.history_width,
                            match_f_widths=args.match_f_widths)
    report = {
        "kind": "model5-fixed-source-python-ppo-diagnostic", "source": archive, "source_seconds": source_seconds,
        "device": args.device, "runtime": {**runtime_metadata(), "platform": platform.platform()}, "numerics": NUMERICS,
        "seed": source.state["seed"], "training_recipe": asdict(source.training), "result": result,
        "packing": f"archived read-only Native rollout schema {manifest['schema_version']}; Python tensor packing and PPO learner",
        "mode": args.mode,
    }
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
