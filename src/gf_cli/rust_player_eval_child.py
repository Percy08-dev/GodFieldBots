"""Inference-only child of the actual HPO GPU job; no training or campaign authority."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import shutil
import signal
import stat
import sys
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from gf_common.domain import (
    ContractError,
    EpisodeGroup,
    EpisodeResult,
    Json,
    RuntimePolicyBinding,
    canonical,
    closed,
    digest,
)
from gf_common.hpo_checkpoint_evaluation import NATIVE_BATCHED_EVALUATION
from gf_common.rust_player import (
    BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE,
    BUILD_KEYS,
    LINUX_F_GET_SEALS,
    LINUX_REQUIRED_LAUNCH_SEALS,
    deadline_seconds,
)
from gf_training.group_pack_resources import StorageBudget, remaining


def _emit(value: Json) -> None:
    print(canonical(value), flush=True)


def _progress(value: Json) -> None:
    if "transient_games" in value:
        _emit({"kind": "progress", "archived_games": value["transient_games"]})


def _require_gpu_admission(request: Json) -> None:
    """Require the inherited live OFD of the actual parent, before touching CUDA."""
    from gf_training import hpo_gpu_lease as gpu

    link = request["linkage"]
    ticket = link["gpu_ticket"]
    gpu._ticket(ticket)
    pid = os.getppid()
    fd = request["gpu_lock_fd"]
    hold = os.fstat(fd)
    lock = (gpu._GLOBAL_ROOT / "lock").lstat()
    if not stat.S_ISREG(lock.st_mode) or (hold.st_dev, hold.st_ino) != (lock.st_dev, lock.st_ino):
        raise ContractError("native evaluator inherited a different GPU lock")
    locks = (line.split() for line in Path(f"/proc/self/fdinfo/{fd}").read_text().splitlines()
             if line.startswith("lock:"))
    if not any(tokens[2:6] == ["FLOCK", "ADVISORY", "WRITE", str(pid)] for tokens in locks):
        raise ContractError("native evaluator lacks the parent's inherited GPU job lock")
    admission = gpu._read(gpu._GLOBAL_ROOT / "jobs" / ticket / "admission.json")
    gpu._admission(admission, ticket)
    expected = {"campaign_id": link["campaign_id"], "operation_id": link["evaluation_id"],
                "kind": "evaluation", "run_id": link["left_parent"]["run_id"],
                "evaluation_id": link["evaluation_id"]}
    identity = request["gpu_admission_sha256"]
    current = gpu._read(gpu._GLOBAL_ROOT / "current.json")
    if (admission["schema_version"] != 1 or admission["owner_pid"] != pid
            or admission["boot_id"] != gpu._boot_id() or admission["context"] != expected
            or digest(admission) != identity
            or current != {"schema_version": 1, "ticket": ticket, "admission_sha256": identity}):
        raise ContractError("native evaluator differs from the original admitted evaluation job")
    # Keep the duplicate open through process exit, never perform LOCK_UN.


def _frozen_copy(directory: Path, originals: Json, *, limit: int, deadline: float,
                 create_directory: bool = True) -> None:
    """Copy only the parent's two held readable originals, with a bounded hash buffer."""
    closed(originals, {"inference.json", "weights.pt"})
    if sum(row["size"] for row in originals.values()) > limit:
        raise ContractError("evaluation inference bytes exceed original parent budget")
    if create_directory:
        directory.mkdir()
    for name, row in originals.items():
        closed(row, {"fd", "size", "sha256"})
        fd = row["fd"]
        before = os.fstat(fd)
        if (fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE != os.O_RDONLY
                or not stat.S_ISREG(before.st_mode) or before.st_size != row["size"]):
            raise ContractError("evaluation inference descriptor is not its declared readonly file")
        checksum = hashlib.sha256()
        with (directory / name).open("xb") as output:
            for offset in range(0, row["size"], 65536):
                remaining(deadline)
                length = min(65536, row["size"] - offset)
                data = os.pread(fd, length, offset)
                if len(data) != length:
                    raise ContractError("evaluation inference original truncated")
                checksum.update(data)
                output.write(data)
        if checksum.hexdigest() != row["sha256"]:
            raise ContractError("evaluation inference digest mismatch")
        os.close(fd)


def _contexts(groups: tuple[Any, ...], registry: dict[str, RuntimePolicyBinding], *, actions: Any,
              rules: Any, neural: Json, linkage: Json, deadline: float) -> dict[str, Json]:
    from gf_common.diverse_actions import NumericCosts
    from gf_models.structured_runtime import own_game_worker_settings_v3
    from gf_training.rust_player_storage import PolicyJournalContext

    static = {}
    for label, binding in registry.items():
        options = binding.policy_options
        kind = binding.model_id
        caps, costs, _, _ = own_game_worker_settings_v3(kind, actions, options, rules=rules)
        policy: Json = {"kind": "refresh" if kind == "heuristic_refresh" else kind,
            "checkpoint": None, "epoch": 0, "limits": None, "attack_threshold": 12,
            "numeric_costs": asdict(costs)}
        metadata: Json = {"policy": label, "model_id": kind, "caps": asdict(caps), "numeric_costs": asdict(costs)}
        if kind == "mlp":
            assert options is not None
            parent = linkage["left_parent"]
            model, inference = options["model"], options["inference"]
            policy.update(checkpoint=parent["inference_sha256"], epoch=parent["generation"], model_version="5",
                limits={"max_decisions": model["temporal"]["max_decisions"],
                        "max_episode_events": model["event"]["max_episode"],
                        "max_interval_events": model["event"]["max_interval"],
                        "max_candidates": inference["max_candidates"], "max_positions": model["max_positions"],
                        "aggregate_window": model["event"]["aggregate_window"]})
            metadata["neural"] = neural["policies"][label]
        elif kind == "heuristic_refresh":
            assert options is not None
            policy["attack_threshold"] = options["attack_threshold"]
            metadata["baseline_options"] = options
        static[label] = policy, metadata

    default_costs = asdict(NumericCosts())
    run = linkage["evaluation_id"]
    return {episode.episode_id: {"run_id": run, "trial": run, "episode_id": episode.episode_id,
                "actions": actions, "rules": rules, "numeric_costs": default_costs, "deadline": deadline, "clock": None,
                "policies": tuple(PolicyJournalContext(static[label][0] | {"seed": seed},
                    static[label][1] | {"sampling_seed": seed})
                    for label, seed in zip(episode.policies, episode.sampling_seeds, strict=True))}
            for group in groups for episode in group.episodes}


def _mount_identity(mount: Any) -> int:
    major, minor = mount.device.split(":")
    return os.makedev(int(major), int(minor))


def _episodes(groups: tuple[Any, ...], reports: list[Json], writer: Any) -> list[EpisodeResult]:
    results = []
    for (group, spec), row in zip(((pair, ep) for pair in groups for ep in pair.episodes), reports, strict=True):
        actual = row["report"]
        if (row["episode"] != spec.episode_id or actual["end_kind"] != "natural"
                or actual["error"] is not None or actual["cleanup_errors"]
                or actual["inference_released"] is not True or actual["storage_accepted"] is not True):
            raise ContractError("native evaluation requires one healthy accepted terminal per planned episode")
        results.append(EpisodeResult(spec.episode_id, spec.pair_id, group.seed, spec.policies,
            game_id=actual["game"], outcome=actual["outcome"], end_kind=actual["end_kind"],
            decisions=actual["decisions"], replay_reconciled=True,
            first_player=writer.encoders[spec.episode_id].first_player))
    return results


def _evaluation_report(episodes: list[EpisodeResult], groups: tuple[EpisodeGroup, ...], *,
                       evaluation: Json, group_health: list[Json], deadline: float,
                       wall_seconds: float) -> Json:
    from gf_evaluation.evaluation import report

    scores = report(episodes, groups, groups_health=group_health, deadline=deadline,
                    wall_seconds=wall_seconds, bootstrap_samples=evaluation["bootstrap_samples"],
                    bootstrap_seed=evaluation["bootstrap_seed"])
    for row in scores["episodes"]:
        for key in ("elapsed_seconds", "candidate_counts", "inference_latency_ms",
                    "inference_latency_by_policy", "search_latency_ms", "search_attempts"):
            row[key] = None
    scores["inference_latency_scope"] = None
    return scores


class _Child:
    def __init__(self, request: Json, *, originals: Json | None = None) -> None:
        self.request = request
        self.originals = originals
        self.runtime: Any = None
        self.matches: Any = None
        self.writer: Any = None
        self.service: Any = None
        self.checkpoint: str | None = None
        self.work: Path | None = None
        self.work_identity: tuple[int, int] | None = None
        self.inventory: Any = None
        self.pending: Any = None
        self.started = time.monotonic()

    async def collect(self) -> tuple[str, str]:
        from gf_cli import _code_provenance
        from gf_cli.config import _card_server_type, group_pack_storage
        from gf_cli.rust_player_native_evaluation import native_evaluation_identity
        from gf_common.card_instance import GROUPED_GENERATOR_V7, action_config_v3
        from gf_common.card_instance_collection import (
            checked_hpo_evaluation_manifest,
            hpo_evaluation_groups,
        )
        from gf_common.card_instance_rules import card_instance_rules
        from gf_common.hpo_storage import check_staged_collection_destinations, hpo_diagnostics
        from gf_common.schedule import serialize_schedule
        from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
        from gf_models.hpo_config import hpo_model_config
        from gf_models.rust_player import RustPlayerInference
        from gf_models.rust_player_device import (
            CudaCheckpointProfile,
            RustPlayerDeviceAccount,
            admit_native_evaluation_cuda,
        )
        from gf_models.shared_registry import publication
        from gf_models.structured_artifacts import load_game_inference_v4
        from gf_models.structured_config import InferenceBindingV2
        from gf_simulator_client.card_instance_runtime import CardInstanceRuntimeEvidence
        from gf_simulator_client.rust_player import RustPlayerRuntime
        from gf_training.card_instance_collection import collection_metadata
        from gf_training.card_instance_collection_source import (
            validate_shared_testserver_collection,
        )
        from gf_training.rust_player_matches import RustMatchPump
        from gf_training.rust_player_storage import (
            EpisodeEncodingContext,
            RustPlayerStorage,
            StorageGroup,
            episode_encoding_plan,
        )

        request = self.request
        config = request["config"]
        spec = config["hpo_spec"]
        if (request["schema_version"] not in (1, 2) or digest(config) != request["config_sha256"]
                or spec["schema_version"] != 6 or config["run"]["split"] != "validation"
                or request["runtime"] != NATIVE_BATCHED_EVALUATION
                or spec["operating"]["checkpoint_evaluation"]["runtime"] != request["runtime"]):
            raise ContractError("authenticated native HPO6 evaluation launch required")
        binary = native_evaluation_identity()
        if binary != request["evaluation_native_identity"]:
            raise ContractError("native evaluator differs from the actual campaign extension/build")
        link = request["linkage"]
        label = link["left_parent"]["policy_label"]
        groups = hpo_evaluation_groups(link)
        registry = {label: RuntimePolicyBinding(**binding) for label, binding in request["bindings"].items()}
        options = registry[label].policy_options
        actions = action_config_v3(config["actions"])
        if (options is None or options["version"] != "5" or actions.generator != GROUPED_GENERATOR_V7
                or options["expected_manifest_digest"] != link["left_parent"]["inference_sha256"]):
            raise ContractError("native evaluator requires original grouped v7 Model5 binding")
        self.checkpoint = options["expected_manifest_digest"]
        rules = card_instance_rules()
        model = hpo_model_config(options["model"], layout=layout)
        binding = InferenceBindingV2(**options["inference"])
        if binding.device != "cuda:0":
            raise ContractError("native evaluator requires admitted CUDA serving role")
        profile = CudaCheckpointProfile(model, binding, layout=layout)
        width = min(config["run"]["concurrency"], len(groups))
        geometry = spec["runtime"]
        cap = (request["managed_cuda_bytes"] if request["schema_version"] == 2
               else spec["operating"]["managed_cuda_bytes"])
        admission = admit_native_evaluation_cuda(profile, game_concurrency=width,
            max_batch_size=geometry["max_batch_size"], global_bytes=cap)
        server = _card_server_type(config["server"], corrected=True)(**config["server"])
        output = Path(request["output"])
        storage = group_pack_storage(config["storage"])
        settings = storage.settings()
        work_root = Path(config["storage"]["collection_work_root"])
        deadline, cleanup = request["execution_deadline"], request["cleanup_deadline"]
        run = link["evaluation_id"]
        durable = settings.db_root / run
        work_mount, durable_mount = check_staged_collection_destinations(
            work_root, output, catalog_root=settings.db_root, originals=durable)
        work_root.mkdir(parents=True, exist_ok=True)
        self.work = Path(tempfile.mkdtemp(prefix="evaluation-", dir=work_root))
        identity = self.work.lstat()
        self.work_identity = identity.st_dev, identity.st_ino
        if identity.st_dev != _mount_identity(work_mount):
            raise ContractError("evaluation workspace moved off original tmpfs")
        frozen = self.work / "inference"
        _frozen_copy(frozen, request["originals"] if self.originals is None else self.originals,
            limit=spec["operating"]["parent_budget_bytes"], deadline=deadline)
        model_cpu, _ = load_game_inference_v4(frozen, expected_digest=self.checkpoint, model=model,
            binding=replace(binding, device="cpu"), action_config_hash=options["action_config_hash"],
            action_contract=actions.action_contract, rules=rules, _durable_only=True)
        account = RustPlayerDeviceAccount.serving_only(profile, global_bytes=cap)
        self.service = RustPlayerInference(device=binding.device, cache_entries=1,
            cache_weight_bytes=cap, visibility=options["cuda_visible_devices"], device_account=account,
            inference_recipe=BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE)
        self.service._publish_payload(model, binding, publication(model_cpu, self.checkpoint), self.checkpoint)
        del model_cpu
        self.service.bind_collection((self.checkpoint,), game_concurrency=width,
            max_batch_size=admission["max_batch_size"], scheduled_sequence_seats=width)
        self.runtime = RustPlayerRuntime({"scheduler": "tokio",
            "player_worker_threads": geometry["player_worker_threads"], "game_concurrency": width,
            "max_batch_size": admission["max_batch_size"], "formation_wait_ms": 1.0,
            "storage_bytes": settings.budget_bytes, "storage_queue": width,
            "runtime_identity": self.service.runtime}, service=self.service)
        self.matches = RustMatchPump(self.runtime)
        workspace = StorageBudget(settings, deadline, name="native evaluation writer", phase="evaluation")
        self.service.begin_collection_metrics()
        execution_started = time.monotonic()
        contexts = _contexts(groups, registry, actions=actions, rules=rules, neural=request["neural_inputs"],
                             linkage=link, deadline=deadline)
        plans = tuple(episode_encoding_plan(EpisodeEncodingContext(**row, runtime_evidence={}))
                      for row in contexts.values())
        grouped = tuple(StorageGroup(group.episodes[0].episode_id,
            tuple(episode.episode_id for episode in group.episodes),
            {"seed": group.seed, "episode_ids": [episode.episode_id for episode in group.episodes]})
            for group in groups)
        output.mkdir(parents=True, exist_ok=False)
        try:
            self.writer = RustPlayerStorage(self.runtime, durable, run_id=run, contexts=(),
                groups=grouped, settings=settings, workspace=workspace, workspace_bytes=workspace.limit,
                deadline=deadline, cleanup_deadline=cleanup, deferred_contexts=True, context_plans=plans,
                work_directory=self.work / "originals",
                durable_mount=(Path(durable_mount.mount_point), _mount_identity(durable_mount)),
                native_rollout=True, actor_owned_journal=True, evaluation=True)
        except (Exception, asyncio.CancelledError) as original:
            owner = vars(original).get("cleanup_owner")
            if type(owner) is RustPlayerStorage:
                self.writer = owner
            raise
        if server.source_dir is None:
            raise ContractError("native evaluation requires the original managed Simulator source")
        evidence = CardInstanceRuntimeEvidence(Path(server.binary), Path(server.source_dir),
            deadline=deadline, contract=actions.action_contract)
        evidence.preflight()
        evaluated = await self.matches.execute(groups, contexts, self.writer,
            server=server, actions=actions, max_decisions=config["run"]["max_decisions"], output=self.work,
            execution_deadline=deadline, cleanup_deadline=cleanup, game_concurrency=width,
            run_id=run, batch_id=run, evidence=evidence, http_diagnostics=hpo_diagnostics(spec["storage"]),
            operation_id=run, progress=_progress, player_worker_threads=geometry["player_worker_threads"])
        metrics = self.service.end_collection_metrics()
        await self._finish_inference()
        code = _code_provenance(deadline)
        runtime = {"runtime": NATIVE_BATCHED_EVALUATION,
            "inference_recipe": BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE, "formation_wait_ms": 1.0,
            "game_concurrency": width, "max_batch_size": admission["max_batch_size"], "evaluation_id": run,
            "gpu_ticket": link["gpu_ticket"], "inference_sha256": self.checkpoint, "pid": os.getpid(),
            "extension_sha256": binary["extension_sha256"], "build": {k: binary["build"][k] for k in BUILD_KEYS}}
        retirement = {"completed_reports": evaluated.reports, "inference_joined": True, "simulator_stopped": True,
                      "accepted_records_sha256": digest(evaluated.accepted)}
        episodes = _episodes(groups, evaluated.reports, self.writer)
        group_health = [evaluated.completed_groups[j] for j in range(len(groups))]
        scores = _evaluation_report(episodes, groups, evaluation=config["evaluation"], group_health=group_health,
            deadline=deadline, wall_seconds=time.monotonic() - self.started)
        scores.update(healthy=scores["comparison_valid"], native_inference=metrics,
                      startup_seconds=execution_started - self.started)
        result_blobs = tuple((row["episode_id"] + "/result.json", (canonical(row) + "\n").encode())
                             for row in scores["episodes"])
        result_receipts = self.writer.store_controls(result_blobs)
        report_sha, _ = self.writer.store_control("report.json", (canonical(scores) + "\n").encode())
        self.inventory = self.writer.inventory()
        files = [{"path": name, "bytes": size, "sha256": checksum}
                 for name, size, checksum in self.inventory.rows]
        files.extend({"path": name, "bytes": size, "sha256": checksum}
                     for (name, _), (checksum, size) in zip(result_blobs, result_receipts, strict=True))
        files.sort(key=lambda row: row["path"])
        manifest = collection_metadata(actions=actions, config=config,
            runtime_evidence=[evaluated.receipts[j] for j in range(len(groups))],
            schedule=serialize_schedule(groups, 4), inventory=files, policies=list(registry),
            bots_revision=code["revision"], policy_bindings=registry,
            neural_inputs=request["neural_inputs"], _hpo=True)
        manifest.update(schema_version=8, collection_role="hpo-evaluation", linkage=link,
            kind="card-instance-collection", run_id=run, command="evaluate", status="complete",
            schedule_schema_version=4, code=code, inputs=request["inputs"], groups=group_health,
            episodes=scores["episodes"], resource_admission=admission, report_sha256=report_sha,
            execution_runtime=runtime, logical_retirement=retirement)
        checked_hpo_evaluation_manifest(json.loads(canonical(manifest)))
        validate_shared_testserver_collection(manifest)
        manifest_sha, _ = self.writer.store_control("manifest.json", (canonical(manifest) + "\n").encode())
        await asyncio.to_thread(self.writer.seal)
        await asyncio.to_thread(self.writer.join)
        self.pending = self.writer.take_pending_owner()
        descriptor_sha = self.pending.publish_evaluation(output, deadline=request["publication_deadline"])
        return manifest_sha, descriptor_sha

    async def _finish_inference(self) -> None:
        if self.runtime is not None:
            await asyncio.to_thread(self.runtime.join)
            if self.service is not None and self.checkpoint in self.service.references:
                self.service.evict(self.checkpoint, dispatcher=self.runtime.dispatcher)
            self.runtime = None
        # If creation failed before a runtime was returned, any serving state
        # belongs only to this dying process. No Simulator/Writer has started.

    async def cleanup(self, *, failed: bool) -> None:
        errors: list[Exception] = []

        def attempt(action: Any, *args: Any) -> None:
            try:
                action(*args)
            except Exception as error:  # noqa: BLE001 -- later independent owners still retire.
                errors.append(error)

        if failed:
            if self.runtime is not None:
                attempt(self.runtime.cancel, "native evaluation interrupted")
            if self.writer is not None and self.writer._thread.is_alive():
                attempt(self.writer.cancel, "native evaluation interrupted")
        if self.matches is not None:
            for managed in self.matches.servers.values():
                try:
                    if not managed.stopped:
                        await managed.stop()
                    await self.matches.settle_http(managed, deadline=self.request["cleanup_deadline"], abnormal=failed)
                    if not managed.stopped or any(not task.done() for task in managed.drainers):
                        raise ContractError("native evaluation Simulator retirement is unconfirmed")
                except Exception as error:  # noqa: BLE001 -- continue independent retirement.
                    errors.append(error)
            if self.matches._pending_http:
                errors.append(ContractError("native evaluation HTTP retirement is unconfirmed"))
        try:
            await self._finish_inference()
        except Exception as error:  # noqa: BLE001 -- proceed to original writer and files.
            errors.append(error)
        writer_retired = self.writer is None
        if self.writer is not None:
            try:
                if self.writer._thread.is_alive():
                    try:
                        await asyncio.to_thread(self.writer.close)
                    except (ContractError, RuntimeError):
                        if not self.writer.staging_input_retired():
                            raise
                self.writer.close_unclaimed_training()
                writer_retired = self.writer.staging_input_retired()
                if not writer_retired:
                    raise ContractError("native evaluation writer retirement is unconfirmed")
            except Exception as error:  # noqa: BLE001 -- collect the exact original cleanup failure.
                errors.append(error)
        if writer_retired:
            for resource in (self.pending, self.inventory):
                if resource is not None:
                    attempt(resource.close)
        if errors:
            first, *later = errors
            for cleanup_failure in later:
                first.add_note("later native evaluation cleanup: " + str(cleanup_failure))
            raise first
        if self.work is not None:
            current = self.work.lstat()
            if (current.st_dev, current.st_ino) != self.work_identity:
                raise ContractError("native evaluation workspace identity changed")
            shutil.rmtree(self.work)

    def cuda_evidence(self) -> Json:
        if self.service is None:
            return {}
        import torch
        return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(0)}


class _FreshChild:
    """Reuse the paired Fresh collector with a process-local scoped ledger."""

    def __init__(self, request: Json, originals: Json | None, authority: Any) -> None:
        self.request, self.originals, self.authority = request, originals, authority
        self.job: Any = None
        self.provider: Any = None
        self.observation: Any = None
        self.error: BaseException | None = None
        self.workspace: tuple[Path, tuple[int, int]] | None = None
        self.resources: Json = {}

    async def collect(self) -> tuple[str, str]:
        from gf_cli.card_instance import collect_hpo_evaluation
        from gf_cli.config import LoadedConfig, RunConfigV2
        from gf_cli.hpo_config import HPOExperimentConfig, normalized_rust_player_hpo
        from gf_cli.hpo_evaluation import HpoEvaluationPlan, _HpoEvaluationCleanupObservation
        from gf_common.card_instance import ActionConfigV3
        from gf_common.card_instance_collection import hpo_evaluation_groups
        from gf_common.card_instance_rules import card_instance_rules
        from gf_models.card_instance_artifacts import RetainedGameArtifacts
        from gf_training.group_pack_source import open_artifact_source
        from gf_training.hpo_gpu_lease import borrow_live_evaluation_gpu_job
        from gf_training.rust_player_evaluation import ScopedRustEvaluationData

        request = self.request
        if self.originals is None:
            raise ContractError("actual scoped Fresh inference descriptors required")
        inputs = tuple(request["inputs"])
        base = normalized_rust_player_hpo(request["base_config"], inputs=inputs)
        run = {**request["config"]["run"]}
        run["seeds"], run["sampling_seeds"] = tuple(run["seeds"]), tuple(run["sampling_seeds"])
        if (type(base.config) is not HPOExperimentConfig or not isinstance(base.config.run, RunConfigV2)
                or type(base.config.actions) is not ActionConfigV3):
            raise ContractError("scoped Fresh scorer requires original HPO6 training config")
        config = replace(base.config, run=type(base.config.run)(**run))
        if (canonical(asdict(config)) != canonical(request["config"])
                or digest(request["config"]) != request["config_sha256"]):
            raise ContractError("Fresh evaluator config differs from the exact projection")
        projected = LoadedConfig(config, request["config"], request["config_sha256"], inputs)
        self.job = borrow_live_evaluation_gpu_job(self.authority, max_workers=base.config.run.max_participant_workers)
        link = request["linkage"]
        bindings = {name: RuntimePolicyBinding(**binding) for name, binding in request["bindings"].items()}
        output = Path(request["output"])
        frozen = output.parent / f".{link['evaluation_id']}.inference"
        label = link["left_parent"]["policy_label"]
        options = bindings[label].policy_options
        if options is None or options["checkpoint"] != str(frozen):
            raise ContractError("Fresh evaluator reads only its separate frozen copy")
        limits = request["live_deadlines"]
        deadline = deadline_seconds(limits["execution_bits"])
        work = deadline_seconds(limits["work_bits"])
        plan = HpoEvaluationPlan.create(hpo_evaluation_groups(link), bindings, output, link,
            started_monotonic=deadline_seconds(request["started_bits"]),
            admission_deadline=deadline_seconds(limits["admission_bits"]), execution_deadline=deadline,
            work_deadline=work, wall_deadline=deadline_seconds(limits["wall_bits"]))
        output.parent.mkdir(exist_ok=True)  # Stage inputs before the collector creates its output.
        frozen.mkdir()
        identity = frozen.lstat()
        if not stat.S_ISDIR(identity.st_mode):
            raise ContractError("Fresh evaluation workspace identity changed")
        self.workspace = frozen, (identity.st_dev, identity.st_ino)
        _frozen_copy(frozen, self.originals, limit=config.hpo_spec["operating"]["parent_budget_bytes"],
            deadline=deadline, create_directory=False)
        self.provider = RetainedGameArtifacts.for_hpo_registry(bindings, base.config.actions,
            rules=card_instance_rules(), pool_size=1, max_owned_bytes=config.hpo_spec["operating"]["parent_budget_bytes"],
            preflight_deadline=deadline, finalization_deadline=work)
        data = ScopedRustEvaluationData(self.job, self.provider, request)
        self.observation = _HpoEvaluationCleanupObservation(plan, self.job, self.provider)
        try:
            result = await collect_hpo_evaluation(projected, plan, gpu_job=self.job, artifact_inputs=self.provider,
                _cleanup_observation=self.observation, _rust_evaluation_data=data, progress=_progress)
        except BaseException as error:
            self.error = error
            raise
        from gf_models.arrays import sha256
        source = open_artifact_source(result.locator, deadline=work,
            max_owned_bytes=config.hpo_spec["operating"]["source_budget_bytes"])
        try:
            return hashlib.sha256(source.read("manifest.json")).hexdigest(), sha256(result.locator.path, work)
        finally:
            source.close()

    async def cleanup(self, *, failed: bool) -> None:
        if self.observation is not None:
            self.observation.require_core_retired(error=self.error or ContractError("original Fresh completion"))
            self.observation.release_artifacts()
        if self.job is not None:
            self.resources = asdict(self.job.confirm_termination())
            self.job.close()
        if self.workspace is not None:
            path, identity = self.workspace
            current = path.lstat()
            if not stat.S_ISDIR(current.st_mode) or (current.st_dev, current.st_ino) != identity:
                raise ContractError("Fresh evaluation workspace identity changed")
            shutil.rmtree(path)
            self.workspace = None

    def cuda_evidence(self) -> Json:
        return self.resources


async def _run(request: Json, *, originals: Json | None = None, authority: Any = None) -> int:
    live = request.get("schema_version") == 2
    child: Any
    if live:
        child = (_FreshChild(request, originals, authority) if request["runtime"] == "fresh"
                 else _Child(request, originals=originals))
    else:
        child = _Child(request)
    loop = asyncio.get_running_loop()
    work = asyncio.create_task(child.collect())
    failure: str | None = None

    def stop(*, timed_out: bool = False) -> None:
        nonlocal failure
        if not work.done() and failure is None:
            failure = ("TimeoutError: native evaluation publication deadline" if timed_out
                       else "CancelledError: native evaluation interrupted")
            work.cancel()

    publication = loop.call_at(request["publication_deadline"], lambda: stop(timed_out=True))
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, stop)
    manifest_sha = descriptor_sha = None
    try:
        try:
            manifest_sha, descriptor_sha = await work
        except (Exception, asyncio.CancelledError) as original:  # noqa: BLE001 -- retire actual owners first.
            if failure is None:
                failure = f"{type(original).__name__}: {original}"
        finally:
            publication.cancel()
        # Handlers remain installed. Further signals do not interrupt the
        # original cleanup or its receipt, and the wall deadline bounds it.
        async with asyncio.timeout_at(request["cleanup_deadline"]):
            await child.cleanup(failed=failure is not None)
        result = {"kind": "rust-player-live-evaluation-child-v2" if live else "rust-player-evaluation-child-v1",
            "request_sha256": digest(request), "pid": os.getpid(), "cleanup_confirmed": True,
            "manifest_sha256": manifest_sha, "descriptor_sha256": descriptor_sha, "error": failure}
        if live:
            result["cuda"] = child.cuda_evidence()
        _emit(result)
        return int(failure is not None)
    finally:
        for signum in (signal.SIGTERM, signal.SIGINT):
            loop.remove_signal_handler(signum)


def main() -> int:
    seals = fcntl.fcntl(sys.stdin.fileno(), LINUX_F_GET_SEALS)
    if seals & LINUX_REQUIRED_LAUNCH_SEALS != LINUX_REQUIRED_LAUNCH_SEALS:
        raise ContractError("native evaluation requires its immutable launch descriptor")
    raw = sys.stdin.buffer.read(16 * 1024**2 + 1)
    if len(raw) > 16 * 1024**2:
        raise ContractError("oversized native evaluation launch")
    shared = {"schema_version", "runtime", "config", "config_sha256", "inputs", "output", "linkage",
        "bindings", "neural_inputs", "originals", "evaluation_native_identity", "execution_deadline",
        "publication_deadline", "cleanup_deadline"}
    body = json.loads(raw)
    live = len(sys.argv) == 4 and sys.argv[1] == "--live"
    request = closed(body, shared | ({"base_config", "live_admission_sha256", "live_deadlines",
        "managed_cuda_bytes", "panel_sha256", "started_bits"} if live else {"gpu_lock_fd", "gpu_admission_sha256"}))
    if canonical(request).encode() != raw:
        raise ContractError("native evaluation launch requires exact canonical bytes")
    if live:
        from gf_training.rust_player_supervision import LiveEvaluationAdmission

        authority = LiveEvaluationAdmission(sys.stdin.fileno(), request, request_sha256=digest(request))
        limits = request["live_deadlines"]
        if (time.monotonic() >= deadline_seconds(limits["admission_bits"])
                or any(request[field] != deadline_seconds(limits[key]) for field, key in (
                    ("execution_deadline", "execution_bits"), ("publication_deadline", "work_bits"),
                    ("cleanup_deadline", "wall_bits")))):
            raise ContractError("live evaluation execution/retirement clocks differ from the original grant")
        originals = {name: {**row, "fd": int(fd)} for (name, row), fd in zip(
            sorted(request["originals"].items()), sys.argv[2:], strict=True)}
        return asyncio.run(_run(request, originals=originals, authority=authority))
    _require_gpu_admission(request)
    return asyncio.run(_run(request))


if __name__ == "__main__":
    raise SystemExit(main())
