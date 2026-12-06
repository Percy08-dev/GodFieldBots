"""Concrete native game/real writer collection, independent of PPO numerics."""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
import traceback
from collections.abc import Callable
from contextlib import suppress
from copy import deepcopy
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

from gf_common.card_instance import is_grouped_generator
from gf_common.diverse_actions import NumericCosts
from gf_common.domain import ContractError, EpisodeGroup, Json, digest, group_health_failures
from gf_common.hpo_progress import ProgressCallback, observe
from gf_common.hpo_storage import (
    check_collection_destinations,
    check_staged_collection_destinations,
)
from gf_common.rust_player import (
    LEARNED_POLICY_KINDS,
    SEQUENCE_MODEL_KINDS,
    actor_owned_journal_profile,
    deadline_seconds,
)
from gf_common.rust_ppo_source import source_encoder, source_mode
from gf_common.schedule import serialize_schedule
from gf_models.structured_config import temporal_window_size
from gf_models.structured_runtime import own_game_worker_settings_v3
from gf_simulator_client.card_instance_runtime import CardInstanceRuntimeEvidence
from gf_simulator_client.rust_player import RustPlayerRuntime
from gf_training.rust_player_lineage import validate_record_shape
from gf_training.rust_player_matches import RustMatchPump, uses_prejoin
from gf_training.rust_player_registry import RustRunRegistry
from gf_training.rust_player_source import RustPlayerOriginals
from gf_training.rust_player_storage import (
    EpisodeEncodingPlan,
    PolicyJournalContext,
    RecordingArtifacts,
    RecordingBudget,
    RustPlayerStorage,
    StorageGroup,
    WriterTrainingEpisode,
)

_ISSUER = object()


def _unhealthy_collection(reports: list[Json], groups: dict[int, Json]) -> ContractError:
    error = ContractError("native training requires healthy natural completion of every game")
    with suppress(BaseException):
        from gf_common.rust_player_failure import (
            MAX_ACTION_REJECTIONS,
            TERMINAL_CLOSURES,
            action_rejection,
            attach_failure_observations,
        )

        counts = dict.fromkeys(TERMINAL_CLOSURES, 0)
        counts.update(storage_not_accepted=0, inference_not_released=0, episode_failures=0,
                      episode_cleanup_failures=0)
        rejections: list[Json] = []
        for row in reports:
            report = row["report"]
            closure = report["end_kind"]
            counts[closure if closure in TERMINAL_CLOSURES else "other"] += 1
            counts["storage_not_accepted"] += report["storage_accepted"] is not True
            counts["inference_not_released"] += report["inference_released"] is not True
            failure = report["error"]
            counts["episode_failures"] += failure is not None
            counts["episode_cleanup_failures"] += bool(report["cleanup_errors"])
            if failure is not None and len(rejections) < MAX_ACTION_REJECTIONS:
                rejected = action_rejection(row.get("episode"), failure)
                if rejected is not None:
                    rejections.append(rejected)
        counts["group_health_failures"] = sum(bool(group_health_failures(group)) for group in groups.values())
        attach_failure_observations(error, {"terminal": counts, "action_rejections": rejections})
    return error

class RustCollectedBatch:
    def __init__(self, issuer: object, collector: RustPlayerCollector, plan: Any,
                 writer: RustPlayerStorage, pending: Any, manifest_sha256: str,
                 capture_sha256: str, retirement_sha256: str, *,
                 training: tuple[WriterTrainingEpisode, ...] = (), pack_verification: Json | None = None,
                 manifest: Json | None = None, report: Json | None = None, metadata_lease: Any = None) -> None:
        if issuer is not _ISSUER:
            raise ContractError("actual native/writer collection owner required")
        self.collector, self.registry, self._plan = collector, collector.registry, plan
        self._writer, self._pending = writer, pending
        self._directory, self._manifest_sha256 = plan.output, manifest_sha256
        self._capture_sha256, self._retirement_sha256 = capture_sha256, retirement_sha256
        self.originals: RustPlayerOriginals | None = None
        self._training = training
        self._pack_verification = pack_verification
        self._manifest, self._report, self._metadata_lease = manifest, report, metadata_lease
        self._closed = False
        self._cleanup_children: list[Any] = []

    @property
    def directory(self) -> Path:
        return self._directory

    @property
    def plan(self) -> Any:
        return self._plan

    @property
    def writer(self) -> RustPlayerStorage:
        return self._writer

    @property
    def pending(self) -> Any:
        return self._pending

    @property
    def manifest_sha256(self) -> str:
        return self._manifest_sha256

    @property
    def capture_sha256(self) -> str:
        return self._capture_sha256

    @property
    def retirement_sha256(self) -> str:
        return self._retirement_sha256

    @property
    def pack_verification(self) -> Json | None:
        return None if self._pack_verification is None else dict(self._pack_verification)

    def require(self, registry: RustRunRegistry, plan: Any) -> None:
        registry.require()
        if (self._closed or self.registry is not registry or self.plan is not plan
                or self.collector.current is not self or self.writer.runtime is not self.collector.runtime
                or not self.writer._sealed or self.writer._thread.is_alive()
                or self.writer.cleanup_errors):
            raise ContractError("collection differs from SAME actual registry/runtime/writer/plan")
        self.pending.recheck()

    def open(self) -> RustPlayerOriginals:
        self.require(self.registry, self.plan)
        if self._pack_verification is not None:
            raise ContractError("live native training collection has no decoded Pack owner")
        if self.originals is None:
            try:
                self.originals = RustPlayerOriginals(self.pending, pool=self.registry.pool,
                    settings=self.registry.config.preprocessing, deadline=self.plan.execution_deadline)
            except BaseException as error:
                from gf_training.group_pack_resources import retain_cleanup
                retain_cleanup(self, error)
                raise
        return self.originals

    def _checked_manifest(self) -> Json:
        if self._pack_verification is not None:
            self.require(self.registry, self.plan)
            assert self._manifest is not None
            return self._manifest
        owner = self.open()
        return owner.object(owner.root / "manifest.json")

    def _checked_report(self) -> Json:
        if self._pack_verification is not None:
            self.require(self.registry, self.plan)
            assert self._report is not None
            return self._report
        owner = self.open()
        return owner.object(owner.root / "report.json")

    @property
    def manifest(self) -> Json:
        manifest = self._checked_manifest()
        return deepcopy(manifest) if self._pack_verification is not None else manifest

    @property
    def report(self) -> Json:
        report = self._checked_report()
        return deepcopy(report) if self._pack_verification is not None else report

    @property
    def comparison_valid(self) -> bool:
        return self._checked_report().get('comparison_valid') is True

    def schedule_and_bindings(self) -> Json:
        manifest = self._checked_manifest()
        return deepcopy({key: manifest.get(key) for key in ('schedule', 'policy_bindings')})

    def close(self) -> None:
        if self._closed:
            return
        from gf_training.group_pack_resources import close_resources
        close_resources(self, [self.originals, self.pending])
        self._manifest = self._report = self._pack_verification = None
        for episode in self._training:
            episode.close()
        self._training = ()
        if self._metadata_lease is not None:
            self._metadata_lease.close()
            self._metadata_lease = None
        self._closed = True


def resident_waves(groups: tuple[tuple[str | None, int], ...], *, current: str,
                   fits: Callable[[int, int], bool]) -> tuple[tuple[int, ...], ...]:
    """Return original group indices, with each historical digest used in one wave."""
    by_version: dict[str | None, list[int]] = {}
    for index, (checkpoint, _) in enumerate(groups):
        by_version.setdefault(checkpoint, []).append(index)
    distinct = 1 + len(by_version.keys() - {None, current})
    if fits(distinct, sum(seats for _, seats in groups)):
        return (tuple(range(len(groups))),)
    neutral = sorted(by_version.pop(None, []) + by_version.pop(current, []))
    waves: list[tuple[int, ...]] = []
    wave = neutral
    versions = 1
    seats = sum(groups[index][1] for index in wave)
    for indices in by_version.values():
        extra = sum(groups[index][1] for index in indices)
        if wave and not fits(versions + 1, seats + extra):
            if not fits(versions, seats):
                raise ContractError("CUDA cannot admit the current policy's collection wave")
            waves.append(tuple(sorted(wave)))
            wave, versions, seats = [], 1, 0
        if not fits(versions + 1, seats + extra):
            raise ContractError("CUDA cannot admit the current policy and one historical opponent")
        wave.extend(indices)
        versions += 1
        seats += extra
    if wave:
        if not fits(versions, seats):
            raise ContractError("CUDA cannot admit the current policy's collection wave")
        waves.append(tuple(sorted(wave)))
    return tuple(waves)


def additional_wave_bank_bytes(groups: tuple[EpisodeGroup, ...], waves: tuple[tuple[int, ...], ...],
                               missing: dict[str, int]) -> int:
    largest = 0
    for wave in waves:
        additions = {label for index in wave for episode in groups[index].episodes
                     for label in episode.policies if label in missing}
        largest = max(largest, sum(missing[label] for label in additions))
    return largest


class RustPlayerCollector:
    def __init__(self, registry: RustRunRegistry) -> None:
        if type(registry) is not RustRunRegistry:
            raise ContractError("actual Rust run registry required")
        registry.require()
        self.registry, self.config = registry, registry.config
        self.declaration = registry.state["identity"]["player_runtime"]["runtime"]
        self.mode = source_mode(registry.state["effective_config"])
        self.settings = self.config.storage.settings()
        self.cleanup_deadline = deadline_seconds(registry.admission.observation["deadlines"]["term_bits"])
        numeric_limit = ({"training_numeric_bytes": self.config.hpo_spec["operating"]["numeric_budget_bytes"]}
            if self.mode is not None and registry.hpo else {})
        opponents = registry.state["effective_config"].get("hpo_spec", {}).get("training_opponents", {})
        partition = {"checkpoint_queues": True} if opponents.get("version") == "2" else {}
        if partition:
            registry.service.reuse_slots = True
            if registry.hpo and self.mode is not None:
                registry.service.compact_w8_eager_banks = True
        self.runtime = RustPlayerRuntime({key: self.declaration[key] for key in (
            "scheduler", "player_worker_threads", "game_concurrency", "max_batch_size", "formation_wait_ms")} |
            {"storage_bytes": self.settings.budget_bytes,
             "storage_queue": self.declaration["game_concurrency"],
             "runtime_identity": registry.service.runtime} | numeric_limit | partition, service=registry.service)
        self.current: RustCollectedBatch | None = None
        self._previous_consumer_settlement: str | None = None
        self._active_writer: RustPlayerStorage | None = None
        self._inventory: Any = None
        self._controls: RecordingArtifacts | None = None
        self._matches = RustMatchPump(self.runtime)
        self._servers = self._matches.servers
        self.server_history = self._matches.server_history
        self.writer_history: list[Json] = []
        self._source_control_charge: Any = None
        self._work: tuple[Path, int, int] | None = None

    def _create_work(self, root: Path, device: int) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="collection-", dir=root))
        info = work.lstat()
        self._work = work, info.st_dev, info.st_ino
        self._active_writer = None
        self._controls = None
        if info.st_dev != device:
            raise ContractError("collection workspace moved off the admitted tmpfs")
        return work

    def retire_work(self, failure: BaseException | None = None) -> None:
        if self._work is None:
            return
        writer = self._active_writer
        if (writer is not None and not writer.staging_input_retired()
                or self._matches._pending_http
                or any(not server.stopped or any(not task.done() for task in server.drainers)
                       for server in self._servers.values())):
            raise ContractError("collection tmpfs still has original activity")
        if failure is not None:
            traceback.clear_frames(failure.__traceback__)
            if writer is not None:
                writer.close_unclaimed_training()
            if self._controls is not None:
                self._controls.close()
            if self._inventory is not None:
                self._inventory.close()
                self._inventory = None
            if self._source_control_charge is not None:
                self._source_control_charge.close()
                self._source_control_charge = None
        directory, device, inode = self._work
        current = directory.lstat()
        if (current.st_dev, current.st_ino) != (device, inode):
            raise ContractError("collection tmpfs workspace identity changed")
        shutil.rmtree(directory)
        self._work = None

    def _counters(self) -> Json:
        calls = self.registry.service.calls
        return {"requests": calls["rows"], "publications": self.registry.service.registry.publications,
            "accepted": calls["accepted"], "expired": calls["expired"]}

    def _contexts(self, plan: Any, *, wave_inputs: Json | None = None) -> dict[str, Json]:
        inputs = self.registry.journal_inputs(plan.bindings) if wave_inputs is None else wave_inputs
        static_policies: dict[str, PolicyJournalContext] = {}
        rules = self.registry.local.learner._context.rules
        default_costs = asdict(NumericCosts())
        contexts = {}
        for group in plan.groups:
            for episode in group.episodes:
                policies = []
                for viewer, label in enumerate(episode.policies, 1):
                    static = static_policies.get(label)
                    if static is None:
                        binding = plan.bindings[label]
                        caps, costs, _, _ = own_game_worker_settings_v3(
                            binding.model_id, self.config.actions, binding.policy_options, rules=rules)
                        policy_costs = asdict(costs)
                        native: Json = {
                            "kind": "refresh" if binding.model_id == "heuristic_refresh" else binding.model_id,
                            "checkpoint": None, "epoch": 0, "limits": None, "attack_threshold": 12,
                            "numeric_costs": policy_costs,
                        }
                        journal = {"policy": label, "model_id": binding.model_id, "caps": asdict(caps),
                                   "numeric_costs": policy_costs}
                        if binding.model_id in LEARNED_POLICY_KINDS:
                            generation = int(Path(binding.policy_options["checkpoint"]).name)
                            if wave_inputs is None:
                                policy = self.registry.policies[generation]
                                checksum = policy.files["inference.json"]
                                canonical_label = policy.policy_binding()[0] if episode.learner_viewers is not None else label
                            else:
                                from gf_training.rust_player_registry import policy_binding_data

                                policy = self.registry.current
                                checksum = binding.policy_options["expected_manifest_digest"]
                                canonical_label, _ = policy_binding_data(model=policy.model, binding=policy.binding,
                                    directory=Path(binding.policy_options["checkpoint"]), manifest_digest=checksum,
                                    actions=self.config.actions, rules=rules)
                            native.update(checkpoint=checksum, epoch=generation,
                                limits={"max_decisions": policy.model.temporal.max_decisions,
                                    "max_episode_events": policy.model.event.max_episode,
                                    "max_interval_events": policy.model.event.max_interval,
                                    "max_candidates": policy.binding.max_candidates,
                                    "max_positions": policy.model.max_positions,
                                    "aggregate_window": policy.model.event.aggregate_window})
                            if policy.model.version == "5":
                                native["model_version"] = "5"
                            journal["neural"] = inputs["policies"][label]
                            journal["policy"] = canonical_label
                        elif binding.model_id == "heuristic_refresh":
                            native["attack_threshold"] = binding.policy_options["attack_threshold"]
                            journal["baseline_options"] = binding.policy_options
                        static = static_policies[label] = PolicyJournalContext(native, journal)
                    seed = episode.sampling_seeds[viewer - 1]
                    policies.append(PolicyJournalContext(
                        static.native | {"seed": seed, "numeric_costs": dict(static.native["numeric_costs"])},
                        static.journal | {"sampling_seed": seed, "caps": dict(static.journal["caps"]),
                            "numeric_costs": dict(static.journal["numeric_costs"])}))
                contexts[episode.episode_id] = {"run_id": self.registry.state["run_id"],
                    "trial": plan.linkage["batch_id"], "episode_id": episode.episode_id,
                    "actions": self.config.actions, "rules": rules,
                    "numeric_costs": default_costs, "policies": (policies[0], policies[1]),
                    "deadline": plan.execution_deadline, "clock": None}
                explicit = episode.learner_viewers is not None
                if explicit or self.mode is not None:
                    from gf_common.schedule import scheduled_seats

                    declared = plan.linkage['learner_seats'][episode.episode_id]
                    viewers = scheduled_seats(declared, explicit=explicit)
                    if explicit:
                        if viewers != episode.learner_viewers:
                            raise ContractError("original plan requires explicit matching learner seats")
                        contexts[episode.episode_id].update(learner_viewers=viewers, native_training=self.mode is not None)
                    elif viewers != (episode.learner_viewer,):
                        raise ContractError("original plan requires explicit matching learner seat")
                    else:
                        contexts[episode.episode_id]['learner_viewer'] = episode.learner_viewer
                    for viewer in viewers:
                        learner = policies[viewer - 1].native
                        if (learner['epoch'] != plan.linkage['collection_generation']
                                or learner['checkpoint'] is None or self.mode is not None and learner['kind'] != 'mlp'):
                            raise ContractError("learner seat requires the actual parent checkpoint")
        return contexts

    async def collect(self, plan: Any, resources: Any = None, *,
                      progress: ProgressCallback | None = None) -> RustCollectedBatch:
        try:
            result = await self._collect_owned(plan, progress=progress)
        except BaseException as failure:
            if self._work is not None:
                try:
                    self.retire_work(failure)
                except BaseException as cleanup:  # noqa: BLE001 - original owners may need host retirement.
                    failure.add_note("collection tmpfs retirement unconfirmed: " + str(cleanup))
            raise
        # The inner frame and all its borrowed metadata aliases have retired.
        # Inventory retains the shared workspace through writer join and until
        # this concrete final consumer has dropped the encoder graph.
        self.current = result
        try:
            assert self._active_writer is not None and self._controls is not None
            self._active_writer.encoders.clear()
            self._controls.close()
            self._inventory.close()
            self._inventory = None
            self._source_control_charge.close()
            self._source_control_charge = None
            self.retire_work()
        except BaseException as failure:
            try:
                result.close()
            except BaseException as cleanup:  # noqa: BLE001 - retain the actual pending owner.
                failure.add_note("durable collection retirement unconfirmed: " + str(cleanup))
            raise
        self.runtime.measurement_end()
        if self.runtime.diagnostics is not None:
            self.runtime.measurement_begin(self.runtime.diagnostics.scope(run_id=self.registry.state["run_id"],
                operation_id=self.registry.admission.observation["operation_id"],
                invocation_id=self.registry.admission.observation["invocation_id"], phase="idle"))
        return result

    def _uses_native_journal(self, plan: Any) -> bool:
        games = sum(len(group.episodes) for group in plan.groups)
        return (
            self.registry.hpo
            and self.mode is not None
            and self.registry.state["model_id"] == "mlp"
            and self.config.actions.action_contract.protects_sacrifice_artifacts
            and 0 < games <= self.declaration["game_concurrency"]
            and all(binding.model_id in ("mlp", "random", "heuristic", "heuristic_refresh")
                    for binding in plan.bindings.values())
        )

    def _uses_actor_owned_journal(self, *, native_rollout: bool) -> bool:
        return native_rollout and actor_owned_journal_profile(
            self.declaration, self.config.server, self.config.model
        )

    def _resident_waves(self, plan: Any, learned: dict[str, tuple[int, str]]) -> tuple[tuple[int, ...], ...]:
        service = self.registry.service
        account = service.device_account
        current = self.registry.current.files["inference.json"]
        if (self.registry.curriculum is None or service.device == "cpu"
                or len({checkpoint for _, checkpoint in learned.values()}) < 2):
            return ()
        from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
        from gf_models.rust_player_device import CudaCheckpointProfile, sequence_scalar_geometry
        from gf_models.rust_player_sequence import cache_bytes, pending_step_bytes

        policy = self.registry.current
        profile = CudaCheckpointProfile(policy.model, policy.binding, layout=layout)
        records = []
        for group in plan.groups:
            neural = [learned[label][1] for episode in group.episodes for label in episode.policies
                      if label in learned]
            historical = set(neural) - {current}
            if len(historical) > 1:
                raise ContractError("one original trial opponent per training group required")
            records.append((next(iter(historical), None), len(neural)))
        allowed = account.serving_tensor_allowance() + account.retained_cache_tensor_bytes
        scalar, _, _ = sequence_scalar_geometry(profile)
        width = self.declaration["game_concurrency"]
        rows = min(width, self.declaration["max_batch_size"])
        cache = cache_bytes(profile.model) if service.sequence_enabled else 0
        pending = pending_step_bytes(profile.model) if service.sequence_enabled else 0

        def fits(versions: int, seats: int) -> bool:
            return (versions * profile.network_bytes + scalar + cache * min(2 * width, seats)
                    + pending * min(rows, seats)) <= allowed

        try:
            waves = resident_waves(tuple(records), current=current, fits=fits)
        except ContractError:
            if not any(network in service._slot_graphs for network in service._vacant.values()):
                raise
            # An inactive Graph can own enough GPU memory to reject a wave
            # even when its weights could fit. Retire that vacant storage
            # and ask the same planner with the actual reclaimed allowance.
            service.release_vacant_slots()
            allowed = account.serving_tensor_allowance() + account.retained_cache_tensor_bytes
            waves = resident_waves(tuple(records), current=current, fits=fits)
        return waves if len(waves) > 1 else ()

    def _learner_needs_residency(self) -> bool:
        if self.registry.curriculum is None:
            return False
        service = self.registry.service
        account = service.device_account
        if account is None or account.learner_device == "cpu":
            return False
        from gf_models.learner_cuda import learner_cuda_minima

        profile = account.learner_profile
        floor = learner_cuda_minima(profile.model, profile.binding, layout=profile.layout)["phases"]["nonempty_update_floor"]
        room = account.global_bytes - account.retained_serving_bytes
        publication = 0 if account.vacant_slots else profile.network_bytes
        post_update = 4 * profile.parameter_bytes + profile.position_bytes
        return (room - (account.host_fixed_bytes - profile.fixed_bytes) < floor
                or room < account.host_fixed_bytes + max(post_update, account.learner_tensor_bytes) + publication)

    def _writer_workspace(self, plan: Any, *, native_rollout: bool, actor_owned_journal: bool,
                          waves: bool, reserve_parent: bool) -> tuple[int, Callable[[], None] | None]:
        budget = self.registry.budget
        parent_guard = self.registry.writer.parent_budget.limit if reserve_parent else 0
        available = budget.limit - budget.used
        cap = getattr(self.config, "hpo_spec", {}).get("operating", {}).get("prejoin_retirement_workspace_bytes")
        if cap is None or self.registry.pending_artifact_retirement is None:
            return available - parent_guard, None
        retire = partial(self.registry.finish_artifact_retirement, plan.linkage["collection_generation"],
                         deadline=plan.execution_deadline)
        parent = self.registry.writer.parent_budget
        # Phase reservations already in budget.used need no second charge.
        if (cap + parent.limit - parent.used <= available
                and uses_prejoin(
                    shared=getattr(self.config.server, "shared_max_active_games", None) is not None,
                    generator=self.config.actions.generator, games=sum(len(group.episodes) for group in plan.groups),
                    game_concurrency=self.declaration["game_concurrency"], native_journal=native_rollout,
                    actor_owned_journal=actor_owned_journal, resident_waves=waves,
                )):
            return cap, retire
        retire()
        return budget.limit - budget.used - parent_guard, None

    async def _collect_owned(self, plan: Any, *,
                             progress: ProgressCallback | None = None) -> RustCollectedBatch:
        from gf_common.card_instance_rules import rule_signature
        from gf_common.card_instance_runtime import game_binding
        from gf_common.domain import EpisodeResult
        from gf_common.hpo_storage import hpo_diagnostics
        from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
        from gf_common.structured_tokens import signature
        from gf_training.structured_rollout import _owned_bytes

        self.registry.require()
        actual = self.registry.admission.observation
        http_diagnostics = hpo_diagnostics(getattr(self.config, "hpo_spec", {}).get("storage", {}))
        if http_diagnostics is not None:
            from importlib import import_module

            extension = import_module("gf_native")
            if not hasattr(extension.StorageBundle, "_http_diagnostics"):
                raise ContractError("Rust player HTTP diagnostics require the terminal bundle capability")
        configured_work = getattr(self.config.storage, "collection_work_root", None)
        if (self.current is not None and not self.current._closed
                or configured_work is not None and self._work is not None
                or (collection_generation := plan.linkage["collection_generation"]) != self.registry.state["updates"]
                or plan.execution_deadline != deadline_seconds(actual["deadlines"]["execution_bits"])):
            raise ContractError("collection differs from actual current generation/original deadline")
        originals = Path(self.config.storage.db_root)
        batch_id = plan.linkage["batch_id"]
        db_directory = originals / self.registry.state["run_id"] / "collections" / batch_id
        work_mount_config = None
        durable_mount = None
        if configured_work is not None:
            work_root = Path(configured_work)
            work_mount, mount = check_staged_collection_destinations(
                work_root, plan.output, catalog_root=originals, originals=db_directory)
            major, minor = work_mount.device.split(":")
            work_mount_config = work_root, os.makedev(int(major), int(minor))
            major, minor = mount.device.split(":")
            durable_mount = Path(mount.mount_point), os.makedev(int(major), int(minor))
        native_rollout = durable_mount is not None and self._uses_native_journal(plan)
        actor_owned_journal = self._uses_actor_owned_journal(native_rollout=native_rollout)
        if is_grouped_generator(self.config.actions.generator) and not actor_owned_journal:
            raise ContractError("grouped search requires the actual actor-owned Journal collection path")
        learned = {label: (int(Path(binding.policy_options["checkpoint"]).name),
                           binding.policy_options["expected_manifest_digest"])
                   for label, binding in plan.bindings.items() if binding.model_id in LEARNED_POLICY_KINDS}
        waves = self._resident_waves(plan, learned)
        if waves and not callable(getattr(self.runtime._native, "_start_curriculum_wave", None)):
            raise ContractError("RAM-backed curriculum waves require a matching Native wheel")
        wave_inputs: Json | None = None
        usage_bindings: dict[str, Json] = {}
        wave_witness: list[Json] = []
        last_wave: tuple[int, ...] = ()
        service = self.registry.service

        def end_wave(*, keep: set[int]) -> None:
            if self.runtime._active_routes or self.runtime._holds or self.runtime.dispatcher.checkpoint_references() \
                    or any(service.references.values()) or self.runtime._service_error is not None:
                raise ContractError("actual original inference owners remain active at RAM-backed wave boundary")
            service.end_collection()
            wave_keys = [(self.registry.state["run_id"], batch_id, episode.episode_id)
                         for index in last_wave for episode in plan.groups[index].episodes]
            reports = self.runtime.completed_reports(wave_keys)
            labels = {label for index in last_wave for episode in plan.groups[index].episodes
                      for label in episode.policies if label in learned}
            settlement = {"schema_version": 2, "kind": "rust-player-resident-wave-retirement-v2",
                "run_id": self.registry.state["run_id"], "batch_id": batch_id, "service_id": self.registry.service_id,
                "group_ordinals": list(last_wave), "reports_sha256": digest(reports), "gpu_fenced": True,
                "bindings": {label: {**usage_bindings[label], "epoch": learned[label][0]} for label in sorted(labels)}}
            folder = self.registry.directory / "retirement"
            folder.mkdir(exist_ok=True)
            path = folder / f"resident-wave-{batch_id}-{last_wave[0]:06}.json"
            settlement_sha = self.registry.writer.write(
                path, settlement, deadline=plan.execution_deadline, immutable=True)
            wave_witness.append(settlement)
            self.registry._retain_inference_cache(self.runtime, consumer_settlement_sha256=settlement_sha,
                deadline=plan.execution_deadline, keep=keep, resident_wave_path=str(path))

        def bind_wave(indices: tuple[int, ...]) -> None:
            nonlocal last_wave
            if indices == last_wave:
                return
            members = learned
            if waves:
                labels = {label for index in indices for ep in plan.groups[index].episodes for label in ep.policies}
                members = {label: item for label, item in learned.items() if label in labels}
            keep = {generation for generation, _ in members.values()}
            if last_wave and waves:
                end_wave(keep=keep)
            elif waves and self.registry.cache.keys() - keep:
                # The first wave may not need every version left by the prior update.
                if self._previous_consumer_settlement is None:
                    raise ContractError("previous collection has no positively settled inference owners")
                self.registry._retain_inference_cache(self.runtime,
                    consumer_settlement_sha256=self._previous_consumer_settlement,
                    deadline=plan.execution_deadline, keep=keep)
            checkpoints: dict[str, None] = {}
            sequence_labels = set()
            for label, (generation, _) in members.items():
                published = self.registry.publish(generation, deadline=plan.execution_deadline)
                if wave_inputs is not None and self.registry.policies[generation].journal_metadata() != wave_inputs["policies"][label]:
                    raise ContractError("loaded wave policy differs from its original Journal binding")
                checkpoint = published["checkpoint"]
                checkpoints[checkpoint] = None
                usage_bindings[label] = {"checkpoint": checkpoint,
                    "token": self.registry.cache[generation]["binding"]["token"]}
                if service.sequence_enabled and (
                        plan.bindings[label].model_id in SEQUENCE_MODEL_KINDS
                        or temporal_window_size(self.registry.policies[generation].model) is not None):
                    sequence_labels.add(label)
            if waves:
                service.release_vacant_slots()
            sequence_seats = (sum(label in sequence_labels for index in indices
                for episode in plan.groups[index].episodes for label in episode.policies)
                if service.sequence_enabled else None)
            service.bind_collection(tuple(checkpoints), game_concurrency=self.declaration["game_concurrency"],
                max_batch_size=self.declaration["max_batch_size"],
                learner_checkpoint=self.registry.current.files["inference.json"],
                **({} if sequence_seats is None else {"scheduled_sequence_seats": sequence_seats}))
            last_wave = indices

        bind_wave(waves[0] if waves else tuple(range(len(plan.groups))))
        diagnostics = self.runtime.diagnostics
        if diagnostics is not None:
            scope = diagnostics.scope(run_id=self.registry.state['run_id'],
                operation_id=actual['operation_id'], invocation_id=actual['invocation_id'],
                batch_id=plan.linkage['batch_id'], phase='collection')
            diagnostics.current_scope = scope
            self.runtime.measurement_begin(scope)
        start_counters = self._counters()
        if waves:
            wave_inputs = self.registry.journal_inputs(plan.bindings, deadline=plan.execution_deadline)
        contexts = self._contexts(plan, **({"wave_inputs": wave_inputs} if waves else {}))
        self._source_control_charge = self.registry.budget.reserve(_owned_bytes(contexts))
        # Static controls deliberately exclude the future executed process receipt.
        plans = tuple(EpisodeEncodingPlan(name, digest({key: asdict(value[key]) if key in ("actions", "rules")
            else [asdict(policy) for policy in value[key]] if key == "policies" else value[key]
            for key in value})) for name, value in contexts.items())
        groups = tuple(StorageGroup(group.episodes[0].episode_id,
            tuple(episode.episode_id for episode in group.episodes),
            {"seed": group.seed, "episode_ids": [episode.episode_id for episode in group.episodes]})
            for group in plan.groups)
        if configured_work is None and hasattr(self.config, 'hpo_spec'):
            check_collection_destinations(plan.output, db_directory, catalog_root=originals)
        # One writer remains live while the parent publishes wave receipts.
        grant, retire_before_join = self._writer_workspace(plan, native_rollout=native_rollout,
            actor_owned_journal=actor_owned_journal, waves=bool(waves),
            reserve_parent=bool(waves) or self._learner_needs_residency())
        if waves and wave_inputs is not None:
            from gf_models.pt import pt_decode_bytes

            # At most one decoder is live. Other history backings in this
            # wave can coexist with it, and each shares the fixed architecture
            # and RAM bank layout of the current policy.
            candidates = {label: wave_inputs["policies"][label] for label, (generation, _) in learned.items()
                          if generation != collection_generation}
            missing = {label for label in candidates if learned[label][0] not in self.registry.policies}
            if missing:
                bank = self.registry.current.inference.admitted_bytes
                # Already loaded banks count in budget.used. If a previous
                # wave later spills one, the closed bank returns its credit.
                additions = {label: bank + 32 * candidates[label]["files"][0]["identity"][2] + 65536
                             for label in missing}
                transient = max((max(1024**2, pt_decode_bytes(row["inference_manifest"]["weights"])) + 65536
                                 for row in candidates.values()), default=0)
                per_wave = additional_wave_bank_bytes(plan.groups, waves, additions)
                ram_limit = min(self.registry.budget.limit, actual["budget"]["managed_ram_bytes"])
                overlap = per_wave + max(transient, self.registry.writer.parent_budget.limit)
                grant = min(grant, ram_limit - self.registry.budget.used - overlap)
        if grant <= 0:
            raise ContractError("collection RAM cannot admit the Writer alongside its actual curriculum work")
        plan.output.mkdir(parents=True, exist_ok=False)
        work = None if work_mount_config is None else self._create_work(*work_mount_config)
        try:
            writer = RustPlayerStorage(self.runtime, db_directory, run_id=self.registry.state["run_id"],
                contexts=(), groups=groups, settings=self.settings, workspace=self.registry.budget,
                workspace_bytes=grant, deadline=plan.execution_deadline, cleanup_deadline=self.cleanup_deadline,
                deferred_contexts=True, context_plans=plans, training=self.mode is not None,
                work_directory=None if work is None else work / "originals", durable_mount=durable_mount,
                native_rollout=native_rollout,
                actor_owned_journal=actor_owned_journal)
        except BaseException as failure:
            owner = vars(failure).get("cleanup_owner")
            if work is not None and isinstance(owner, RustPlayerStorage):
                self._active_writer = owner
                self.writer_history.append({"writer": owner, "descriptor_sha256": None})
            raise
        self._active_writer = writer
        writer_history: Json = {'writer': writer, 'descriptor_sha256': None}
        self.writer_history.append(writer_history)
        controls = RecordingArtifacts(RecordingBudget(self.runtime.recording_account(), plan.execution_deadline))
        self._controls, self._inventory = controls, None
        inventory: Any = None
        evidence = CardInstanceRuntimeEvidence(Path(self.config.server.binary), Path(self.config.server.source_dir),
            contract=self.config.actions.action_contract)
        if work is None:
            evidence.preflight()

        def control_bytes(name: str, value: Json) -> bytes:
            controls.json(name, value)
            return controls.chunks[name][0][0]

        try:
            if work is not None:
                evidence.preflight()
            execution = await self._matches.execute(plan.groups, contexts, writer,
                server=self.config.server, actions=self.config.actions, max_decisions=self.config.run.max_decisions,
                output=plan.output if work is None else work,
                execution_deadline=plan.execution_deadline, cleanup_deadline=self.cleanup_deadline,
                game_concurrency=self.declaration["game_concurrency"], run_id=self.registry.state["run_id"],
                batch_id=plan.linkage["batch_id"], evidence=evidence, progress=progress,
                player_worker_threads=self.declaration["player_worker_threads"],
                resident_waves=waves, bind_wave=bind_wave if waves else None,
                retire_before_join=retire_before_join,
                **({} if http_diagnostics is None else {"http_diagnostics": http_diagnostics,
                    "operation_id": actual["operation_id"]}))
            accepted, bound_contexts, completed_groups = execution.accepted, execution.bound_contexts, execution.completed_groups
            receipts, keys, reports, total = execution.receipts, execution.keys, execution.reports, execution.total
            del execution
            if work is not None and self._matches._pending_http:
                raise ContractError("staged collection simulator HTTP settlement remains unconfirmed")
            if self.runtime._service_error is not None or self.runtime._active_routes or self.runtime._holds:
                raise ContractError("actual inference consumers remain unsettled")
            if self.runtime.dispatcher.checkpoint_references() or any(self.registry.service.references.values()):
                raise ContractError("actual native/service policy references remain live")
            if waves or self._learner_needs_residency():
                end_wave(keep={self.registry.state["updates"]})
                service.release_vacant_slots()
            else:
                service.end_collection()
            end_counters = self._counters()
            settlement = {"schema_version": 1, "kind": "rust-player-service-consumer-settlement-v1",
                "run_id": self.registry.state["run_id"], "batch_id": plan.linkage["batch_id"],
                "generation": self.registry.state["updates"], "invocation_id": actual["invocation_id"],
                "service_id": self.registry.service_id, "active_policy_references": 0, "native_pending": 0,
                "started_producers": 0, "gpu_fenced": True, "counters": end_counters}
            admission_sha = digest(actual)
            retirement = {"schema_version": 1, "kind": "rust-player-collection-retirement-v1",
                "run_id": self.registry.state["run_id"], "batch_id": plan.linkage["batch_id"],
                "generation": self.registry.state["updates"], "invocation_id": actual["invocation_id"],
                "admission_sha256": admission_sha, "runtime_binding_sha256": self.registry.state["runtime_binding_sha256"],
                "service_id": self.registry.service_id, "episode_ids": [key[2] for key in keys],
                "completed_reports": reports, "accepted_records_sha256": digest(accepted),
                "service_settlement": settlement, "service_settlement_sha256": digest(settlement), "gpu_fenced": True}
            self._previous_consumer_settlement = retirement["service_settlement_sha256"]
            capture = {"schema_version": 1, "kind": "rust-player-capture-authority-v1",
                "actor_protocol_version": 11, "run_id": self.registry.state["run_id"],
                "batch_id": plan.linkage["batch_id"], "generation": self.registry.state["updates"],
                "invocation_id": actual["invocation_id"], "admission_sha256": admission_sha,
                "runtime_binding_sha256": self.registry.state["runtime_binding_sha256"],
                "encoding_contexts_sha256": digest([bound_contexts[i] for i in range(len(plan.groups))]),
                "accepted_records": accepted, "completed_reports_sha256": digest(reports)}
            rows, result_files = [], []
            result_batch: list[tuple[str, bytes]] | None = [] if native_rollout else None
            for (group, episode), native in zip(
                    ((item, spec) for item in plan.groups for spec in item.episodes), reports, strict=True):
                report = native["report"]
                health = {"cleanup_failure": ";".join(report["cleanup_errors"]) or None,
                    "save_failure": None if report["storage_accepted"] else "terminal publication failed"}
                result = asdict(EpisodeResult(episode.episode_id, episode.pair_id, group.seed, episode.policies,
                    game_id=report["game"], outcome=report["outcome"], end_kind=report["end_kind"],
                    simulator_abort_reason=report["simulator_abort_reason"], failure=report["error"],
                    health=health, decisions=report["decisions"]))
                rows.append(result)
                name = episode.episode_id + "/result.json"
                data = control_bytes(name, result)
                if result_batch is None:
                    checksum, size = writer.store_control(name, data)
                    result_files.append({"path": name, "sha256": checksum, "bytes": size})
                else:
                    result_batch.append((name, data))
            if result_batch is not None:
                # RecordingArtifacts owns these same blobs until original writer retirement.
                result_receipts = writer.store_controls(tuple(result_batch))
                result_files = [{"path": name, "sha256": checksum, "bytes": size}
                    for (name, _), (checksum, size) in zip(result_batch, result_receipts, strict=True)]
            del result_batch
            healthy = (all(row["end_kind"] == "natural" and row["failure"] is None and not any(row["health"].values())
                for row in rows) and all(not group_health_failures(completed_groups[i]) for i in completed_groups)
                and all(row["report"]["inference_released"] and row["report"]["storage_accepted"] for row in reports))
            report = {"schema_version": 1, "healthy": healthy, "comparison_valid": healthy,
                "planned_games": total, "recorded_games": total,
                "natural_denominator": sum(row["end_kind"] == "natural" for row in rows),
                "episodes": rows, "failures": {} if healthy else {"unqualified_collection": 1},
                "health_failures": {}, "group_health_failures": {}}
            report_sha, _ = writer.store_control("report.json", control_bytes("report.json", report))
            inventory = writer.inventory()
            self._inventory = inventory
            files = [{"path": name, "bytes": size, "sha256": checksum} for name, size, checksum in inventory.rows] + result_files
            capture_sha, retirement_sha = digest(capture), digest(retirement)
            usage = {"schema_version": 1, "kind": "rust-player-inference-usage-v1",
                "run_id": self.registry.state["run_id"], "invocation_id": actual["invocation_id"],
                "service_id": self.registry.service_id, "admission_sha256": admission_sha,
                "runtime_binding_sha256": self.registry.state["runtime_binding_sha256"],
                "config_sha256": self.registry.state["config_sha256"], "generation": self.registry.state["updates"],
                "batch_id": plan.linkage["batch_id"], "start": start_counters, "end": end_counters,
                "bindings": usage_bindings,
                "collection_retirement_sha256": retirement_sha}
            schedule_schema = 5 if plan.groups[0].episodes[0].learner_viewers is not None else 4
            manifest = {"schema_version": 11 if self.registry.hpo else 10, "kind": "card-instance-collection",
                "command": "collect", "status": "complete" if healthy else "incomplete",
                "run_id": self.registry.state["run_id"], "config": self.registry.state["effective_config"],
                "config_hash": self.registry.state["config_sha256"], "inputs": self.registry.state["config_inputs"],
                "code": self.registry.state["identity"]["code"], "action_config_hash": digest(asdict(self.config.actions)),
                "bots_revision": self.registry.state["identity"]["code"]["revision"],
                "simulator_revision": self.config.actions.action_contract.simulator_revision,
                "runtime_evidence": [receipts[i] for i in range(len(plan.groups))],
                "schedule": serialize_schedule(plan.groups, schedule_schema), "schedule_schema_version": schedule_schema,
                "files": sorted(files, key=lambda row: row["path"]), "policies": list(plan.bindings),
                "journal_schema_version": 6, "derived_schema_version": 6, "participant_protocol_version": 3,
                "candidate_codec": "candidate-columns-v2", "model_version": (
                    self.registry.state["model_version"] if self.registry.hpo else "3"
                ),
                "input_recipe": layout.input_recipe, "token_signature": signature(128, layout=layout),
                "source_eligibility": "not-authorized-by-collection-metadata",
                "policy_bindings": {label: asdict(binding) for label, binding in plan.bindings.items()},
                "neural_inputs": self.registry.journal_inputs(plan.bindings) if wave_inputs is None else wave_inputs,
                "collection_role": "hpo-ppo-batch" if self.registry.hpo else "ppo-batch",
                "linkage": plan.linkage, "episodes": rows, "groups": [completed_groups[i] for i in range(len(plan.groups))],
                "report_sha256": report_sha,
                **game_binding(self.config.actions.action_contract, rule_signature(
                    self.config.actions.action_contract, self.registry.local.learner._context.rules)),
                "runtime_binding_sha256": self.registry.state["runtime_binding_sha256"],
                "player_producer": actual["producer"], "actor_protocol_version": 11,
                "capture_authority": capture, "logical_retirement": retirement, "service_usage": usage}
            if wave_witness:
                manifest["resident_waves"] = wave_witness
            if self.registry.hpo:
                manifest.update(origin="producer-owned-v1", encoder=source_encoder(self.registry.state['effective_config']),
                    snapshot_identity=self.registry.current.identity, replay_reconciled=False)
            if self.mode is not None:
                from gf_common.schedule import scheduled_seats

                if not healthy:
                    raise _unhealthy_collection(reports, completed_groups)
                planned_seats = tuple((row['episode_id'], viewer) for row in rows
                    for viewer in scheduled_seats(plan.linkage['learner_seats'][row['episode_id']], explicit=schedule_schema == 5))
                training_facts = writer.training_evidence(inventory, planned_seats)
                row_by_episode = {row['episode_id']: row for row in rows}
                for fact, (episode, viewer) in zip(training_facts, planned_seats, strict=True):
                    row = row_by_episode[episode]
                    if (fact['episode_id'] != episode or fact['game_id'] != row['game_id']
                            or fact['viewer'] != viewer or fact['decisions'] > row['decisions']):
                        raise ContractError("committed training evidence differs from planned game/report")
                manifest.update(schema_version=13 if self.registry.hpo else 12, training_episodes=training_facts)
                # These fields borrow registry, plan or Simulator owner controls.
                # The other fields are materialized here or transferred by execution.
                manifest.update(deepcopy({key: manifest[key] for key in ('config', 'inputs', 'code',
                    'runtime_evidence', 'groups', 'neural_inputs', 'linkage', 'player_producer')}))
            if getattr(self.config.server, "shared_max_active_games", None) is not None:
                from gf_training.card_instance_collection_source import (
                    validate_shared_testserver_collection,
                )

                validate_shared_testserver_collection(manifest)
            validate_record_shape(manifest, "collection", hpo=self.registry.hpo)
            manifest_sha, _ = writer.store_control("manifest.json", control_bytes("manifest.json", manifest))
            await asyncio.to_thread(writer.seal)
            if diagnostics is not None:
                self.runtime.note_collection_seal()
            await asyncio.to_thread(writer.join)
            extras: Json = {}
            if self.mode is not None:
                pack = await asyncio.to_thread(writer.verify_training_seal, manifest_sha)
                metadata_lease = writer.budget.reserve(_owned_bytes((manifest, report, pack)))
                extras.update(pack_verification=pack, manifest=manifest, report=report, metadata_lease=metadata_lease,
                    training=writer.take_training_episodes(planned_seats))
            pending = writer.take_pending_owner()
            writer_history['descriptor_sha256'] = pending.descriptor_sha256
            return RustCollectedBatch(_ISSUER, self, plan, writer, pending, manifest_sha,
                capture_sha, retirement_sha, **extras)
        except BaseException as error:
            if (type(collection_generation) is int and 0 <= collection_generation <= 999999
                    and type(batch_id) is str and batch_id == f"batch-{collection_generation:06d}"):
                vars(error)["rust_player_collection_failure"] = (batch_id, collection_generation)
            with suppress(BaseException):
                writer._attach_writer_failure(error)
            if progress is not None:
                failed: Json = {"phase": "collect", "status": "failed"}
                with suppress(BaseException):
                    from gf_common.rust_player_failure import failure_facts

                    failed["failure_detail"] = failure_facts(error, operation=actual,
                        supervision_id=actual.get("supervision_id"), invocation_id=actual.get("invocation_id"))
                with suppress(BaseException):
                    observe(progress, failed)
            if diagnostics is not None:
                with suppress(BaseException):
                    diagnostics.error("collection_interrupted")
                    if self.runtime._profile_status is not None:
                        self.runtime._profile_status.end()
            vars(error)["cleanup_owner"] = self
            try:
                self.runtime.cancel("collection failed")
            except BaseException as cleanup:  # noqa: BLE001 -- preserve primary and the actual secondary owner.
                vars(error)["rust_player_runtime_cancel_error"] = cleanup
            try:
                writer.cancel("collection failed")
            except BaseException as cleanup:  # noqa: BLE001 -- preserve primary and the actual secondary owner.
                vars(error)["rust_player_writer_cancel_error"] = cleanup
            for server in self._servers.values():
                if not server.stopped:
                    try:
                        await server.stop()
                    except BaseException as cleanup:  # noqa: BLE001 -- retain primary failure and actual owner.
                        error.add_note("actual server remains owned: " + type(cleanup).__name__)
                if http_diagnostics is not None:
                    try:
                        diagnostic = await self._matches.settle_http(server, deadline=self.cleanup_deadline,
                                                                     abnormal=True)
                        if diagnostic is not None:
                            error.add_note("HTTP pair diagnostics " + str(diagnostic))
                    except BaseException as cleanup:  # noqa: BLE001 -- retain original cancellation and raw owner.
                        error.add_note("HTTP pair diagnostics remain owned: " + type(cleanup).__name__)
            try:
                await asyncio.to_thread(writer.close)
            except BaseException as cleanup:  # noqa: BLE001 -- retain primary failure and actual owner.
                error.add_note("actual writer remains owned: " + type(cleanup).__name__)
            if self.mode is not None:
                try:
                    await asyncio.to_thread(writer.close_unclaimed_training)
                except BaseException as cleanup:  # noqa: BLE001 -- retain primary failure and actual owner.
                    error.add_note("actual sealed writer originals remain owned: " + type(cleanup).__name__)
            # Error tracebacks can still own metadata/serialized rows. Preserve
            # their concrete loan holders on cleanup_owner rather than refunding
            # memory still reachable through the failed transaction.
            raise
