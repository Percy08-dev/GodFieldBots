"""Same-process numerical owners for the fixed supervised training composition.

Numerical kernels and checkpoint producers remain the existing Model3/4 code.
Source/collection authorization belongs to the concrete coordinator, not these
component facades. CPU components do not fabricate GPU or process authority.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from copy import deepcopy
from pathlib import Path
from typing import Any

from gf_common.domain import ContractError, Json
from gf_common.hpo_progress import ProgressCallback, observe
from gf_models.arrays import sha256
from gf_models.rust_player import serialized_torch
from gf_training.rust_player_supervision import HostAdmission

_SAVED = object()


def _admit_device(binding: Any, admission: HostAdmission | None) -> None:
    if admission is not None:
        if type(admission) is not HostAdmission:
            raise ContractError("actual same-host admission required")
        admission.require()
    if binding.device != "cpu" and admission is None:
        raise ContractError("CUDA allocation requires actual HostAdmission")


def _configured_device_account(config: Any, *, global_bytes: int,
                                saved_models: tuple[Json, ...] = ()) -> Any:
    """CPU metadata only; fixed caller already owns actual HostAdmission.

    Training references own-parent generations. Model4's inference header has no
    resource policy; use the actual current config, never technical parse defaults.
    Heterogeneous external loader/authority is outside this training composition.
    """
    from dataclasses import replace

    from gf_common.domain import canonical
    from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
    from gf_models.rust_player_device import CudaCheckpointProfile, RustPlayerDeviceAccount
    from gf_models.structured_binding import inference_model
    model = config.model.architecture(layout=layout)
    if any(canonical(saved) != canonical(inference_model(model)) for saved in saved_models):
        raise ContractError('actual training self-pool checkpoint architecture differs before CUDA initialization')
    learner, serving = config.training.device, config.model.inference.device
    if learner == serving == 'cpu':
        return None
    profile = CudaCheckpointProfile(model, replace(config.model.inference, device=learner), layout=layout)
    return RustPlayerDeviceAccount(global_bytes=global_bytes, learner_device=learner, serving_device=serving,
        learner_profile=profile, admitted_profiles=(profile,))


class LocalSavedPair:
    """Actual completed local writer and unchanged inference/resume files."""

    def __init__(self, token: object, owner: Any, directory: Path, result: Json,
                 *, snapshot: Any = None) -> None:
        if token is not _SAVED:
            raise ContractError("actual local completed save required")
        self._owner, self.directory, self.snapshot = owner, directory, snapshot
        from gf_models.adam_state import stat_identities
        self._files = dict(result["files"])
        self.file_identities = (snapshot.save_ack.file_identities if snapshot is not None
            else stat_identities(directory, self._files))
        self.inference_digest = self._files["inference.json"]
        self.resume_digest = self._files["resume.json"]

    @property
    def files(self) -> Json:
        return dict(self._files)

    def require(self, owner: Any) -> None:
        owner.require()
        if owner is not self._owner or owner._saved.get(self.directory) is not self:
            raise ContractError("saved pair differs from original local writer")
        if self.snapshot is not None:
            self.snapshot.save_ack.require(self.snapshot)
        from gf_models.pt import file_identity
        for name, expected in self.file_identities.items():
            if file_identity((self.directory / name).lstat()) != expected:
                raise ContractError("actual saved pair original changed")

    def __reduce__(self) -> Any:
        raise TypeError("local saved writer authority cannot be serialized")


class _LocalLearner:
    learner: Any

    def _own(self, admission: HostAdmission | None, *, device_account: Any = None) -> None:
        self.admission = admission
        self._pid, self._thread = os.getpid(), threading.get_ident()
        self._failed = False
        self._saved: dict[Path, LocalSavedPair] = {}
        self.device_account = device_account
        self._device_generation = 0
        self.last_device_plan: Any = None

    @contextmanager
    def _device_phase(self, phase: str, *, moment_bytes: int = 0) -> Iterator[Any]:
        """Fixed local operation lifecycle under the caller's SAME Torch lock."""
        account = self.device_account
        if account is None:
            yield None
            return
        if hasattr(self, 'learner'):
            account.refresh_learner(self.learner.network, self.learner.optimizer)
        if phase == 'initialize':
            operation = account.begin_initialize(owner=self)
        elif phase == 'update':
            logical = (self.learner._training_reservation_bytes if self.learner.model.version in ('4', '5')
                else min(self.learner.model.resources.max_owned_bytes, self.learner.binding.managed_budget_bytes))
            operation = account.begin_update(logical_bytes=logical,
                operation_id=self.admission.observation['operation_id'] if self.admission is not None else 'cpu-component',
                generation=self._device_generation + 1, owner=self)
        elif phase == 'restore':
            operation = account.begin_restore(moment_bytes=moment_bytes, owner=self)
        elif phase == 'export':
            operation = account.begin_export(owner=self)
        else:
            raise ContractError('unknown fixed local device phase')
        try:
            yield operation
            account.refresh_learner(self.learner.network, self.learner.optimizer)
            if phase == 'update':
                self.last_device_plan = operation.plan
                self._device_generation += 1
            operation.complete()
        except BaseException as error:
            self._failed = True
            operation.fail(error, references={'learner': getattr(self, 'learner', None)})
            raise

    def _resume_moment_bytes(self, payload: Json) -> int:
        return sum(state[key].numel() * state[key].element_size()
            for state in payload['optimizer']['state'].values() for key in ('exp_avg', 'exp_avg_sq'))

    def retire_device_failure(self) -> None:
        """Terminal cleanup after the original numerical frames stopped."""
        if (self._pid, self._thread) != (os.getpid(), threading.get_ident()):
            raise ContractError('original local owner required for device cleanup')
        if self.admission is not None:
            self.admission.require()
        with serialized_torch():
            account = self.device_account
            hold = account._active if account is not None else None
            if hold is None or hold.owner is not self:
                return
            if hold.state != 'FAILED_HELD':
                raise ContractError('local device operation has not stopped')
            self.learner.synchronize()
            account.refresh_failed_learner(self.learner.network, self.learner.optimizer, owner=self)
            hold.retire_failed(gpu_settled=True)

    def require(self) -> None:
        if self._failed or (self._pid, self._thread) != (os.getpid(), threading.get_ident()):
            raise ContractError("original healthy local learner owner required")
        if self.admission is not None:
            self.admission.require()

    def _record_save(self, directory: Path, result: Json, *, snapshot: Any = None) -> LocalSavedPair:
        pair = LocalSavedPair(_SAVED, self, directory, result, snapshot=snapshot)
        self._saved[directory] = pair
        pair.require(self)
        return pair

    def __reduce__(self) -> Any:
        raise TypeError("local numerical owner cannot be serialized")


class LocalGameLearner(_LocalLearner):
    def __init__(self, model: Any, seed: int, binding: Any, resume_identity: str,
                 *, actions: Any, rules: Any, admission: HostAdmission | None = None,
                 device_account: Any = None) -> None:
        _admit_device(binding, admission)
        from gf_training.structured_numeric import GameLearner

        if device_account is not None and (device_account.learner_device != binding.device
                or device_account.learner_profile.model != model):
            raise ContractError('local learner/account role or model differs')
        self._own(admission, device_account=device_account)
        with serialized_torch(), self._device_phase('initialize'):
            self.learner = GameLearner(model, seed, binding, resume_identity,
                actions=actions, rules=rules)

    def update(self, rollout: Any) -> Json:
        self.require()
        with serialized_torch():
            try:
                with self._device_phase('update') as operation:
                    if operation is not None and operation.device_bytes is not None:
                        return self.learner.update_with_device_limit(rollout, device_bytes=operation.device_bytes)
                    return self.learner.update(rollout)
            except BaseException:
                self._failed = True
                raise

    def _update_from_source(self, source: Any) -> Json:
        """In-memory handoff AFTER consume's physical/correspondence checks."""
        from gf_models.config import ordinary_ppo_update
        from gf_training.rust_player_source import RustPlayerSource
        self.require()
        if type(source) is not RustPlayerSource:
            raise ContractError('actual updating ordinary Rust Source required')
        registry, parent = source.registry, source.parent
        if (source.state != 'UPDATING' or registry.hpo or registry.failed or registry.closed
                or registry.local is not self or registry.pending is not source or registry.current is not parent
                or source.collection.registry is not registry or source.collection.plan is not source.plan
                or registry.state['updates'] != parent.generation
                or parent.generation != source.plan.linkage['collection_generation']
                or parent._learner is not self.learner or parent.optimizer_steps != self.learner.steps
                or registry.state['optimizer_steps'] != self.learner.steps):
            raise ContractError('same current ordinary Source/local generation required')
        with serialized_torch():
            try:
                with self._device_phase('update') as operation:
                    return self.learner._update_owned_model3(source._rollout,
                        device_bytes=operation.device_bytes if operation is not None else None,
                        recipe=ordinary_ppo_update(registry.config.training))
            except BaseException:
                self._failed = True
                raise

    def save(self, directory: Path, **options: Any) -> LocalSavedPair:
        self.require()
        directory = directory.absolute()
        with serialized_torch(), self._device_phase('export'):
            try:
                result = self.learner.save(directory, **options)
                return self._record_save(directory, result)
            except BaseException:
                self._failed = True
                raise

    def restore(self, directory: Path) -> None:
        self.require()
        if self.device_account is not None:
            raise ContractError('same-host restore requires the actual held-policy owner')
        with serialized_torch():
            self.learner.restore(directory)

    def restore_policy(self, policy: Any) -> None:
        from gf_training.rust_player_restore import RustRestoredPolicy
        if type(policy) is not RustRestoredPolicy:
            raise ContractError('actual fully audited restored policy required')
        self.require()
        if policy.resume_manifest is None or policy.resume is None or policy.inference is None:
            raise ContractError('actual full restored resume metadata/state required')
        policy.require_restore(self, policy.resume_manifest)
        with serialized_torch(), self._device_phase('restore', moment_bytes=(
                self._resume_moment_bytes(policy.resume) if self.device_account is not None else 0)):
            import numpy as np

            from gf_models.adam_state import restore_adam
            from gf_models.structured_artifacts import _validate_resume_manifest
            from gf_models.structured_network import make_network
            from gf_models.torch_runtime import restore_weights

            learner = self.learner
            context = learner._context
            _validate_resume_manifest(policy.resume_manifest, learner.model, learner.binding, learner.resume_identity,
                context=context, expected_inference_digest=policy.files['inference.json'])
            network = make_network(learner.model, 0, learner.binding, **learner._options)
            context.bind(network, fresh=True)
            restore_weights(network, {name: policy.inference.array(name) for name in policy.inference.names})
            optimizer = learner.torch.optim.Adam(network.parameters(), lr=3e-4, betas=(.9, .999), eps=1e-8)
            shuffle = np.random.Generator(np.random.PCG64(0))
            steps = restore_adam(network, optimizer, shuffle, policy.resume, learner.binding.device,
                steps=policy.resume_manifest['optimizer_steps'])
            learner.network, learner.optimizer, learner.shuffle, learner.steps = network, optimizer, shuffle, steps
        self._device_generation = policy.generation
        policy.require()


class LocalHpoLearner(_LocalLearner):
    def __init__(self, model: Any, training: Any, seed: int, binding: Any,
                 resume_identity: str, *, actions: Any, rules: Any, budget: Any,
                 admission: HostAdmission | None = None,
                 device_admission: Json | None = None, device_account: Any = None) -> None:
        _admit_device(binding, admission)
        from gf_training.hpo_numeric import HpoLearner

        if device_account is not None and (device_account.learner_device != binding.device
                or device_account.learner_profile.model != model):
            raise ContractError('local learner/account role or model differs')
        self._own(admission, device_account=device_account)
        self.budget, self.actions = budget, actions
        with serialized_torch(), self._device_phase('initialize'):
            same_host_bytes = None
            if device_account is not None and binding.device != 'cpu':
                from gf_models.structured_config import resource_estimate
                logical = resource_estimate(model, binding, suffix_decisions=training.tbptt_length,
                    layout=device_account.learner_profile.layout)['total_bytes']
                same_host_bytes = device_account.numerical_limit(logical)
            self.learner = HpoLearner(model, training, seed, binding, resume_identity,
                actions=actions, rules=rules, _owned_device_admission=device_admission,
                _same_host_device_bytes=same_host_bytes)
            self.learner._owned_source_budget = budget

    def update_owned(self, rollout: Any) -> Json:
        from gf_models.learner_cuda import native_hpo_update_logical_bytes
        from gf_training.rust_ppo_rollout import _RustTrainingRollout

        self.require()
        with serialized_torch():
            learner = self.learner
            original = learner._training_reservation_bytes
            native = type(rollout) is _RustTrainingRollout
            try:
                if native:
                    learner._training_reservation_bytes = native_hpo_update_logical_bytes(
                        learner.model, learner.binding, learner.training.tbptt_length,
                        layout=learner.network.layout,
                    )
                with self._device_phase('update') as operation:
                    metrics = (learner.update_owned(rollout) if operation is None or operation.device_bytes is None else
                        learner.update_owned(rollout, _device_bytes=operation.device_bytes))
                return metrics
            except BaseException:
                self._failed = True
                raise
            finally:
                learner._training_reservation_bytes = original

    def snapshot_owned(self, **options: Any) -> Any:
        self.require()
        with serialized_torch(), self._device_phase('export'):
            return self.learner.snapshot_owned(budget=self.budget, **options)

    def restore_snapshot(self, snapshot: Any, *, resume_manifest: Json) -> None:
        self.require()
        from gf_training.hpo_artifacts import _restore_owned_learner

        with serialized_torch(), self._device_phase('restore', moment_bytes=(
                2 * self.device_account.learner_profile.parameter_bytes if self.device_account is not None else 0)):
            _restore_owned_learner(self.learner, inference=snapshot.inference,
                resume=snapshot.resume, actor_metadata=None, resume_manifest=resume_manifest,
                generation=snapshot.generation, budget=self.budget, actions=self.actions,
                local_snapshot=snapshot)
        self._device_generation = snapshot.generation

    def restore_policy(self, policy: Any) -> None:
        from gf_training.hpo_artifacts import _restore_owned_learner
        from gf_training.rust_player_restore import RustRestoredPolicy
        if type(policy) is not RustRestoredPolicy:
            raise ContractError('actual fully audited restored policy required')
        self.require()
        if policy.resume_manifest is None or policy.resume is None or policy.inference is None:
            raise ContractError('actual full restored resume metadata/state required')
        policy.require_restore(self, policy.resume_manifest)
        with serialized_torch(), self._device_phase('restore', moment_bytes=(
                2 * self.device_account.learner_profile.parameter_bytes if self.device_account is not None else 0)):
            _restore_owned_learner(self.learner, inference=policy.inference, resume=policy.resume,
                actor_metadata=None, resume_manifest=policy.resume_manifest, generation=policy.generation,
                budget=self.budget, actions=self.actions, restored_policy=policy)
        self._device_generation = policy.generation
        policy.require()

    def save(self, directory: Path, *, save_budget_bytes: int = 512 * 1024**2, **options: Any) -> LocalSavedPair:
        self.require()
        directory = directory.absolute()
        with serialized_torch(), self._device_phase('export'):
            try:
                snapshot = (self.snapshot_owned(save_budget_bytes=save_budget_bytes) if self.device_account is None else
                    self.learner.snapshot_owned(budget=self.budget, save_budget_bytes=save_budget_bytes))
                ack = snapshot.save(directory, **options)
                ack.require(snapshot)
                return self._record_save(directory, {"files": ack.files}, snapshot=snapshot)
            except BaseException:
                self._failed = True
                raise


class RustGameOperations:
    """Closed Model3 operations for the existing common PPO coordinator.

    Local numerical owners and native collection remain distinct actual objects;
    no child-process facade, legacy ledger or configurable training loop exists.
    """

    formal = None
    registry_schema = 5
    _is_hpo = False

    def __init__(self, control: Any, loaded: Any, admission: HostAdmission) -> None:
        from dataclasses import asdict

        from gf_common.domain import canonical, digest
        from gf_training.rust_player_supervision import HostControl
        if type(control) is not HostControl or type(admission) is not HostAdmission:
            raise ContractError('actual same-host control/admission required')
        control._require()
        admission.require()
        if (admission._control is not control or control.operation['schema_version'] != 2
                or control.operation['operation_type'] != ('hpo-train' if self._is_hpo else 'ordinary-train')
                or control.operation['config_sha256'] != loaded.sha256
                or canonical(loaded.effective) != canonical(asdict(loaded.config))
                or digest(loaded.effective) != loaded.sha256):
            raise ContractError('actual operation2/LoadedConfig/admission binding required')
        self.control, self.loaded, self.admission = control, loaded, admission
        self.config = loaded.config
        self.state: Any = None
        self.pool: Any = None
        self.writer: Any = None
        self.registry: Any = None
        self.collector: Any = None
        self.device_account: Any = None
        self._ownership: Any = None
        self._progress_factory: Callable[[Any], ProgressCallback] | None = None
        self._progress: ProgressCallback | None = None
        self.host_health: Json
        self.resume_audit: Any = None
        self._failure_traceback: Any = None
        self._outgoing_owner: Any = None
        self.validate_config(self.config)

    def validate_config(self, config: Any) -> Any:
        from gf_common.card_instance import ActionConfigV3
        from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
        from gf_models.config import PPOTrainingConfig, RustPPOTrainingConfig
        from gf_models.structured_binding import ConfiguredNeuralModelV3
        if (config is not self.config or type(config.actions) is not ActionConfigV3
                or type(config.model) is not ConfiguredNeuralModelV3 or config.model.model_id != 'mlp'
                or config.model.checkpoint is not None
                or type(config.training) not in (PPOTrainingConfig, RustPPOTrainingConfig)
                or config.run.split != 'train' or config.preprocessing.backend != 'python'
                or config.preprocessing.reader != 'participant-structured-v2'
                or not hasattr(config.run, 'player_runtime')):
            raise ContractError('actual Rust Model3 MLP/Python training profile required')
        return config.model.architecture(layout=layout)

    def deadlines(self) -> dict[str, float]:
        from gf_common.rust_player import deadline_seconds
        self.admission.require()
        return {key: deadline_seconds(value) for key, value in self.control.operation['deadlines'].items()}

    def run_scope(self, directory: Path, *, mode: str) -> Any:
        from contextlib import contextmanager, nullcontext

        from gf_training.group_pack_pool import PackedArtifactPool
        from gf_training.hpo_owned_lineage import OwnedControlWriter
        from gf_training.lineage import _HELD_RUN_OWNERS, borrow_run_lock, require_hpo_run_owner

        @contextmanager
        def held() -> Any:
            if directory != Path(self.control.operation['parent_directory']) or mode != self.control.operation['execution_request']['mode']:
                raise ContractError('actual parent/request ownership differs')
            if self._outgoing_owner is not None:
                actual = require_hpo_run_owner(directory, self._outgoing_owner)
                if _HELD_RUN_OWNERS[directory].control is not self.control:
                    raise ContractError('actual transferred owner belongs to another control')
                scope: Any = nullcontext(actual)
            else:
                scope = borrow_run_lock(directory, self.control)
            with scope as ownership:
                self._ownership = ownership
                # Cleanup may fund final parent writes under the original term
                # cutoff; every Source/numeric operation separately uses original
                # execution bits. No later call creates a fresh grace period.
                self.pool = PackedArtifactPool(max_owned_bytes=self.admission.observation['budget']['source_workspace_bytes'],
                    deadline=self.deadlines()['term_bits'])
                self.writer = OwnedControlWriter(ownership, budget=self.pool.budget,
                    limit=min(self.pool.budget.limit, self.config.hpo_spec['operating']['parent_budget_bytes']
                        if self._is_hpo else self.config.training.max_owned_bytes))
                # The fixed handler retains this SAME pool for the final
                # protocol serialization after the borrower FD closes. Data
                # loans retire earlier; the control allowance closes after ACK.
                if self._progress_factory is not None:
                    with suppress(Exception):  # Optional startup diagnostics only.
                        self._progress = self._progress_factory(ownership)
                try:
                    yield ownership
                finally:
                    self._progress = None
                if self.resume_audit is not None:
                    self.resume_audit.close()
        return held()

    def preprocessing_identity(self, config: Any, *, deadline: float) -> Json:
        from gf_common.card_instance_rules import card_instance_rules
        from gf_models.structured_binding import input_binding_game_v3
        from gf_training.group_pack_resources import remaining
        self.validate_config(config)
        remaining(deadline)
        return {'backend': 'python', 'reader_contract': 'participant-structured-v2',
            'implementation': 'python-reference-player-card-refs-v2',
            **input_binding_game_v3(config.actions.action_contract, card_instance_rules())}

    def preflight(self, config: Any, *, deadline: float) -> None:
        from gf_simulator_client.card_instance_runtime import CardInstanceRuntimeEvidence
        self.validate_config(config)
        self.runtime = CardInstanceRuntimeEvidence(Path(config.server.binary), Path(config.server.source_dir),
            contract=config.actions.action_contract, deadline=deadline)
        self.runtime.preflight()

    def integration_identity(self, config: Any, deadline: float) -> Json:
        from gf_common.card_instance import reviewed_specs
        receipt = self.runtime.preflight()
        return {'binary_sha256': receipt['binary']['sha256'],
            'server_config_sha256': sha256(Path(config.server.config), deadline),
            'declared_simulator_revision': config.server.simulator_revision, 'binary_build_revision': None,
            'source_revision': receipt['source']['revision'], 'source_dirty': receipt['source']['dirty'],
            'source_spec_sha256': reviewed_specs(config.actions.action_contract)}

    def decorate_identity(self, identity: Json) -> None:
        from gf_common.domain import digest
        from gf_common.rust_player import runtime_binding
        actual = self.admission.observation
        bound = runtime_binding(self.config.hpo_spec['runtime'] if self._is_hpo else self.config.run.player_runtime, actual['producer'])
        if digest(bound) != actual['runtime_binding_sha256']:
            raise ContractError('actual admitted runtime binding differs')
        identity['player_runtime'] = bound

    def execution(self, config: Any) -> Json:
        from gf_training.structured_ppo import execution
        return execution(config)

    def initialize_state(self, state: Json, config: Any) -> None:
        from gf_common.card_instance_rules import card_instance_rules
        from gf_common.group_pack_game import storage_binding
        from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
        from gf_models.structured_binding import input_binding_game_v3
        from gf_training.rust_player_lineage import resume_identity
        actual = self.admission.observation
        classification = input_binding_game_v3(config.actions.action_contract, card_instance_rules())
        state.update(schema_version=5, run_variant='ppo-rust-player-v1', model_id='mlp', model_version='3',
            input_recipe=layout.input_recipe, execution=self.execution(config), **classification,
            storage_binding=storage_binding(), runtime_binding_sha256=actual['runtime_binding_sha256'],
            monotonic_authority={'boot_id': self.control.launch['clock_binding']['boot_id'],
                'deadlines': self.control.operation['deadlines']}, invocations={}, host_result=None)
        state['resume_identity'] = resume_identity(effective_config=state['effective_config'],
            identity=state['identity'], execution=state['execution'], classification=classification,
            storage_binding=state['storage_binding'])

    def persist_control(self, path: Path, value: Json, config: Any, *, deadline: float, original: Any = None) -> str:
        if self.writer is None:
            raise ContractError('actual current parent writer required')
        if path.name == 'run.json' and value['status'] in ('complete', 'paused', 'incomplete'):
            if (not hasattr(self, 'host_health') or self.host_health['errors']
                    or not all(self.host_health[name] for name in ('actors_joined', 'service_joined',
                        'writers_joined', 'servers_joined', 'buffers_released', 'gpu_fenced'))):
                raise ContractError('actual complete host retirement required before awaiting finalization')
            value['host_result'] = 'awaiting-supervised-finalization'
        return self.writer.write(path, value, deadline=deadline)

    def bind_run(self, ownership: Any, state: Json) -> None:
        from gf_training.lineage import require_hpo_run_owner
        if require_hpo_run_owner(ownership.directory, ownership) is not self._ownership:
            raise ContractError('actual same parent numerical mutation owner required')
        self.state = state

    def read_cold(self, ownership: Any, config: Any, *, deadline: float) -> Any:
        from gf_training.rust_player_restore import RustResumeAudit
        self.preflight(config, deadline=deadline)
        self.resume_audit = RustResumeAudit(self.control, self.admission, ownership,
            loaded=self.loaded, pool=self.pool, writer=self.writer)
        return self.resume_audit.state, [self.resume_audit.records[generation]
            for generation in range(self.resume_audit.state['updates'] + 1)]

    def restore_initial(self, local: Any, state: Json, *, deadline: float) -> Json:
        from gf_models.torch_runtime import hardware
        from gf_training.group_pack_resources import remaining
        remaining(deadline)
        audit = self.resume_audit
        policies = audit.load(local)
        current = policies[state['updates']]
        local.restore_policy(current)
        self.verify_restored_state(local, current)
        audit.scan.finalize()
        self.registry.adopt_restored(audit, local)
        for generation in sorted(policies):
            self.registry.publish(generation, deadline=deadline)
        current.retire_resume()
        self.last_source_manifest_sha256 = audit.last_source_manifest_sha256
        if self._is_hpo:
            assert type(self) is RustHpoOperations
            self.sample_cuda('actual-restored-banks-published')
        return {'hardware': hardware(local.learner.binding.device)}

    def verify_restored_state(self, local: Any, policy: Any) -> None:
        import numpy as np

        from gf_common.domain import canonical
        if policy.resume is None or policy.resume_manifest is None:
            raise ContractError('actual full restored state comparison requires resume banks')
        learner = local.learner
        # Reuse the SAME saved-inspection scratch high-water, not a second
        # concurrent phase allowance. One FP32 D2H tensor plus bool comparison.
        largest = max(value.numel() for value in learner.network.state_dict().values())
        policy.audit.scan.charge(5 * largest + 65536, temporary=True)
        for name, value in learner.network.state_dict().items():
            if not np.array_equal(value.detach().cpu().numpy(), policy.inference.array(name)):
                raise ContractError('actual restored named weights differ from held banks')
        saved_states = policy.resume['optimizer']['state']
        for index, (name, parameter) in enumerate(learner.network.named_parameters()):
            if policy.resume['parameter_names'][index] != name:
                raise ContractError('actual restored named Adam parameter differs')
            saved = saved_states.get(index)
            actual = learner.optimizer.state.get(parameter)
            if bool(saved) != bool(actual):
                raise ContractError('actual restored named Adam presence differs')
            if saved:
                for key in ('step', 'exp_avg', 'exp_avg_sq'):
                    if not np.array_equal(actual[key].detach().cpu().numpy(), saved[key].numpy()):
                        raise ContractError('actual restored named Adam tensor differs')
        if not np.array_equal(learner.torch.get_rng_state().numpy(), policy.resume['torch_cpu_rng'].numpy()):
            raise ContractError('actual restored CPU RNG differs')
        if learner.binding.device != 'cpu':
            for value, saved in zip(learner.torch.cuda.get_rng_state_all(), policy.resume['torch_cuda_rng'], strict=True):
                if not np.array_equal(value.numpy(), saved.numpy()):
                    raise ContractError('actual restored CUDA RNG differs')
        if canonical(learner.shuffle.bit_generator.state) != canonical(policy.resume['shuffle_rng']):
            raise ContractError('actual restored PCG64 differs')
        self.writer.write(self._ownership.directory / 'retirement' / f'restore-{self.admission.observation["invocation_id"]}.json',
            {'schema_version': 1, 'kind': 'rust-player-restored-state-comparison-v1',
                'named_weights_equal': True, 'named_adam_equal': True, 'cpu_rng_equal': True,
                'cuda_rng_equal': True, 'pcg64_equal': True, 'optimizer_steps': learner.steps,
                'original_lineage_identity': policy.identity, 'current_bank_identity': policy.current_bank_identity,
                'current_inference_backings': policy._inference_backings}, deadline=self.deadlines()['execution_bits'], immutable=True)

    def initial_registry(self, state: Json) -> Json:
        from gf_common.rust_ppo_source import source_encoder

        result = {'schema_version': self.registry_schema, 'run_id': state['run_id'],
            'runtime_binding_sha256': state['runtime_binding_sha256'], 'generations': {},
            'evaluation_references': {}, 'service_references': {}}
        if self._is_hpo:
            result.update(origin='producer-owned-v1', encoder=source_encoder(state['effective_config']))
        return result

    def external_roots(self, state: Json) -> tuple[Path, ...]:
        root = Path(self.config.storage.db_root)
        return (root / state['run_id'], *(root / name for name in (
            'catalog.sqlite3', 'catalog.sqlite3-wal', 'catalog.sqlite3-shm', 'catalog.sqlite3-journal')))

    def make_child(self, directory: Path, config: Any, state: Json, *, deadline: float) -> tuple[Any, Any]:
        from dataclasses import replace

        from gf_common.card_instance_rules import card_instance_rules
        from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
        from gf_models.rust_player import RustPlayerInference
        from gf_training.rust_player_collection import RustPlayerCollector
        from gf_training.rust_player_registry import RustRunRegistry
        if directory != self._ownership.directory or state is not self.state:
            raise ContractError('actual same parent/local run required')
        binding = replace(config.model.inference, device=config.training.device)
        saved_models = []
        if self.resume_audit is not None:
            numbers = set(self.resume_audit.current['parent_controls']['snapshot_pool']) | {self.resume_audit.state['updates']}
            for generation in sorted(numbers):
                row = self.resume_audit.records[generation]
                manifest = self.resume_audit.scan.object(directory / 'artifacts' / f'{generation:06}' / 'inference.json',
                    row['inference_sha256'])
                saved_models.append(manifest['model'])
        self.device_account = _configured_device_account(config,
            global_bytes=self.admission.observation['budget']['managed_cuda_bytes'], saved_models=tuple(saved_models))
        if self._is_hpo:
            from gf_training.hpo_config import hpo_training_config
            assert type(self) is RustHpoOperations
            local: Any = LocalHpoLearner(config.model.architecture(layout=layout),
                hpo_training_config(config.hpo_spec['training_recipe']), config.training.seeds[0],
                binding, state['resume_identity'], actions=config.actions, rules=card_instance_rules(),
                admission=self.admission, budget=self.pool.budget,
                device_account=self.device_account)
        else:
            local = LocalGameLearner(config.model.architecture(layout=layout), config.training.seeds[0],
                binding, state['resume_identity'], actions=config.actions, rules=card_instance_rules(),
                admission=self.admission, device_account=self.device_account)
        cache_entries = config.hpo_spec['operating']['opponent_pool_size'] + 2 if self._is_hpo else 7
        opponents = config.hpo_spec.get("training_opponents", {}) if self._is_hpo else {}
        if opponents.get("version") == "2":
            # Each selected distance can serve one distinct history, irrespective
            # of its age. Current and newly published policies overlap at commit.
            cache_entries = 2 + sum(name.startswith("gen-") and weight != "0"
                for name, weight in opponents["weights"].items())
        service = RustPlayerInference(device=config.model.inference.device,
            cache_entries=cache_entries,
            cache_weight_bytes=self.admission.observation['budget']['managed_ram_bytes']
                if config.model.inference.device == 'cpu' else self.admission.observation['budget']['managed_cuda_bytes'],
            visibility=config.model.cuda_visible_devices, device_account=self.device_account,
            inference_recipe=state['identity']['player_runtime']['runtime'].get('inference_recipe'))
        self.registry = RustRunRegistry(self._ownership, state, config=config, admission=self.admission,
            pool=self.pool, writer=self.writer, local=local, service=service)
        self.collector = RustPlayerCollector(self.registry)
        if self._is_hpo:
            assert type(self) is RustHpoOperations
            self.sample_cuda('local-service-initialized')
        return local, self.registry

    def initialize_local(self, local: LocalGameLearner, output: Path, *, deadline: float) -> Json:
        from gf_models.torch_runtime import hardware
        from gf_training.group_pack_resources import remaining
        remaining(deadline)
        if self.registry.local is not local:
            raise ContractError('actual current local numerical owner required')
        pair = local.save(output, **({'save_budget_bytes': self.config.hpo_spec['operating']['save_budget_bytes']} if self._is_hpo else {}))
        remaining(deadline)
        return {'pair': pair, 'hardware': hardware(local.learner.binding.device)}

    def binding(self, directory: Path, generation: int, config: Any, deadline: float) -> Any:
        from gf_training.group_pack_resources import remaining
        remaining(deadline)
        return self.registry.binding(generation)

    def linkage(self, state: Json, directory: Path, generation: int, groups: Any, bindings: Any) -> Json:
        from gf_training.card_instance_source import frozen_linkage
        return frozen_linkage(state, directory, generation, groups, bindings)

    def validate_owned_collection(self, plan: Any, registry: Any, *, config: Any, deadline: float) -> None:
        from gf_training.group_pack_resources import remaining
        remaining(deadline)
        self.registry.require()
        if registry is not self.registry or registry.pending is not None or self.state['updates'] != plan.linkage['collection_generation']:
            raise ContractError('actual unused same-generation native collection required')

    def accept_collection(self, collection: Any, config: Any) -> None:
        from gf_training.rust_player_collection import RustCollectedBatch
        if type(collection) is not RustCollectedBatch:
            raise ContractError('actual native/writer collection required')
        collection.require(self.registry, collection.plan)
        self.finalized_collection = collection

    async def collect(self, plan: Any, registry: Any) -> Any:
        from gf_simulator_client.performance_diagnostics import host_diagnostics

        if registry is not self.registry:
            raise ContractError('actual current native collection registry required')
        options = {} if self._progress is None else {'progress': self._progress}
        collection = await self.collector.collect(plan, registry, **options)
        if host_diagnostics() is None:
            return collection

        from gf_training.rust_player_registry import RustSavedPolicy

        directory = self._ownership.directory / 'retirement'
        directory.mkdir(exist_ok=True)
        accounting = {'schema_version': 1, 'kind': 'rust-player-source-accounting-v1',
            'phase': 'sealed-before-source', 'source_limit': self.pool.budget.limit,
            'source_used': self.pool.budget.used, 'source_peak': self.pool.budget.peak,
            'writer_holder_absent': collection.writer._workspace_lease is None,
            'inventory_holder_absent': self.collector._inventory is None,
            'static_context_absent': self.collector._source_control_charge is None,
            'pool_base': self.pool._base_charge,
            'inference_bank_data_bytes': sum(policy.inference.size for policy in self.registry.policies.values()),
            'saved_metadata_bytes': sum(charge.size for policy in self.registry.policies.values()
                if type(policy) is RustSavedPolicy for charge in policy._charges)}
        self.writer.write(directory / f'accounting-{plan.linkage["batch_id"]}.json', accounting,
            deadline=plan.execution_deadline, immutable=True)
        if self._is_hpo:
            assert type(self) is RustHpoOperations
            self.sample_cuda('collection-settled')
        return collection

    def project(self, collection: Any, plan: Any, numeric: Path, config: Any, deadline: float) -> Any:
        from contextlib import contextmanager

        from gf_training.rust_player_source import RustEmptyCollection, RustPlayerSource

        @contextmanager
        def projection() -> Any:
            import traceback
            collection.require(self.registry, plan)
            source = RustPlayerSource.project(collection)
            try:
                self.last_consumer_settlement_sha256 = source._manifest['logical_retirement']['service_settlement_sha256']
                if isinstance(source, RustEmptyCollection):
                    actual = self.admission.observation
                    self.state['invocations'][actual['invocation_id']]['empty_collection'] = source.empty_marker()
                    self.last_source_manifest_sha256 = source.collection.manifest_sha256
                    yield 0, None, None, source
                else:
                    source.persist(numeric)
                    yield source.decision_count, source.proof, source.numeric_files, source
            except BaseException as error:
                # Stopped producer/kernel frames can still own arrays and
                # metadata. Retire those aliases before their concrete Source
                # loans; executing common-loop aliases retire via its scope.
                traceback.clear_frames(error.__traceback__)
                try:
                    source.close()
                except BaseException as cleanup:  # noqa: BLE001 -- original numerical error remains primary.
                    vars(error)['source_cleanup_owner'] = source
                    vars(error)['source_cleanup_error'] = cleanup
                    error.add_note('actual Source cleanup remains owned: ' + str(cleanup))
                raise
            else:
                source.close()
        return projection()

    def update_local(self, source: Any, output: Path, *, deadline: float) -> Json:
        from gf_training.group_pack_resources import remaining
        from gf_training.rust_player_source import RustPlayerSource
        remaining(deadline)
        if type(source) is not RustPlayerSource or source.registry is not self.registry:
            raise ContractError('actual same-host persisted Source required')
        metrics, pair = source.consume(output)
        if self._is_hpo:
            assert type(self) is RustHpoOperations
            self.sample_cuda('update-saved')
        return {'metrics': metrics, 'timings': {}, 'pair': pair}

    def update_record(self, update: Json, state: Json, numeric_files: Json) -> None:
        from gf_models.structured_binding import input_binding_game_v3
        source = self.registry.pending
        update.update(schema_version=6, model_id='mlp', model_version='3', input_recipe=state['input_recipe'],
            **input_binding_game_v3(self.config.actions.action_contract, self.registry.local.learner._context.rules),
            numeric_files=numeric_files, runtime_binding_sha256=state['runtime_binding_sha256'],
            collection_retirement_sha256=source.collection.retirement_sha256,
            service_usage=deepcopy(source._manifest['service_usage']), parent_snapshot_identity=source.parent.identity)
        if self.registry.local.last_device_plan is not None:
            update['device_plan'] = self.registry.local.last_device_plan.record()
        # Result identity is inserted by registry.commit only after its genuine
        # provisional saved-policy owner exists, before the complete Source guard.

    def commit(self, directory: Path, state: Json, config: Any, *, generation: int, update: Json | None,
               controls: Json, acknowledgement: Json, deadline: float) -> Json:
        from gf_common.domain import canonical
        from gf_training.group_pack_resources import remaining
        remaining(deadline)
        if self.registry.state is not state or directory != self.registry.directory or generation != state['updates'] + int(update is not None):
            raise ContractError('actual same-parent saved commit required')
        row = self.registry.commit(acknowledgement['pair'], controls=controls, update=update, deadline=deadline)
        if canonical(self.registry.records[generation]) != canonical(row):
            raise ContractError('actual completed generation differs from current registry')
        self.registry.publish(generation, deadline=deadline)
        if self._is_hpo:
            assert type(self) is RustHpoOperations
            self.sample_cuda(f'generation-{generation}-published')
        if update is not None:
            self.last_source_manifest_sha256 = update['collection_manifest_sha256']
        if self._progress is not None:
            update_metrics = None if update is None else update['metrics']
            metrics = None if update_metrics is None else {
                name: update_metrics.get(name) for name in
                ('total_loss', 'policy_loss', 'value_mse', 'entropy', 'approx_kl')
            }
            durations = None if update is None else {
                name: update.get(name) for name in ('collection_seconds', 'update_seconds')
            }
            proof = None if update is None else update.get('source_proof')
            diagnostics = {} if update_metrics is None else update_metrics.get('learning_diagnostics') or {}
            observe(self._progress, {'committed_updates': row['generation'],
                'committed_used': row['used_decisions'], 'committed_collected': row['collected_decisions'],
                'latest_metrics': metrics, 'latest_durations': durations,
                'latest_actual_games': None if update is None else update.get('actual_games'),
                'latest_actual_game_actions': proof.get('accepted_decisions') if type(proof) is dict else None,
                'latest_actual_inference_decisions': diagnostics.get('update', {}).get('progress/inference_decisions')})
        return row

    def close_batch(self) -> None:
        if self.registry is not None and self.registry.pending is not None:
            self.registry.pending.close()
        elif self.collector is not None and self.collector.current is not None:
            # An accounting failure between collect and project can leave the
            # actual collected batch unclaimed by a Source transaction.
            self.collector.current.close()

    def retain(self, directory: Path, generation: int, config: Any, deadline: float) -> None:
        if directory != self.registry.directory or generation != self.registry.state['updates']:
            raise ContractError('actual current normal generation retention required')
        self.registry.retain_ordinary(self.collector.runtime,
            consumer_settlement_sha256=self.last_consumer_settlement_sha256, deadline=deadline)

    def enter_invocation(self, state: Json, mode: str, started: float) -> None:
        from gf_common.domain import clone, digest
        actual = self.admission.observation
        invocation = actual['invocation_id']
        if invocation in state['invocations']:
            raise ContractError('actual invocation is single use')
        state['invocations'][invocation] = {
            'operation_path': str(self.control.operation_path), 'operation_sha256': self.control.operation_sha256,
            'execution_request': clone(self.control.operation['execution_request']),
            'admission_path': str(self.admission.path), 'admission_sha256': digest(actual),
            'mode': mode, 'elapsed_seconds': 0., 'host_health': None}

    def finish_invocation(self, state: Json, facts: Json) -> None:
        actual = self.admission.observation
        state['invocations'][actual['invocation_id']].update(facts)

    async def close_local(self, local: LocalGameLearner, *, deadline: float,
                          error: BaseException | None = None) -> None:
        import asyncio

        from gf_common.domain import clone
        actual = self.admission.observation
        invocation, run_id = actual['invocation_id'], actual['run_id']
        directory = self._ownership.directory / 'retirement'
        directory.mkdir(exist_ok=True)
        self.host_health = dict.fromkeys(('actors_joined', 'service_joined', 'writers_joined',
            'servers_joined', 'buffers_released', 'gpu_fenced'), False)
        self.host_health.update(dict.fromkeys(('native_retirement_sha256', 'writer_retirement_sha256',
            'service_retirement_sha256', 'cache_retirement_sha256')))
        self.host_health['errors'] = []
        failures: list[BaseException] = []
        def failed(stage: str, failure: BaseException) -> None:
            failures.append(failure)
            self.host_health['errors'].append(stage + ':' + type(failure).__name__)
            vars(failure)['cleanup_owner'] = self
        if getattr(self, 'device_account', None) is not None:
            try:
                local.retire_device_failure()
            except BaseException as failure:  # noqa: BLE001 -- keep failed actual GPU owner/funding.
                failed('learner-device', failure)
        try:
            self.close_batch()
        except BaseException as failure:  # noqa: BLE001 -- independently stop original producers too.
            failed('source', failure)
        runtime = self.collector.runtime
        if error is not None or failures:
            try:
                runtime.cancel('failed parent retirement')
            except BaseException as failure:  # noqa: BLE001 -- retain actual runtime, continue other owners.
                failed('cancel', failure)
        servers = []
        for item in self.collector.server_history:
            server, receipt = item['server'], item['runtime_evidence']
            capture = getattr(server, 'http_capture', None)
            try:
                health = await server.stop()
                if capture is not None:
                    diagnostic = await self.collector._matches.settle_http(server,
                        deadline=min(deadline, self.collector.cleanup_deadline), abnormal=True)
                    if diagnostic is not None and diagnostic['status'] in (
                            'stop_unconfirmed', 'settlement_unconfirmed'):
                        raise ContractError('original HTTP pair settlement remains unconfirmed at '
                            + diagnostic['residual'])
                if (not server.stopped or server.process is None or server.process.returncode is None
                        or health.get('log_error') is not None or health.get('reap_failure') is not None
                        or any(not task.done() or task.cancelled() or task.exception() is not None for task in server.drainers)):
                    raise ContractError('actual original server/log retirement remains unconfirmed')
                if receipt is None:
                    raise ContractError('actual server identity was not captured before failure')
                code = server.process.returncode
                servers.append({'pid': receipt['executed']['pid'], 'start_ticks': receipt['executed']['start_time'],
                    'exit_code': code if code >= 0 else None, 'signal': -code if code < 0 else None,
                    'logs_closed': True})
            except BaseException as failure:  # noqa: BLE001 -- one failed server cannot skip another original.
                if capture is not None and capture.directory is not None:
                    note = 'original HTTP pair stage: ' + str(capture.directory)
                    failure.add_note(note)
                    if error is not None:
                        error.add_note(note)
                failed('server', failure)
        self.host_health['servers_joined'] = len(servers) == len(self.collector.server_history)
        writers = []
        for item in self.collector.writer_history:
            writer = item['writer']
            try:
                if not writer._sealed:
                    writer.cancel('failed parent retirement')
                report = await asyncio.to_thread(writer.join)
                writers.append({'directory': str(writer.directory),
                    'descriptor_sha256': item['descriptor_sha256'], 'report': report})
            except BaseException as failure:  # noqa: BLE001 -- keep actual writer and attempt native retirement.
                failed('writer', failure)
        self.host_health['writers_joined'] = len(writers) == len(self.collector.writer_history)
        try:
            self.collector.retire_work(error or (failures[0] if failures else None))
        except BaseException as failure:  # noqa: BLE001 - other original owners still need retirement.
            failed('collection-tmpfs', failure)
        try:
            runtime.quiesce()
            report = await asyncio.to_thread(runtime.join)
            if runtime._holds or runtime._active_routes or runtime.dispatcher.checkpoint_references() or any(self.registry.service.references.values()):
                raise ContractError('actual service/actor references remain after original joins')
            with serialized_torch():
                local.learner.synchronize()
                if self.registry.service.device != 'cpu':
                    import torch
                    torch.cuda.synchronize(self.registry.service.device)
            self.host_health.update(actors_joined=True, service_joined=True, gpu_fenced=True)
        except BaseException as failure:  # noqa: BLE001 -- no retirement proof or refunds for uncertain consumers.
            failed('native-service', failure)
        if getattr(self, 'device_account', None) is not None:
            try:
                thread = runtime._service_thread
                if thread is not None and thread.is_alive():
                    raise ContractError('actual service producer must stop before device cleanup')
                if self.registry.service.collection_graph_active and (
                        not runtime._native_joined or runtime._holds or runtime._active_routes):
                    raise ContractError('actual collection graph actors must retire before device cleanup')
                if not self.registry.service.sequence_enabled:
                    self.registry.service.retire_device_failure(dispatcher=runtime.dispatcher)
            except BaseException as failure:  # noqa: BLE001 -- no hold credit for unconfirmed service cleanup.
                failed('service-device', failure)
        if failures:
            primary = failures[0]
            for later_failure in failures[1:]:
                primary.add_note('independent original cleanup: ' + str(later_failure))
            raise primary
        native_sha = self.writer.write_native_retirement(directory / f'native-{invocation}.json', report,
            run_id=run_id, invocation_id=invocation, deadline=deadline)
        settlement = {'schema_version': 1, 'kind': 'rust-player-host-consumer-settlement-v1',
            'run_id': run_id, 'invocation_id': invocation, 'service_id': self.registry.service_id,
            'native_retirement_sha256': native_sha, 'active_policy_references': 0,
            'native_pending': 0, 'started_producers': 0, 'gpu_fenced': True}
        settlement_sha = self.writer.write(directory / f'consumers-{invocation}.json', settlement, deadline=deadline, immutable=True)
        service = {'schema_version': 1, 'kind': 'rust-player-service-retirement-v1',
            'run_id': run_id, 'invocation_id': invocation, 'service_id': self.registry.service_id,
            'native_retirement_sha256': native_sha, 'consumer_settlement_sha256': settlement_sha,
            'service_joined': True, 'gpu_fenced': True}
        service_sha = self.writer.write(directory / f'service-{invocation}.json', service, deadline=deadline, immutable=True)
        cache = self.registry.retire_cache(runtime, service_retirement_sha256=service_sha,
            consumer_settlement_sha256=settlement_sha, deadline=deadline)
        cache_sha = self.writer.write(directory / f'cache-{invocation}.json', cache, deadline=deadline, immutable=True)
        writer_record = {'schema_version': 1, 'kind': 'rust-player-writers-retirement-v1',
            'run_id': run_id, 'invocation_id': invocation, 'writers': writers}
        writer_sha = self.writer.write(directory / f'writers-{invocation}.json', writer_record, deadline=deadline, immutable=True)
        account = runtime.recording_account()
        if account.native_bytes or account.external_bytes:
            raise ContractError('actual recording buffers remain live after all last consumers')
        self.host_health.update(buffers_released=True, native_retirement_sha256=native_sha,
            writer_retirement_sha256=writer_sha, service_retirement_sha256=service_sha,
            cache_retirement_sha256=cache_sha)
        if error is not None:
            self.host_health['errors'].append(type(error).__name__)
        self.servers_retired = clone(servers)
        if self._is_hpo:
            assert type(self) is RustHpoOperations
            self.sample_cuda('consumer-cache-retired')

    def freeze_state(self, state: Json, *, deadline: float) -> None:
        from gf_common.domain import digest
        from gf_training.rust_player_lineage import validate_run
        validate_run(state, hpo=self._is_hpo)
        if state['host_result'] != 'awaiting-supervised-finalization' or state['status'] not in ('complete', 'paused', 'incomplete'):
            raise ContractError('actual healthy computational boundary required')
        actual = self.admission.observation
        invocation = actual['invocation_id']
        current = state['invocations'][invocation]
        if (current['operation_sha256'] != self.control.operation_sha256
                or current['operation_path'] != str(self.control.operation_path)
                or current['execution_request'] != self.control.operation['execution_request']
                or current['admission_sha256'] != digest(actual)):
            raise ContractError('actual frozen invocation operation/request/admission differs')
        path = self._ownership.directory / f'state-{invocation}.json'
        checksum = self.writer.write(path, state, deadline=deadline, immutable=True)
        run_receipt = self.writer._completed[self._ownership.directory / 'run.json']
        run_receipt.require(self.writer, self._ownership.directory / 'run.json', checksum)
        self.frozen_state_path, self.frozen_state_sha256 = path, checksum

    def _write_protocol(self, path: Path, body: Json, *, deadline: float) -> str:
        from gf_common.artifacts import json_bound
        from gf_training.group_pack_resources import remaining
        from gf_training.rust_player_supervision import write_control_record
        with self.writer.parent_budget.reserve(32 * json_bound(body) + 65536):
            remaining(deadline)
            checksum = write_control_record(path, body)
            remaining(deadline)
            return checksum

    def prepare(self) -> Any:
        from gf_common.artifacts import json_bound
        from gf_common.domain import digest
        from gf_common.rust_player import initial_hpo_pause
        from gf_training.group_pack_resources import remaining
        from gf_training.rust_player_supervision import write_control_record
        # run_scope has closed its original borrower FD. The supervisor still
        # owns the actual OFD; this fixed control phase owns no parent mutations.
        if self.control._parent_borrowers:
            raise ContractError('actual parent borrowers must close before Prepared')
        actual = self.admission.observation
        invocation = actual['invocation_id']
        deadline = self.deadlines()['term_bits']
        remaining(deadline)
        if self.pool.sources or self.pool._close_holds or self.host_health['errors']:
            raise ContractError('actual Source/control retirement remains incomplete')
        common = {key: actual[key] for key in ('supervision_id', 'invocation_id', 'operation_id',
            'run_id', 'runtime_binding_sha256')}
        common['admission_sha256'] = digest(actual)
        servers = {'schema_version': 1, 'kind': 'rust-player-server-retirement-v1',
            **{key: common[key] for key in ('supervision_id', 'invocation_id', 'operation_id')},
            'servers': self.servers_retired}
        servers_path = self.control.root / f'servers-{invocation}.json'
        servers_sha = self._write_protocol(servers_path, servers, deadline=deadline)
        close = {'schema_version': 1, 'kind': 'rust-player-host-close-ack-v1', **common,
            'actors_joined': self.host_health['actors_joined'], 'service_joined': self.host_health['service_joined'],
            'writer_joined': self.host_health['writers_joined'], 'buffers_released': self.host_health['buffers_released'],
            'gpu_fenced': self.host_health['gpu_fenced'],
            **{key: self.host_health[key] for key in ('native_retirement_sha256', 'writer_retirement_sha256',
                'service_retirement_sha256', 'cache_retirement_sha256')},
            'servers_path': str(servers_path), 'servers_sha256': servers_sha, 'server_count': len(self.servers_retired)}
        close_path = self.control.root / f'close-{invocation}.json'
        close_sha = self._write_protocol(close_path, close, deadline=deadline)
        row = self.registry.records[self.state['updates']]
        initial = initial_hpo_pause(self.control.operation)
        prepared = {'schema_version': 2 if initial else 1,
            'kind': 'rust-player-initial-pause-prepared-v2' if initial else 'rust-player-prepared-v1', **common,
            'config_sha256': self.loaded.sha256, 'state': self.state['status'],
            'committed_update': self.state['updates'], 'generation': self.state['updates'],
            'state_sha256': self.frozen_state_sha256, 'generation_sha256': self.state['generation_sha256'],
            'artifacts_sha256': digest(row['artifact_files']),
            'source_manifest_sha256': None if initial else self.last_source_manifest_sha256,
            'close_ack_path': str(close_path), 'close_ack_sha256': close_sha}
        path = self.control.root / f'prepared-{invocation}.json'
        with self.writer.parent_budget.reserve(32 * json_bound(prepared) + 65536):
            remaining(deadline)
            import time

            from gf_simulator_client.performance_diagnostics import host_diagnostics
            diagnostics = host_diagnostics()
            prepared_sha = write_control_record(path, prepared)
            written_ns = time.monotonic_ns() if diagnostics is not None else None
            if diagnostics is not None:
                diagnostics.phase('prepared_written', diagnostics.scope(run_id=actual['run_id'],
                    operation_id=actual['operation_id'], invocation_id=invocation, phase='retirement'), monotonic_ns=written_ns,
                    links={'operation_sha256': self.control.operation_sha256, 'prepared_sha256': prepared_sha})
            remaining(deadline)
            return self.control.prepare(self.admission, path)

    def close_control_resources(self) -> None:
        if getattr(self, '_failure_traceback', None) is not None:
            import traceback
            traceback.clear_frames(self._failure_traceback)
        state = getattr(self, 'state', None)
        if state is not None:
            state.clear()
        if self.registry is not None:
            self.registry._drop_control_aliases()
        if self.resume_audit is not None:
            self.resume_audit.close()
        if self.registry is not None:
            self.registry._retire_restored_metadata()
        if self.pool is not None:
            self.pool.close()


def run_ordinary(control: Any, operation: Json, *, loaded: Any) -> Json:
    """Fixed internal ordinary entry; public command activation is separate."""
    return _run_local(control, operation, loaded=loaded, hpo=False)


def run_hpo(control: Any, operation: Json, *, loaded: Any,
            _campaign_parent_scope: Any = None, _campaign_owner: Any = None,
            _campaign_admitted: Any = None,
            _live_checkpoint: Any = None,
            _progress_factory: Callable[[Any], ProgressCallback] | None = None) -> Json:
    """Fixed internal Model4 entry under actual global HPO admission."""
    return _run_local(control, operation, loaded=loaded, hpo=True,
        _campaign_parent_scope=_campaign_parent_scope, _campaign_owner=_campaign_owner,
        _campaign_admitted=_campaign_admitted, _live_checkpoint=_live_checkpoint, _progress_factory=_progress_factory)


@contextmanager
def _consumed_campaign_parent(scope: Any, owner: Any, parent: Path) -> Iterator[Any]:
    """Consume the actual entered ExitStack, not a nullcontext around its owner."""
    from contextlib import ExitStack

    from gf_training.lineage import require_hpo_run_owner
    if type(scope) is not ExitStack:
        raise ContractError('actual entered campaign parent ExitStack required')
    with scope:
        actual = require_hpo_run_owner(parent, owner)
        if actual.directory != parent:
            raise ContractError('campaign parent differs from current operation')
        yield actual


def _clean_application_error(error: BaseException, writer: Any, health: Json) -> bool:
    """Necessary local facts only; this grants no Native return/retirement proof."""
    import sys

    from gf_training.group_pack_resources import CleanupError
    from gf_training.hpo_gpu_lease import AdmissionBusy, RecoveryRequired
    if (writer is None or writer.failed or writer._uncertain_closes
            or not all(health.get(key) is True for key in ('actors_joined', 'service_joined', 'writers_joined',
                'servers_joined', 'buffers_released', 'gpu_fenced'))):
        return False
    # Actual training already imported pinned Torch. Classification itself must
    # never import/initialize it in a cold or pure CPU metadata caller.
    torch_module = sys.modules.get('torch')
    accelerator_errors = (() if torch_module is None else
        (torch_module._C.AcceleratorError, torch_module._C.OutOfMemoryError))
    pending, seen = [error], set()
    while pending:
        current = pending.pop()
        if id(current) in seen: continue
        seen.add(id(current))
        if not isinstance(current, Exception) or isinstance(current,
                (ContractError, OSError, MemoryError, BufferError, CleanupError, AdmissionBusy, RecoveryRequired)):
            return False
        if isinstance(current, accelerator_errors):
            return False
        if any(getattr(current, key, None) is not None for key in ('cleanup_owner', 'source_cleanup_owner',
                'source_cleanup_error', 'learner_cleanup_owner', 'shared_cleanup_owner',
                '_hpo_storage_uncertain', '_owned_storage_writer')):
            return False
        pending.extend(item for item in (current.__cause__, current.__context__) if item is not None)
    return True


def _configure_device_environment(config: Any) -> bool:
    gpu = config.training.device != 'cpu' or config.model.inference.device != 'cpu'
    if not gpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    elif config.model.cuda_visible_devices is None:
        os.environ.pop('CUDA_VISIBLE_DEVICES', None)
    else:
        os.environ['CUDA_VISIBLE_DEVICES'] = config.model.cuda_visible_devices
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    return gpu


def _run_local(control: Any, operation: Json, *, loaded: Any, hpo: bool,
               _campaign_parent_scope: Any = None, _campaign_owner: Any = None,
               _campaign_admitted: Any = None,
               _live_checkpoint: Any = None,
               _progress_factory: Callable[[Any], ProgressCallback] | None = None) -> Json:
    from gf_simulator_client.performance_diagnostics import host_diagnostics, transition_phase
    performance = host_diagnostics()
    transition_phase(performance, 'startup', run_id=operation.get('run_id'),
        operation_id=operation.get('operation_id'))
    import asyncio
    import hashlib
    from contextlib import nullcontext
    from dataclasses import asdict
    from types import SimpleNamespace

    from gf_common.domain import canonical, digest
    from gf_common.hpo_storage import check_staged_collection_destinations
    from gf_common.rust_player import runtime_binding
    from gf_models.rust_player import sampling_runtime_identity
    from gf_training.lineage import run_lock, transfer_run_lock
    from gf_training.ppo_run import _run_ppo
    from gf_training.rust_player_supervision import HostControl, runtime_producer
    if (type(control) is not HostControl or operation is not control.operation
            or operation['schema_version'] != 2 or operation['operation_type'] != ('hpo-train' if hpo else 'ordinary-train')
            or canonical(loaded.effective) != canonical(asdict(loaded.config))):
        raise ContractError('actual known operation2/LoadedConfig required')
    config = loaded.config
    parent = Path(operation['parent_directory'])
    work = getattr(config.storage, 'collection_work_root', None)
    if work is not None:
        check_staged_collection_destinations(Path(work), parent, catalog_root=Path(config.storage.db_root))
    declaration = config.hpo_spec['runtime'] if hpo else config.run.player_runtime
    gpu = _configure_device_environment(config)
    # This is actual kernel-observed original supervisor data, not a substitute
    # control capability. Native admission independently checks this exact SHA.
    companion = SimpleNamespace(manifest={'executable_sha256': hashlib.sha256(
        Path(f'/proc/{control._parent_pid}/exe').read_bytes()).hexdigest()})
    producer = runtime_producer(companion, sampling_runtime_sha256=sampling_runtime_identity())
    bound = runtime_binding(declaration, producer)
    if digest(bound) != operation['runtime_binding_sha256'] or loaded.sha256 != operation['config_sha256']:
        raise ContractError('actual input/producer/runtime differs from operation2')
    budget = {'managed_ram_bytes': config.hpo_spec['operating']['managed_ram_bytes'] if hpo else 24 * 1024**3,
        'managed_cuda_bytes': config.hpo_spec['operating']['managed_cuda_bytes'] if hpo else config.run.global_cuda_budget_bytes if gpu else 0,
        'game_concurrency': declaration['game_concurrency'], 'player_worker_threads': declaration['player_worker_threads'],
        'max_batch_size': declaration['max_batch_size'], 'storage_bytes': config.storage.settings().budget_bytes,
        'source_workspace_bytes': config.preprocessing.memory_budget_mib * 1024**2}
    request = operation['execution_request']
    inherited = 'parent' in control._borrowed
    campaign_mode = any(value is not None for value in (_campaign_parent_scope, _campaign_owner, _campaign_admitted))
    scope: Any
    if campaign_mode:
        if (not hpo or inherited or control._phase != 'training'
                or control.initial_operation['operation_type'] != 'campaign-continue'
                or _campaign_parent_scope is None or _campaign_owner is None or not callable(_campaign_admitted)):
            raise ContractError('actual bound campaign/entered parent/admission notification required')
        _ = control.campaign_bootstrap
        scope = _consumed_campaign_parent(_campaign_parent_scope, _campaign_owner, parent)
    else:
        if not inherited and (control._phase != 'training' or control._cold is None or control._cold._finalized_sha256 is None):
            raise ContractError('actual finalized bind is required for outgoing parent acquisition')
        scope = nullcontext(None) if inherited else run_lock(parent)
    ops: Any = None
    admission: Any = None
    application_error: BaseException | None = None
    application_clean = False
    prepare_attempted = cleanup_attempted = False
    try:
        with scope as outgoing:
            if outgoing is not None:
                transfer_run_lock(outgoing, control)
            admission = control.admit(budget, producer)
            if campaign_mode:
                admission.require()
                _campaign_admitted(admission)  # Actual ACK only; callback cannot create admission.
            ops = RustHpoOperations(control, loaded, admission) if hpo else RustGameOperations(control, loaded, admission)
            ops._outgoing_owner = outgoing
            ops._progress_factory = _progress_factory
            if hpo:
                ops.live_checkpoint = _live_checkpoint
            try:
                report = asyncio.run(_run_ppo(loaded, ops.collect, parent,
                    mode=request['mode'], pause_after_update=request['pause_after_update'], _game_ops=ops))
            except BaseException as error:
                application_error = error
                application_clean = _clean_application_error(error, ops.writer, getattr(ops, 'host_health', {}))
                raise
        # The outgoing ACK-owned context has now positively closed WITHOUT
        # LOCK_UN; native custody survives through Prepared/physical exit.
        prepare_attempted = True
        prepared = ops.prepare()
        return {**report, 'computational_status': report['status'],
            'status': 'awaiting-supervised-finalization', 'prepared_sha256': prepared.sha256}
    except BaseException as error:
        primary = application_error if application_error is not None else error
        if primary is not error:
            vars(primary)['rust_player_parent_scope_cleanup_error'] = error
            application_clean = False
        if ops is not None:
            ops._failure_traceback = primary.__traceback__
            cleanup_attempted = True
            try:
                ops.close_control_resources()
            except BaseException as cleanup:  # noqa: BLE001 -- retain the initiating error and actual cleanup owner
                vars(primary)['rust_player_control_cleanup_error'] = cleanup
                application_clean = False
            vars(primary).setdefault('cleanup_owner', ops)
        if (campaign_mode and application_error is error and application_clean and not prepare_attempted
                and cleanup_attempted and admission is not None and not control._prepared and not control._terminal
                and not control._closed and control._phase == 'training' and not control._parent_borrowers
                and not ops.writer.failed and not ops.writer._uncertain_closes):
            try:
                if control.training_failure_is_settled(admission):
                    checksum = control.training_failed(admission, 'Training application error; no Source or retirement qualification')
                    vars(primary)['rust_player_training_failure_sha256'] = checksum
            except BaseException as report_error:  # noqa: BLE001 -- unknown ACK cannot replace/retry the original error
                vars(primary)['rust_player_failure_report_error'] = report_error
        if primary is error:
            raise
        raise primary
    finally:
        if ops is not None and not cleanup_attempted:
            ops.close_control_resources()


def finalize_cold(control: Any, cold: Any, *, loaded: Any) -> Any:
    from gf_simulator_client.performance_diagnostics import (
        finish_phase,
        host_diagnostics,
        transition_phase,
    )
    from gf_training.rust_player_completion import finalize_cold as actual_finalize
    performance = host_diagnostics()
    transition_phase(performance, 'cold', operation_id=control.operation.get('operation_id'),
        run_id=control.operation.get('run_id'))
    try:
        return actual_finalize(control, cold, loaded=loaded)
    finally:
        finish_phase(performance)


class RustHpoOperations(RustGameOperations):
    """Exact Model4/spec6 operations; same common loop, real global admission."""

    registry_schema = 8
    _is_hpo = True
    resume_audit: Any
    live_checkpoint: Any

    def __init__(self, control: Any, loaded: Any, admission: HostAdmission) -> None:
        super().__init__(control, loaded, admission)
        actual = admission.observation
        if actual['global_ticket'] is None or actual['context'] != control.operation['expected_context']:
            raise ContractError('actual global HPO admission/context required')
        self.stop_reason: str | None = None
        self.coordinator_phase = 'startup'
        self._gpu_samples: list[Json] = []

    def sample_cuda(self, phase: str) -> None:
        from gf_simulator_client.performance_diagnostics import host_diagnostics

        if host_diagnostics() is None:
            return

        import torch

        self.admission.require()
        with serialized_torch():
            peak_allocated, peak_reserved = self.registry.service.process_cuda_peaks()
            self._gpu_samples.append({'phase': phase,
                'allocated_bytes': torch.cuda.memory_allocated(0),
                'reserved_bytes': torch.cuda.memory_reserved(0),
                'process_peak_allocated_bytes': peak_allocated,
                'process_peak_reserved_bytes': peak_reserved,
                'captured_policy_backings': {str(generation): policy._inference_backings
                    for generation, policy in self.registry.policies.items()}})
        directory = self._ownership.directory / 'retirement'
        directory.mkdir(exist_ok=True)
        self.writer.write(directory / f'cuda-{self.admission.observation["invocation_id"]}.json',
            {'schema_version': 1, 'kind': 'rust-player-process-cuda-metrics-v1',
                'scope': 'current process Torch allocator samples/cumulative peaks; not whole-device usage or hard quota',
                'samples': self._gpu_samples}, deadline=self.deadlines()['term_bits'])

    def validate_config(self, config: Any) -> Any:
        from dataclasses import asdict

        from gf_common.domain import canonical
        from gf_common.rust_player import validate_player_model
        from gf_common.rust_ppo_source import source_encoder
        from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
        from gf_models.structured_binding import ConfiguredNeuralModelV4
        from gf_training.hpo_config import hpo_training_config, normalize_training_for_model
        if (config is not self.config or type(config.model) is not ConfiguredNeuralModelV4
                or config.model.checkpoint is not None
                or config.hpo_spec['schema_version'] != 6
                or config.training.device != 'cuda:0' or config.model.inference.device != 'cuda:0'
                or config.preprocessing.backend != 'python' or config.run.split != 'train'):
            raise ContractError('actual supported Model4/spec6 CUDA/Python HPO profile required')
        validate_player_model(config.hpo_spec["runtime"], config.model.model_id, hpo=True,
                              encoder=source_encoder(self.loaded.effective),
                              model_version=config.model.version, temporal_kind=config.model.temporal.kind)
        recipe = hpo_training_config(config.hpo_spec['training_recipe'])
        if canonical(asdict(normalize_training_for_model(config.model.model_id, recipe))) != canonical(config.hpo_spec['training_recipe']):
            raise ContractError('actual normalized Model4 recipe required')
        return config.model.architecture(layout=layout)

    def initialize_state(self, state: Json, config: Any) -> None:
        from gf_common.domain import digest
        from gf_training.rust_player_lineage import resume_identity
        super().initialize_state(state, config)
        state.update(run_variant='hpo-ppo-owned-rust-player-v1', model_version=config.model.version,
            model_id=config.model.model_id,
            hpo_spec_sha256=digest(config.hpo_spec), used_decisions=0, collected_decisions=0, stop_reason=None)
        classification = {name: state[name] for name in ('action_contract', 'purpose',
            'synthetic_capacity', 'rule_signature', 'layout_signature')}
        state['resume_identity'] = resume_identity(effective_config=state['effective_config'],
            identity=state['identity'], execution=state['execution'], classification=classification,
            storage_binding=state['storage_binding'], hpo=True)

    def controls(self, rng: Any, pool: list[int], position: int) -> Json:
        return {'schedule_opponent_rng': rng.bit_generator.state,
            'snapshot_pool': pool, 'collection_position': position}

    def phase(self, phase: str, **facts: Any) -> None:
        self.coordinator_phase = phase
        if self._progress is not None:
            observe(self._progress, {'phase': phase, **facts})

    def groups(self, config: Any, generation: int, label: str,
               snapshots: tuple[str, ...] | dict[int, str], rng: Any) -> Any:
        from dataclasses import asdict

        from gf_common.training_opponents import refresh_opponent, training_opponents
        from gf_training.hpo_collection import (
            training_groups_hpo,
            training_groups_hpo_generations,
            training_groups_hpo_refresh,
        )
        mixed = training_opponents(asdict(config))
        if mixed is not None and mixed['version'] == '2':
            assert isinstance(snapshots, dict)
            refresh_label, _ = refresh_opponent(config.actions, mixed)
            return training_groups_hpo_generations(config.training.seeds[0], generation, label, snapshots,
                collection_games=config.hpo_spec['training_recipe']['collection_games'], training_opponents=mixed,
                baselines={'heuristic': 'heuristic-card-instance-v2', 'heuristic_refresh': refresh_label})
        assert isinstance(snapshots, tuple)
        if mixed is not None:
            return training_groups_hpo_refresh(config.training.seeds[0], generation, label, snapshots, rng,
                collection_games=config.hpo_spec['training_recipe']['collection_games'],
                actions=config.actions, training_opponents=mixed)
        return training_groups_hpo(config.training.seeds[0], generation, label, snapshots, rng,
            collection_games=config.hpo_spec['training_recipe']['collection_games'])

    def linkage(self, state: Json, directory: Path, generation: int, groups: Any, bindings: Any) -> Json:
        from gf_common.card_instance_collection import hpo_recipe_role
        from gf_common.hpo import selection_context
        from gf_training.card_instance_source import frozen_linkage
        schema = hpo_recipe_role(self.config.hpo_spec['training_recipe']).schedule_schema
        link = frozen_linkage(state, directory, generation, groups, bindings, schedule_schema=schema)
        link['selection_context'] = selection_context(decision_budget=self.config.hpo_spec['decision_budget'],
            used_before=state['used_decisions'], learning_seed=state['seed'], batch=generation)
        return link

    def stop(self, state: Json, config: Any, usage: int, now: float, execution: float, admission: float) -> bool:
        if state['used_decisions'] == config.hpo_spec['decision_budget']:
            return True
        if usage > config.training.max_owned_bytes or now >= execution:
            raise RuntimeError('HPO actual execution/storage limit exceeded')
        if state['updates'] >= config.training.max_updates:
            self.stop_reason = 'update_cap'
        elif now >= admission:
            self.stop_reason = 'time_cap'
        elif usage + config.training.admission_reservation_bytes > config.training.max_owned_bytes:
            self.stop_reason = 'storage_cap'
        return self.stop_reason is not None

    def update_record(self, update: Json, state: Json, numeric_files: Json) -> None:
        from gf_common.domain import digest
        super().update_record(update, state, numeric_files)
        source = self.registry.pending
        proof = source.proof
        update.update(schema_version=8, model_id=state['model_id'], model_version=state['model_version'], origin='producer-owned-v1', encoder=proof['encoder'],
            hpo_spec_sha256=digest(self.config.hpo_spec), collected_decisions=proof['selection']['collected_decisions'],
            used_decisions=proof['selection']['used_decisions'],
            overshoot_decisions=proof['selection']['collected_decisions'] - proof['selection']['used_decisions'],
            expected_optimizer_step_delta=proof['expected_optimizer_step_delta'])

    def retain(self, directory: Path, generation: int, config: Any, deadline: float, *,
               next_collection_admission: float | None = None, pause_after_update: int | None = None) -> None:
        state = self.registry.state
        if directory != self.registry.directory or generation != state['updates']:
            raise ContractError('actual current HPO generation retention required')
        operating = config.hpo_spec['operating']
        defer = (
            operating.get('prejoin_retirement_workspace_bytes') is not None
            and next_collection_admission is not None and time.monotonic() < next_collection_admission
            and generation != pause_after_update and generation < config.training.max_updates
            and state['used_decisions'] != config.hpo_spec['decision_budget']
            and generation not in operating.get('checkpoint_evaluation', {}).get('updates', ())
            and (self.live_checkpoint is None or not self.live_checkpoint.due(self, state))
        )
        self.registry.retain_hpo(self.collector.runtime,
            consumer_settlement_sha256=self.last_consumer_settlement_sha256, deadline=deadline,
            defer_artifacts=defer)
