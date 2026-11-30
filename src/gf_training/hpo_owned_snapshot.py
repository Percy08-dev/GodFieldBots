"""One actual learner-state export, distinct inference/resume memfd owners."""
from __future__ import annotations

import hashlib
import json
import os
import time
import weakref
from dataclasses import asdict
from pathlib import Path
from typing import Any

from gf_common.artifacts import ArtifactAdmission, json_bound
from gf_common.domain import ContractError, Json, canonical, digest, integer
from gf_common.ram_bank import MAX_BANK_BYTES, ReadonlyRamBankSet
from gf_models.adam_state import capture_adam, capture_weights, stat_identities
from gf_models.arrays import MAX_ARRAY_BYTES, sha256
from gf_models.pt import payload_files, save_pt, tensor_storage_bytes, tensor_storages
from gf_models.sharded_arrays import (
    create_output_directory,
    write_owned_json,
)
from gf_models.structured_artifacts import (
    _validate_shuffle_owner,
    producer_identity,
    validate_save_context,
)
from gf_models.structured_binding import inference_model
from gf_models.structured_config import architecture_identity
from gf_training.hpo_artifacts import _recipe_options, checked_phase_limits, save_estimate

_TOKEN = object()


def _backings(banks: ReadonlyRamBankSet) -> tuple[tuple[int, int, int], ...]:
    return tuple((stat.st_dev, stat.st_ino, stat.st_size)
        for stat in (os.fstat(bank.fileno()) for bank in banks.banks))


class OwnedSaveAck:
    """Issued only after this snapshot's actual writer completes all files."""
    def __init__(self, token: object, snapshot: OwnedModelSnapshot, writer: object, files: Json, inference_manifest: Json, resume_manifest: Json) -> None:
        if token is not _TOKEN or snapshot._writer is not writer:
            raise ContractError('actual snapshot writer completion required')
        self._snapshot, self._writer = snapshot, writer
        self._files = canonical(files).encode()
        self._resume_manifest = (canonical(resume_manifest) + '\n').encode()
        if hashlib.sha256(self._resume_manifest).hexdigest() != files['resume.json']:
            raise ContractError('actual resume writer manifest/hash differs')
        self._inference_manifest=(canonical(inference_manifest)+'\n').encode()
        if hashlib.sha256(self._inference_manifest).hexdigest()!=files['inference.json']:
            raise ContractError('actual inference writer manifest/hash differs')
        self.generation, self.optimizer_steps = snapshot.generation, snapshot.optimizer_steps
        self._inference, self._resume = _backings(snapshot.inference), snapshot.resume
        self.file_identities = stat_identities(snapshot._save_directory, files)
        if any(self.file_identities[name] != expected for name, expected in snapshot._file_identities.items()):
            raise ContractError('actual checkpoint PT changed before save completion')

    @property
    def files(self) -> Json:
        return json.loads(self._files)

    @property
    def inference_manifest(self) -> Json:
        return json.loads(self._inference_manifest)

    def require(self, snapshot: OwnedModelSnapshot) -> None:
        if (snapshot is not self._snapshot or snapshot.save_ack is not self or snapshot._writer is not self._writer
                or self.generation != snapshot.generation or self.optimizer_steps != snapshot.optimizer_steps
                or self._inference != _backings(snapshot.inference) or self._resume is not snapshot.resume):
            raise ContractError('save ACK differs from actual writer/snapshot/generation/backings')


class OwnedModelSnapshot:
    def __init__(self, token: object, learner: Any, inference: ReadonlyRamBankSet,
                 resume: Json, inference_metadata: Json, resume_metadata: Json,
                 *, generation: int, budget: ArtifactAdmission, reservation: Any, resume_reservation: Any) -> None:
        if token is not _TOKEN:
            raise ContractError('snapshot must originate at actual learner export')
        self.inference = inference
        self.resume: Json | None = resume
        self.generation, self.optimizer_steps = generation, learner.steps
        self._inference_metadata = canonical(inference_metadata).encode()
        self._resume_metadata = canonical(resume_metadata).encode()
        self._learner, self._budget, self._reservation = learner, budget, reservation
        self._resume_reservation = resume_reservation
        resume_storages = tensor_storages(resume)
        self._resume_bytes = sum(storage.nbytes() for storage in resume_storages)
        self._resume_storages: tuple[weakref.ReferenceType[Any], ...] | None = tuple(
            weakref.ref(storage) for storage in resume_storages)
        self.timings: dict[str,float] = {}
        self._save_budget_limit = 512*1024**2
        self.resident_bytes = inference.admitted_bytes+self._resume_bytes+16*json_bound((inference_metadata,resume_metadata))+65536
        self._manifest_reservation: Any = None
        self._writer: object | None = None
        self.save_ack: OwnedSaveAck | None = None
        self._actor_capability: Any = None
        self._state = 'SEALED'
        self.identity = digest({'generation': generation, 'steps': self.optimizer_steps,
            'inference': _backings(inference), 'resume_tensor_bytes': self._resume_bytes,
            'inference_metadata': inference_metadata, 'resume_metadata': resume_metadata})

    @property
    def inference_manifest(self) -> Json:
        if self.save_ack is None: raise ContractError('actual inference writer completion required')
        self.save_ack.require(self)
        return self.save_ack.inference_manifest

    @property
    def actor_metadata(self) -> Json:
        if self.save_ack is None:
            raise ContractError('actor metadata requires actual successful save')
        self.save_ack.require(self)
        return {'protocol_version': 9, 'command': 'SYNC_OWNED', 'generation': self.generation,
            'snapshot_identity': self.identity, 'inference_digest': self.save_ack.files['inference.json'],
            'inference': json.loads(self._inference_metadata),
            'arrays': [asdict(descriptor) for bank in self.inference.banks for descriptor in bank.descriptors]}

    @property
    def actor_capability(self) -> Any:
        from gf_common.hpo_actor_snapshot import _issue_actor_snapshot
        _check_actor_origin(self)
        if self._actor_capability is None:
            self._actor_capability=_issue_actor_snapshot(self,inference=self.inference,
                metadata=self.actor_metadata,check_origin=_check_actor_origin,budget=self._budget)
        self._actor_capability.require()
        return self._actor_capability

    def save(self, directory: Path, *, shard_bytes: int = MAX_ARRAY_BYTES) -> OwnedSaveAck:
        if self._state != 'SEALED':
            raise ContractError('snapshot save is single use')
        started = time.perf_counter()
        self._state, self._writer = 'FAILED', object()
        integer(shard_bytes, 1, MAX_ARRAY_BYTES)
        scratch = self.inference.size + 32 * (len(self._inference_metadata) + len(self._resume_metadata)) + 65536
        self._save_directory = directory
        assert self.resume is not None
        import torch
        try:
            if self.resident_bytes+scratch>self._save_budget_limit:
                raise ContractError('owned snapshot/save aggregate envelope exceeded before codec')
            with self._budget.reserve(scratch):
                create_output_directory(directory, 'inference.json')
                self._file_identities: dict[str, tuple[int, ...]] = {}
                inference = json.loads(self._inference_metadata)
                inference['weights'] = save_pt(directory, 'weights',
                    {name: torch.from_numpy(self.inference.array(name).copy())
                        for name in self.resume['parameter_names']},
                    identities=self._file_identities)
                write_owned_json(directory/'inference.json', inference)
                inference_digest = sha256(directory/'inference.json')
                resume = json.loads(self._resume_metadata)
                resume['inference_digest'] = inference_digest
                resume['state'] = save_pt(directory, 'resume', self.resume, identities=self._file_identities)
                write_owned_json(directory/'resume.json', resume)
                files = {**payload_files(inference['weights'], 'weights'), **payload_files(resume['state'], 'resume'),
                    'inference.json': inference_digest, 'resume.json': sha256(directory/'resume.json')}
                manifest_charge=32*json_bound(inference)+65536
                if self.resident_bytes+scratch+manifest_charge>self._save_budget_limit:
                    raise ContractError('owned saved inference metadata exceeds aggregate save envelope')
                self._manifest_reservation=self._budget.reserve(manifest_charge)
                self.resident_bytes+=manifest_charge
                ack = OwnedSaveAck(_TOKEN, self, self._writer, files, inference, resume)
            self.save_ack, self._state = ack, 'SAVED'
            self.timings['save_seconds'] = time.perf_counter()-started
            return ack
        except BaseException:
            self._learner._owned_failed = True
            raise

    def retire_resume(self) -> None:
        if self._resume_storages is not None:
            self.resume = None
            if self.save_ack is not None:
                self.save_ack._resume = None
            if any(storage() is not None for storage in self._resume_storages):
                raise BufferError('live saved resume tensor storage still owns its reservation')
            self._resume_reservation.close()
            self._resume_storages = None
            self.resident_bytes -= self._resume_bytes

    def close(self) -> None:
        self.inference.close()
        self.retire_resume()
        self._reservation.close()
        if self._manifest_reservation is not None: self._manifest_reservation.close()
        if self._actor_capability is not None:
            self._actor_capability._retire_origin(self)
        self._state = 'RETIRED'


def _check_actor_origin(owner: OwnedModelSnapshot) -> None:
    if type(owner) is not OwnedModelSnapshot or owner._state!='SAVED' or owner.save_ack is None:
        raise ContractError('actor capability requires actual complete local snapshot save')
    owner.save_ack.require(owner)


def export_learner_snapshot(learner: Any, *, budget: ArtifactAdmission,
                            save_budget_bytes: int = 512*1024**2,
                            code_revision: str | None = None) -> OwnedModelSnapshot:
    from gf_training.hpo_numeric import HpoLearner
    started = time.perf_counter()
    if type(learner) is not HpoLearner or getattr(learner, '_owned_failed', False):
        raise ContractError('actual healthy HPO learner required')
    if learner._owned_legacy:
        raise ContractError('legacy update/restore cannot issue producer-owned snapshot generation')
    if learner._owned_source_budget is not None and learner._owned_source_budget is not budget:
        raise ContractError('owned snapshot export requires SAME invocation Source account')
    existing = getattr(learner, '_owned_snapshot', None)
    if existing is not None:
        return existing
    checked_phase_limits({'numeric_budget_bytes':MAX_BANK_BYTES,'save_budget_bytes':save_budget_bytes})
    devices = 0 if learner.binding.device == 'cpu' else learner.torch.cuda.device_count()
    estimate = save_estimate(learner.model, cuda_devices=devices)
    if estimate['additional_bytes'] > save_budget_bytes:
        raise ContractError('owned snapshot/save envelope exceeded before export')
    options = _recipe_options(learner.training)
    learner._context.bind(learner.network)
    learner._context.check(learner.input_binding)
    recipe = validate_save_context(learner.network, learner.model, learner.binding, learner.optimizer,
        _optimizer_recipe=options['_optimizer_recipe'], **learner._options)
    _validate_shuffle_owner(learner.shuffle)
    learner.synchronize()
    learner._owned_source_budget=budget
    live_adam_bytes = sum(tensor.numel() * tensor.element_size()
        for state in learner.optimizer.state.values() for tensor in state.values())
    resume_upper = live_adam_bytes + (devices + 1) * 65536
    export_bytes = estimate['weights_bytes'] + estimate['metadata_bytes']
    resume_reservation = budget.reserve(resume_upper)
    inference = reservation = export_reservation = None
    try:
        export_reservation = budget.reserve(export_bytes)
        weights = {name: tensor.numpy() for name, tensor in capture_weights(learner.network).items()}
        state = capture_adam(learner.network, learner.optimizer, learner.shuffle, learner.steps, learner.binding.device)
        resume_bytes = tensor_storage_bytes(state)
        if resume_bytes > resume_upper:
            raise ContractError('Torch RNG export exceeds its pinned reservation')
        shrink = getattr(resume_reservation, 'resize', None) or getattr(resume_reservation, 'shrink', None)
        if shrink is not None:
            shrink(resume_bytes)
        context = learner._context
        common = {'schema_version': context.schema, **context.classification(), **context.semantics(learner.model),
            'action_config_hash': learner.action_config_hash}
        inference_metadata = {**common, 'kind': 'structured-inference', 'model': inference_model(learner.model),
            'architecture_identity': architecture_identity(learner.model, **learner._options),
            'producer': producer_identity(code_revision)}
        resume_metadata = {**common, 'kind': 'structured-resume', **options['_resume_metadata'],
            'model': asdict(learner.model), 'binding': asdict(learner.binding), 'resume_identity': learner.resume_identity,
            'producer': producer_identity(), 'optimizer_steps': learner.steps, 'optimizer_recipe': recipe,
            'cuda_rng_count': len(state['torch_cuda_rng'])}
        metadata_charge=16*json_bound((inference_metadata,resume_metadata))+65536
        names = len(weights)
        backing_count = (names + 255) // 256
        bank_charge = sum(array.nbytes for array in weights.values()) + 1088 * names + (65536 + 4096) * backing_count
        if export_bytes + resume_bytes + metadata_charge + bank_charge > save_budget_bytes:
            raise ContractError('owned export/metadata/bank aggregate envelope exceeded before memfd')
        reservation = budget.reserve(metadata_charge)
        inference = ReadonlyRamBankSet.build(weights, budget, max_bytes=min(MAX_BANK_BYTES,save_budget_bytes))
        del weights
        export_reservation.close()
        export_reservation = None
        output = OwnedModelSnapshot(_TOKEN, learner, inference, state, inference_metadata, resume_metadata,
            generation=getattr(learner, '_owned_generation', 0), budget=budget, reservation=reservation,
            resume_reservation=resume_reservation)
        output._save_budget_limit = save_budget_bytes
        output.timings['snapshot_seconds'] = time.perf_counter()-started
        learner._owned_snapshot = output
        return output
    except BaseException:
        if inference is not None:
            inference.close()
        resume_reservation.close()
        if export_reservation is not None:
            export_reservation.close()
        if reservation is not None:
            reservation.close()
        raise
