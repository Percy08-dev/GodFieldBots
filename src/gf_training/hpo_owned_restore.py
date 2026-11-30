"""One external owned checkpoint import under the actual new lock/admission.

Metadata validation is deliberately separate from full historical sample audits.
Only current resume and required pool inference arrays are decoded here.
"""
from __future__ import annotations

import hashlib
import os
import re
import stat
import weakref
from dataclasses import asdict
from pathlib import Path
from typing import Any

from gf_common.artifacts import ArtifactPhaseAdmission, json_bound
from gf_common.domain import ContractError, Json, canonical, clone, closed, digest, integer
from gf_common.hpo import require_owned_record_version, selected_locations
from gf_common.ram_bank import MAX_BANK_BYTES, ReadonlyRamBankSet
from gf_models.pt import open_pt, payload_files, pt_descriptor
from gf_models.structured_sealed import SealedScan, checksum
from gf_training.hpo_update_storage import check_update_inventory, read_hpo_update
from gf_training.lineage import checkpoint_path, generation_path, require_hpo_run_owner

_TOKEN=object()


class _ColdScan(SealedScan):
    """Cached JSON once; original external decoders and physical fences remain."""
    def __init__(self, ownership: Any, phase: ArtifactPhaseAdmission, deadline: float) -> None:
        self.root=ownership.directory
        self.phase=phase
        self._charges: list[Any]=[]
        self._scratch=0
        self._objects: dict[tuple[Path, bool], Json] = {}
        self._directories: dict[Path,tuple[Any,...]]={}
        super().__init__(max_owned_bytes=phase.limit,deadline=deadline)

    def charge(self, size: int, *, temporary: bool=False) -> None:
        super().charge(size,temporary=temporary)
        amount=max(0,size-self._scratch) if temporary else size
        if amount: self._charges.append(self.phase.reserve(amount))
        if temporary: self._scratch=max(self._scratch,size)

    def object(self, path: Path, expected: str | None=None) -> Json:
        return self._cached_object(path, expected, compressed=False)

    def hpo_zstd_object(self, path: Path, expected: str) -> Json:
        return self._cached_object(path, checksum(expected), compressed=True)

    def _cached_object(self, path: Path, expected: str | None, *, compressed: bool) -> Json:
        key = (path, compressed)
        if key in self._objects:
            if expected is not None and self.verified_digest(path)!=expected:
                raise ContractError('cold cached original hash mismatch')
            return self._objects[key]
        value = (super().hpo_zstd_object(path, checksum(expected)) if compressed else
            super().object(path, expected))
        self._objects[key] = value
        return value

    def finalize(self) -> None:
        # Original decoded objects/arrays are retained; identity fences catch
        # mutation without decoding or reopening every historical file again.
        self.check()
        self.recheck_pt()
        _check_archive_presence(self)
        self.recheck_directories()
        from gf_models.structured_sealed import _identity
        for path,(identity,_sha) in self.files.items():
            if _identity(path.lstat())!=identity or path.is_symlink():
                raise ContractError('cold imported original changed')
        for directory,(identity,names) in self._directories.items():
            if _identity(directory.lstat())!=identity: raise ContractError('cold parent directory changed')
            with os.scandir(directory) as entries:
                if tuple(sorted(entry.name for entry in entries))!=names: raise ContractError('cold directory inventory changed')
        for directory,names in self.inventories.items():
            current,_=self._inventory(directory,names)
            if current!=names: raise ContractError('cold namespace changed')

    def directories(self, path: Path, expected: set[str]) -> None:
        import stat

        from gf_models.structured_sealed import _identity
        before=path.lstat()
        if not stat.S_ISDIR(before.st_mode): raise ContractError('cold parent namespace must be a directory')
        self.charge(1024+1024*len(expected))
        with os.scandir(path) as entries:
            names=[]
            for entry in entries:
                self.check()
                if not entry.is_dir(follow_symlinks=False) or entry.name not in expected:
                    raise ContractError('foreign cold parent directory entry')
                names.append(entry.name)
        if set(names)!=expected or len(names)!=len(expected): raise ContractError('cold parent directory inventory mismatch')
        identity=_identity(path.lstat())
        if identity!=_identity(before): raise ContractError('cold parent namespace changed')
        self._directories[path]=(identity,tuple(sorted(expected)))

    def close(self) -> None:
        self._objects.clear()
        self.payloads.clear()
        self.payload_hashes.clear()
        for charge in self._charges: charge.close()
        self._charges.clear()


def _regular_info(path: Path) -> Any:
    try: info=path.lstat()
    except FileNotFoundError: info=None
    if info is None or not stat.S_ISREG(info.st_mode):
        raise ContractError('required owned original regular file missing or replaced')
    return info


def _bounded_archive_object(scan: Any, path: Path, expected: str | None=None) -> Json:
    from gf_common.group_pack import MAX_JSON
    if _regular_info(path).st_size>MAX_JSON: raise ContractError('owned archive control exceeds original bound')
    return scan.object(path,expected)


def _check_archive_presence(scan: Any) -> None:
    from gf_models.structured_sealed import _identity
    for path,identity in getattr(scan,'_owned_archive_presence',{}).items():
        if _identity(_regular_info(path))!=identity:
            raise ContractError('owned archive original changed after presence validation')


def _archive_presence(scan: Any, state: Json, update: Json) -> None:
    """Control-only archive fence: no SQLite/member/decompression/DB hash access."""
    from gf_models.structured_sealed import _identity
    from gf_training.group_pack_db import DATABASE, descriptor_name, validate_descriptor
    from gf_training.group_pack_source import _no_symlink_path
    locator_path=scan.root/update['collection']/'collection.locator.json'
    locator=closed(_bounded_archive_object(scan,locator_path),{'format','schema_version','descriptor','descriptor_sha256'})
    integer(locator['schema_version'],1,1)
    if locator['format']!='sqlite-group-pack-locator-v1' or type(locator['descriptor']) is not str:
        raise ContractError('owned archive requires exact original locator')
    root=Path(state['effective_config']['storage']['db_root'])/state['run_id']/'collections'/update['batch_id']
    expected=root/descriptor_name('published')
    if locator['descriptor']!=str(expected): raise ContractError('owned locator targets foreign archive namespace')
    missing=False
    try: _no_symlink_path(root)
    except FileNotFoundError: missing=True
    if missing: raise ContractError('owned archive directory missing')
    descriptor=validate_descriptor(_bounded_archive_object(scan,expected,checksum(locator['descriptor_sha256'])))
    if descriptor['publication']!='published': raise ContractError('owned archive descriptor is not published')
    controls={row['name']:row for row in descriptor['controls']}
    if ('manifest.json' not in controls or controls['manifest.json']['sha256']!=update['collection_manifest_sha256']
            or controls['manifest.json']['bytes']<=0):
        raise ContractError('owned published descriptor differs from committed collection manifest')
    names={DATABASE,expected.name}
    predecessor=root/descriptor_name('pending')
    if predecessor.exists() or predecessor.is_symlink():
        pending=_bounded_archive_object(scan,predecessor)
        validate_descriptor(pending)
        if pending!={**descriptor,'publication':'pending'}:
            raise ContractError('owned published predecessor differs from same original seal')
        names.add(predecessor.name)
    scan.inventory(root,names)
    database=root/DATABASE
    info=_regular_info(database)
    if info.st_size!=descriptor['database_bytes']:
        raise ContractError('owned archive physical database size differs from published descriptor')
    scan.charge(1024+4*len(str(database)))
    if not hasattr(scan,'_owned_archive_presence'): scan._owned_archive_presence={}
    identity=_identity(info)
    previous=scan._owned_archive_presence.get(database)
    if previous is not None and previous!=identity: raise ContractError('owned archive changed between control inspections')
    scan._owned_archive_presence[database]=identity
    _check_archive_presence(scan)


def _owned_retirement_status(scan: Any, number: int, name: str, row: Json, expected: str) -> str:
    """Registry6 SHA-pointer records, independent of legacy inline _receipt."""
    from gf_training.hpo_lineage import _identity as validate_identity
    closed(row,{'sha256','status','deletion_intent','deletion_receipt'})
    if checksum(row['sha256'])!=expected: raise ContractError('owned retirement original file hash differs')
    if row['status']=='retained':
        if row['deletion_intent'] is not None or row['deletion_receipt'] is not None:
            raise ContractError('owned retained file contains uncertain retirement evidence')
        return 'retained'
    if row['status']!='deleted': raise ContractError('owned uncertain retirement cannot import')
    root=scan.root/'retention'
    stem=f'{number:06}-{name}'
    intent=scan.object(root/(stem+'.intent.json'),checksum(row['deletion_intent']))
    receipt=scan.object(root/(stem+'.receipt.json'),checksum(row['deletion_receipt']))
    keys={'schema_version','origin','generation','name','sha256','original_identity','staging_basename'}
    closed(intent,keys); closed(receipt,keys)
    integer(intent['schema_version'],1,1); integer(intent['generation'],number,number)
    integer(receipt['schema_version'],1,1); integer(receipt['generation'],number,number)
    if (intent['origin']!='producer-owned-v1' or intent['name']!=name or checksum(intent['sha256'])!=expected
            or receipt!=intent):
        raise ContractError('owned retirement completion differs from original intent/file/generation')
    validate_identity(intent['original_identity'])
    validate_identity(receipt['original_identity'])
    staging=intent['staging_basename']
    if type(staging) is not str or re.fullmatch(r'prune-[0-9a-f]{32}',staging) is None:
        raise ContractError('owned retirement staging namespace invalid')
    for path in (scan.root/'artifacts'/staging,checkpoint_path(scan.root,number)/name):
        if path.exists() or path.is_symlink(): raise ContractError('owned completed retirement remains physically present')
    return 'deleted'


_DECODE_QUARANTINE: list[Any]=[]


class _DecodeReceipt:
    def __init__(self) -> None:
        self.closed=True
        self.error: BaseException | None=None


def _finish_decode(reservation: Any, receipt: _DecodeReceipt) -> None:
    try: reservation.close()
    except BaseException as error:  # noqa: BLE001 - finalizer keeps actual uncertain admission, never retries
        receipt.error=error
        _DECODE_QUARANTINE.append((reservation,receipt,error))
    else: receipt.closed=True


def _keep_decode_alive(owner: Any) -> None:
    # weakref.finalize holds this owner, never the ndarray itself.
    pass


class _DecodeEnvelope:
    """Actual reservation lives through decoded arrays AND decoder traceback frames."""
    def __init__(self, reservation: Any, receipt: _DecodeReceipt) -> None:
        self.reservation=reservation
        receipt.closed=False
        try: weakref.finalize(self,_finish_decode,reservation,receipt)
        except BaseException:
            _finish_decode(reservation,receipt)
            raise

    def hold(self, array: Any) -> None:
        weakref.finalize(array,_keep_decode_alive,self)


def _hold_decoded_values(value: Any, owner: _DecodeEnvelope) -> None:
    if isinstance(value, dict):
        for child in value.values():
            _hold_decoded_values(child, owner)
    elif isinstance(value, (tuple, list)):
        for child in value:
            _hold_decoded_values(child, owner)
    elif hasattr(value, 'nbytes'):
        owner.hold(value)


def _decode_checkpoint(directory: Path, prefix: str, descriptor: Json, *, model: Any,
                       scan: Any, decodes: list[Any], inference_arrays: bool = False) -> Json:
    """Retain actual CPU storage until its tensors and views have retired."""
    metadata = pt_descriptor(descriptor, prefix, max_bytes=model.resources.max_owned_bytes)
    receipt = _DecodeReceipt()
    decodes.append(receipt)
    metadata_bytes = metadata['size'] - metadata['tensor_bytes']
    reservation = scan.phase.reserve(metadata['tensor_bytes'] + 8 * metadata_bytes + 65536)
    decode = _DecodeEnvelope(reservation, receipt)
    result = scan.pt(directory, prefix, metadata, decode=True, _admitted_decode=True)
    if inference_arrays:
        from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT
        from gf_models.adam_state import weight_shapes
        from gf_models.structured_config import parameter_shapes
        weight_shapes(result, parameter_shapes(model, layout=CORRECTED_CARD_INSTANCE_LAYOUT))
        result = {name: value.numpy() for name, value in result.items()}


    _hold_decoded_values(result, decode)
    return result


def _decode_banks_data(directory: Path, descriptor: Json, *, model: Any, maximum: int,
                       budget: Any, scan: Any, partial_banks: list[Any],
                       decodes: list[Any]) -> ReadonlyRamBankSet:
    arrays = _decode_checkpoint(directory, 'weights', descriptor, model=model, scan=scan, decodes=decodes,
        inference_arrays=True)
    bankset = ReadonlyRamBankSet.build(arrays, budget, max_bytes=maximum)
    partial_banks.append(bankset)
    return bankset


def _transfer_resume_pt(directory: Path, descriptor: Json, *, maximum: int, budget: Any,
                        scan: Any) -> ReadonlyRamBankSet:
    """Cold wire handoff owns a sealed copy of the original serialized PT."""
    import numpy as np

    from gf_common.artifact_hash_policy import verify_hashes_enabled
    from gf_models.pt import file_identity

    metadata = pt_descriptor(descriptor, 'resume')
    scan.pt(directory, 'resume', metadata, verify_hashes=False)
    path = directory / metadata['file']
    with open_pt(path, metadata) as (source, stat), budget.reserve(metadata['size']):
        if file_identity(stat) != scan.original_identity(path):
            raise ContractError('cold resume PT differs from its inspected original')
        raw = source.read(metadata['size'])
        if len(raw) != metadata['size']:
            raise ContractError('cold resume PT copy is incomplete')
        if verify_hashes_enabled() and path not in scan.payload_hashes:
            if hashlib.sha256(raw).hexdigest() != metadata['sha256']:
                raise ContractError('cold resume PT checksum differs')
            scan.payload_hashes.add(path)
        return ReadonlyRamBankSet.build({'resume.pt': np.frombuffer(raw, dtype=np.uint8)}, budget, max_bytes=maximum)


def _owned_update_metadata(update: Json, state: Json, previous: Json, current: Json) -> None:
    from gf_training.hpo_config import finite_number, hpo_training_config
    from gf_training.hpo_lineage import _CLASSIFICATION, HPO_UPDATE_FIELDS, _selection, hpo_spec
    from gf_training.hpo_source import learner_context_costs
    require_owned_record_version(update,'update')
    shared=state['run_variant']=='hpo-ppo-owned-shared-v1'
    closed(update,HPO_UPDATE_FIELDS|{'origin','encoder'}|({'storage_binding'} if 'storage_binding' in state else set())|({'service_usage'} if shared else set()))
    if update['schema_version']!=(7 if shared else 6):raise ContractError('owned update mode/version differs')
    generation=current['generation']
    integer(update['generation'],generation,generation)
    for key in ('run_id','model_id','model_version','input_recipe','hpo_spec_sha256',*_CLASSIFICATION):
        if canonical(update[key])!=canonical(state[key]): raise ContractError('owned update identity mismatch')
    batch=f'batch-{generation-1:06}'
    if (update['status']!='complete' or update['health']!={} or update['parent_sha256']!=current['parent_sha256']
            or update['batch_id']!=batch or update['collection']!='collections/'+batch or update['numeric']!='numeric/'+batch):
        raise ContractError('owned update lineage/namespace/health mismatch')
    if 'storage_binding' in state and update['storage_binding']!=state['storage_binding']:
        raise ContractError('owned update storage binding mismatch')
    proof=closed(update['source_proof'],{'schema_version','origin','encoder','manifest_sha256','games','generation','batch_id',
        'selection','selection_sha256','replay_reconciled','snapshot_identity','expected_optimizer_step_delta','context_costs'}|({'service_usage'} if shared else set()))
    if proof['schema_version']!=(6 if shared else 5):raise ContractError('owned proof mode/version differs')
    require_owned_record_version(proof,'proof')
    if (proof['generation']!=generation-1 or type(proof['generation']) is not int
            or proof['batch_id']!=batch or proof['replay_reconciled'] is not False
            or proof['snapshot_identity']!=previous['snapshot_identity']
            or checksum(proof['manifest_sha256'])!=update['collection_manifest_sha256']
            or digest(proof['selection'])!=proof['selection_sha256']):
        raise ContractError('owned capture proof parent/selection mismatch')
    selection=_selection(proof['selection'],state,previous,generation-1)
    recipe=hpo_training_config(hpo_spec(state)['training_recipe'])
    used=selection['used_decisions']; collected=selection['collected_decisions']
    delta=recipe.epochs*((used+recipe.minibatch_size-1)//recipe.minibatch_size)
    for key,value in {'used_decisions':used,'accepted_decisions':used,'collected_decisions':collected,
            'overshoot_decisions':collected-used,'expected_optimizer_step_delta':delta,
            'actual_games':recipe.collection_games,'planned_games':recipe.collection_games}.items():
        integer(update[key],value,value)
    integer(proof['games'],recipe.collection_games,recipe.collection_games)
    integer(proof['expected_optimizer_step_delta'],delta,delta)
    if proof['context_costs']!=learner_context_costs(selection,recipe):
        raise ContractError('owned proof context counts mismatch')
    for key,amount in (('used_decisions',used),('collected_decisions',collected),('optimizer_steps',delta)):
        if current[key]!=previous[key]+amount: raise ContractError('owned cumulative counters mismatch')
    seats=update['learner_seats']
    if type(seats) is not dict or len(seats)!=recipe.collection_games: raise ContractError('owned full learner seats required')
    for name,seat in seats.items():
        from gf_models.structured_sealed import basename
        basename(name); integer(seat,1,2)
    # Same external numerical count/finite validator used at actual Wire8 ACK.
    from types import SimpleNamespace

    from gf_training.hpo_owned_process import _owned_metrics
    metrics=update['metrics']
    extras={'elapsed_seconds','save_seconds','peak_cpu_memory_bytes','snapshot_seconds','batch_completion_wait_seconds','batch_send_seconds','snapshot_receive_seconds'}
    for key in extras & set(metrics):
        if key=='peak_cpu_memory_bytes': integer(metrics[key],0)
        else: finite_number(metrics[key],0,1e20)
    metric_batch = SimpleNamespace(collected_decisions=collected, used_decisions=used,
        locations=selected_locations(selection))
    _owned_metrics({key: value for key, value in metrics.items() if key not in extras},
        batch=metric_batch, training=recipe, expected_steps=current['optimizer_steps'], historical=True)
    metrics=update['metrics']
    for key,value in learner_context_costs(selection,recipe).items():
        integer(metrics[key],value,value)
    if metrics['parity']!={'status':'not_run'}: raise ContractError('owned omitted parity required')
    for key in ('collection_seconds','update_seconds'): finite_number(update[key],0,1e20)
    files=update['numeric_files']
    if type(files) is not dict or files.get('rollout.json')!=checksum(update['numeric_sha256']):
        raise ContractError('owned numeric file-map mismatch')
    for name,sha in files.items():
        if name not in {'rollout.json', 'rollout.pt'}:
            raise ContractError('owned numeric namespace mismatch')
        checksum(sha)


def _owned_cache_journal(scan: Any, state: Json, records: list[Json], registry: Json) -> None:
    from gf_common.hpo_resident import CACHE_OWNER_KEYS, cache_owner, checked_cache_release
    from gf_training.hpo_source import hpo_binding
    root=scan.root/'cache-references'
    refs=registry['cache_references']
    if type(refs) is not dict: raise ContractError('owned cache reference map required')
    if not root.exists():
        if refs: raise ContractError('owned cache journal missing')
        return
    if root.is_symlink() or not root.is_dir(): raise ContractError('owned cache namespace invalid')
    with os.scandir(root) as entries:
        names=set()
        for entry in entries:
            scan.charge(1024)
            if not entry.is_dir(follow_symlinks=False): raise ContractError('foreign owned cache namespace entry')
            names.add(entry.name)
    if names!=set(refs): raise ContractError('owned cache transaction inventory mismatch')
    for token,row in refs.items():
        if type(token) is not str or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',token) is None:
            raise ContractError('owned cache token invalid')
        closed(row,{'phase','binding','receipt_sha256'})
        binding=closed(row['binding'],{'run_id','token','generation','inference_sha256','generation_sha256',
            'policy_sha256','weights_sha256','snapshot_identity','cache_identity'}|CACHE_OWNER_KEYS)
        number=integer(binding['generation'],0,len(records)-1)
        record=records[number]
        if (binding['run_id']!=state['run_id'] or binding['token']!=token
                or binding['inference_sha256']!=record['inference_sha256']
                or binding['generation_sha256']!=scan.verified_digest(generation_path(scan.root,number))
                or binding['snapshot_identity']!=record['snapshot_identity']):
            raise ContractError('owned historical cache source identity mismatch')
        cache_owner({key:binding[key] for key in CACHE_OWNER_KEYS})
        _,policy=hpo_binding(scan.root,state,record,number)
        policy_sha=digest(asdict(policy))
        weights=digest({key:sha for key,sha in record['artifact_files'].items() if key == 'weights.pt'})
        if (binding['policy_sha256']!=policy_sha or binding['weights_sha256']!=weights
                or binding['cache_identity']!=digest({'recipe':'owned-inference-cache-v1','policy_sha256':policy_sha,
                    'inference_sha256':record['inference_sha256'],'snapshot_identity':record['snapshot_identity']})):
            raise ContractError('owned historical cache binding mismatch')
        phase=row['phase']
        if phase!='release': raise ContractError('cold parent retains unresolved cache custody')
        names={'acquire.intent.json','acquire.receipt.json','release.intent.json','release.receipt.json'}
        scan.inventory(root/token,names)
        for current in ('acquire','release'):
            intent=scan.object(root/token/(current+'.intent.json'))
            receipt=scan.object(root/token/(current+'.receipt.json'))
            require_owned_record_version(intent,'cache'); require_owned_record_version(receipt,'cache')
            closed(intent,{'schema_version','origin','encoder','phase','binding'}|({'evidence'} if current=='release' else set()))
            if intent!=receipt or intent['phase']!=current or intent['binding']!=binding:
                raise ContractError('owned cache transaction completion mismatch')
            if current=='release': checked_cache_release(binding,intent['evidence'])
        if row['receipt_sha256']!=scan.verified_digest(root/token/'release.receipt.json'):
            raise ContractError('owned cache receipt hash mismatch')


def _read_owned_metadata(scan: Any, *, require_complete: bool=False) -> tuple[Json,list[Json],Json]:
    from gf_training.hpo_lineage import (
        _generation,
        hpo_state,
        protected_hpo_files_for_operating,
        reference_journal,
    )
    state=scan.object(scan.root/'run.json')
    hpo_state(state)
    from gf_training.structured_lineage import _artifact_directories
    _artifact_directories(scan.root,state['updates'],scan)
    if state['run_variant'] not in ('hpo-ppo-owned-v1','hpo-ppo-owned-shared-v1'): raise ContractError('owned import requires exact owned Run5')
    if require_complete and state['status']!='complete': raise ContractError('complete owned final-D parent required')
    count=state['updates']
    if type(scan) is _ColdScan:
        scan.directories(scan.root/'artifacts',{f'{number:06}' for number in range(count+1)})
        for namespace in ('collections','numeric'):
            scan.directories(scan.root/namespace,{f'batch-{number:06}' for number in range(count)})
    scan.inventory(scan.root/'generations', {f'{number:06}.json' for number in range(count+1)})
    check_update_inventory(scan.root, count, state, scan)
    latest=closed(scan.object(scan.root/'latest.json'),{'generation','sha256'})
    if latest!={'generation':count,'sha256':state['generation_sha256']}: raise ContractError('owned latest/run mismatch')
    records: list[Json]=[]
    parent=None; pool=[0]
    for number in range(count+1):
        record=scan.object(generation_path(scan.root,number))
        pool=_generation(record,state,number,parent,records[-1] if records else None,pool)
        if number:
            update=read_hpo_update(scan.root, number, state, record['update_sha256'], scan=scan)
            _owned_update_metadata(update,state,records[-1],record)
            for namespace in ('collections','numeric'):
                path=scan.root/namespace/f'batch-{number-1:06}'
                if not path.is_dir() or path.is_symlink(): raise ContractError('owned historical output namespace missing')
            # Preserve numeric namespace/presence without reading old numerics.
            scan.inventory(scan.root/update['numeric'],set(update['numeric_files']))
            scan.inventory(scan.root/update['collection'],{'collection.locator.json'})
            _archive_presence(scan,state,update)
        records.append(record); parent=scan.verified_digest(generation_path(scan.root,number))
    if parent!=state['generation_sha256']: raise ContractError('owned generation chain digest mismatch')
    for key in ('used_decisions','collected_decisions','accepted_decisions','optimizer_steps'):
        if records[-1][key]!=state[key]: raise ContractError('owned run/generation counters differ')
    from gf_training.hpo_source import _initial_schedule, recorded_hpo_plan
    _initial_schedule(state,records)
    for number in range(count):
        plan,_label,after=recorded_hpo_plan(scan.root,state,records,number,scan.deadline)
        update=read_hpo_update(scan.root, number + 1, state, records[number+1]['update_sha256'], scan=scan)
        if (after!=records[number+1]['parent_controls']['schedule_opponent_rng']
                or canonical(update['policy_bindings'])!=canonical({label:asdict(binding) for label,binding in plan.bindings.items()})
                or update['learner_seats']!=plan.linkage['learner_seats']):
            raise ContractError('owned recorded schedule/registry/seats mismatch')
    registry=scan.object(scan.root/'artifact-registry.json')
    require_owned_record_version(registry,'registry')
    shared=state['run_variant']=='hpo-ppo-owned-shared-v1'
    closed(registry,{'schema_version','origin','encoder','generations','evaluation_references','cache_references'} | ({'service_references'} if shared else set()))
    if registry['schema_version']!=(7 if shared else 6):raise ContractError('owned registry mode/version mismatch')
    if shared:
        from gf_training.shared_serving import validate_service_references
        validate_service_references(registry,state,records,scan)
    if set(registry['generations'])!={str(number) for number in range(count+1)}:
        raise ContractError('owned registry generation inventory mismatch')
    _owned_cache_journal(scan,state,records,registry)
    pending=reference_journal(scan,state,records,registry)
    protected=protected_hpo_files_for_operating(state['effective_config']['hpo_spec']['operating'],records,
        {'evaluation_references':registry['evaluation_references'],'cache_references':{}},pending)
    retirement_files=set()
    for number,record in enumerate(records):
        entry=closed(registry['generations'][str(number)],{'files'})['files']
        if set(entry)!=set(record['artifact_files']): raise ContractError('owned retained file-map mismatch')
        retained=set()
        for name,value in entry.items():
            status=_owned_retirement_status(scan,number,name,value,record['artifact_files'][name])
            if status=='deleted': retirement_files.update({f'{number:06}-{name}.intent.json',f'{number:06}-{name}.receipt.json'})
            if status=='retained': retained.add(name)
            elif status!='deleted': raise ContractError('owned uncertain retirement cannot import')
        if not protected[number]<=retained: raise ContractError('owned protected file missing')
        inference_files={name for name in record['artifact_files'] if name=='inference.json' or name == 'weights.pt'}
        if ('resume.json' in retained and not set(record['artifact_files'])<=retained
                or 'inference.json' in retained and not inference_files<=retained):
            raise ContractError('owned retained checkpoint dependency pair incomplete')
        scan.inventory(checkpoint_path(scan.root,number),retained)
    retention=scan.root/'retention'
    if retirement_files or retention.exists() or retention.is_symlink(): scan.inventory(retention,retirement_files)
    _check_archive_presence(scan)
    scan.finalize()
    return state,records,registry


def _close_import_bankset(bankset: ReadonlyRamBankSet) -> None:
    """Retire independent backing owners even if another has an export/uncertainty."""
    failures=[]
    for bank in bankset.banks:
        try: bank.close()
        except BaseException as error: failures.append(error)  # noqa: BLE001 - all original bank owners must be attempted
    if failures:
        first=failures[0]
        for other in failures[1:]: first.add_note('additional imported backing retirement: '+str(other))
        raise first


class _ColdSnapshot:
    """Inference-only pool owner or current pair from an actual validated import."""
    def __init__(self, token: object, importer: OwnedColdImport, record: Json, inference: Any,
                 resume: Any, control: Any) -> None:
        if token is not _TOKEN: raise ContractError('actual cold import required')
        self._importer=importer
        self.inference,self.resume,self._control=inference,resume,control
        self.generation,self.identity=record['generation'],record['snapshot_identity']
        self.optimizer_steps=record['optimizer_steps']
        self._closed=False; self._actor_capability: Any=None; self._process: Any=None

    def __reduce__(self) -> Any: raise TypeError('cold snapshot ownership cannot be copied')

    def require_process(self, process: Any) -> None:
        if self._closed or self._process is not process or self._importer.snapshots.get(self.generation) is not self:
            raise ContractError('cold pool owner differs from actual import/process')
        self._importer.require(allow_consumed=True)

    @property
    def files(self) -> Json: return dict(self._control.value['files'])
    @property
    def inference_manifest(self) -> Json: return clone(self._control.value['inference_manifest'])
    @property
    def actor_metadata(self) -> Json: return clone(self._control.value['actor_metadata'])
    @property
    def actor_capability(self) -> Any:
        from gf_common.hpo_actor_snapshot import _issue_actor_snapshot
        if self._actor_capability is None:
            self._actor_capability=_issue_actor_snapshot(self,inference=self.inference,metadata=self.actor_metadata,
                check_origin=_check_cold_origin,budget=self._importer.budget)
        self._actor_capability.require()
        return self._actor_capability

    def close(self) -> None:
        if self._closed: return
        if self._actor_capability is not None and self._actor_capability._state.bindings:
            raise BufferError('cold actor bindings remain live')
        failures=[]
        for owner in (self.inference,self.resume,self._control):
            if owner is None: continue
            try:
                if type(owner) is ReadonlyRamBankSet: _close_import_bankset(owner)
                else: owner.close()
            except BaseException as error: failures.append(error)  # noqa: BLE001 - every other actual storage owner must retire
        if failures:
            first=failures[0]
            for other in failures[1:]: first.add_note('additional cold snapshot retirement: '+str(other))
            raise first
        if self._actor_capability is not None: self._actor_capability._retire_origin(self)
        self._closed=True


def _check_cold_origin(owner: _ColdSnapshot) -> None:
    if type(owner) is not _ColdSnapshot or owner._closed: raise ContractError('retired cold inference owner')
    owner._importer.require(allow_consumed=True)
    if owner._importer.snapshots.get(owner.generation) is not owner: raise ContractError('cold owner not actually imported')


class OwnedColdImport:
    def __init__(self, ownership: Any, *, budget: Any, parent_budget: ArtifactPhaseAdmission,
                 deadline: float, require_complete: bool=False) -> None:
        self.ownership=require_hpo_run_owner(ownership.directory,ownership)
        if parent_budget.source is not budget: raise ContractError('cold import requires SAME Source account')
        self.budget,self.parent_budget=budget,parent_budget
        self.scan=_ColdScan(ownership,parent_budget,deadline)
        self.snapshots: dict[int,Any]={}
        self._partial_banks: list[ReadonlyRamBankSet]=[]
        self._partial_controls: list[Any]=[]
        self._decodes: list[_DecodeReceipt]=[]
        self._failed=False
        self._closed=False; self._consumed=False
        self._process=None
        try:
            self.state,self.records,self.registry=_read_owned_metadata(self.scan,require_complete=require_complete)
            self._for_resume=not require_complete
            scheduled = self.state['effective_config']['hpo_spec']['operating'].get(
                'checkpoint_evaluation', {}).get('updates', ())
            if self._for_resume and (self.state['status']!='paused' or (
                    self.state['updates'] == 0 and 0 not in scheduled)):
                raise ContractError('cold restore requires an explicitly paused committed owned parent')
        except BaseException as error:
            self._abort(error)
            raise

    def __reduce__(self) -> Any: raise TypeError('cold import cannot be persisted')

    def require(self, *, allow_consumed: bool=False) -> None:
        require_hpo_run_owner(self.ownership.directory,self.ownership)
        if self._closed or self._failed or self._consumed and not allow_consumed: raise ContractError('cold import retired or consumed')

    def _abort(self, error: BaseException) -> None:
        self._failed=True
        try: self.close()
        except BaseException as cleanup:  # noqa: BLE001 - original validation/I/O failure survives every cleanup failure
            vars(error)['cleanup_owner']=self
            vars(error)['_hpo_owned_import_cleanup_owner']=self
            error.add_note('owned import retirement remains owned: '+str(cleanup))

    def _scope_exit(self, _kind: Any, error: BaseException | None, _traceback: Any) -> bool:
        """Actual cleanup exit; never suppress/replace an existing primary."""
        if error is None:
            self.close()  # Clean return cannot hide incomplete retirement.
        elif not self._closed:
            self._failed=True
            if (getattr(error,'cleanup_owner',None) is self
                    or getattr(error,'_hpo_owned_import_cleanup_owner',None) is self):
                vars(error)['_hpo_owned_import_cleanup_owner']=self
            else:
                self._abort(error)
        return False

    def _decode_bank(self, directory: Path, bundle: Json, *, model: Any, maximum: int) -> ReadonlyRamBankSet:
        return _decode_banks_data(directory,bundle,model=model,maximum=maximum,budget=self.budget,
            scan=self.scan,partial_banks=self._partial_banks,decodes=self._decodes)

    def load(self, *, model: Any, binding: Any, actions: Any, rules: Any, final_only: bool=False) -> None:
        self.require()
        if self.snapshots: raise ContractError('cold arrays already imported')
        from gf_models.structured_sealed import validate_game_inference_metadata_v4
        from gf_training.hpo_owned_worker import _Control
        numbers={self.state['updates']}
        if not final_only: numbers.update(self.records[-1]['parent_controls']['snapshot_pool'])
        try:
            for number in sorted(numbers):
                record=self.records[number]; directory=checkpoint_path(self.scan.root,number)
                manifest=self.scan.object(directory/'inference.json',record['inference_sha256'])
                validate_game_inference_metadata_v4(manifest,actions=actions,rules=rules)
                full=number==self.state['updates'] and not final_only
                resume_manifest=self.scan.object(directory/'resume.json',record['resume_sha256']) if full else None
                inference_files={'inference.json':record['inference_sha256'],**payload_files(manifest['weights'], 'weights')}
                original_inference={name:sha for name,sha in record['artifact_files'].items() if name=='inference.json' or name == 'weights.pt'}
                if inference_files!=original_inference:
                    raise ContractError('cold inference bundle differs from committed original file map')
                if full:
                    assert resume_manifest is not None
                    if (resume_manifest.get('inference_digest')!=record['inference_sha256']
                            or resume_manifest.get('optimizer_steps')!=record['optimizer_steps']
                            or {**inference_files,'resume.json':record['resume_sha256'],**payload_files(resume_manifest['state'], 'resume')}!=record['artifact_files']):
                        raise ContractError('cold resume bundle differs from committed pair/file map')
                banks: list[ReadonlyRamBankSet]=[]
                maximum = min(MAX_BANK_BYTES, self.state['effective_config']['hpo_spec']['operating']['save_budget_bytes'])
                banks.append(self._decode_bank(directory, manifest['weights'], model=model, maximum=maximum))
                if full:
                    assert resume_manifest is not None
                    banks.append(_transfer_resume_pt(directory, resume_manifest['state'],
                        maximum=maximum - banks[0].admitted_bytes, budget=self.budget, scan=self.scan))
                    self._partial_banks.append(banks[-1])
                metadata={'protocol_version':9,'command':'SYNC_OWNED','generation':number,'snapshot_identity':record['snapshot_identity'],
                    'inference_digest':record['inference_sha256'],'inference':{key:value for key,value in manifest.items() if key!='weights'},
                    'arrays':[asdict(descriptor) for bank in banks[0].banks for descriptor in bank.descriptors]}
                from gf_models.hpo_owned_inference import _validate_owned_inference
                _validate_owned_inference(banks[0],metadata,model=model,binding=binding,actions=actions,rules=rules)
                value={'actor_metadata':metadata,'inference_manifest':manifest,'files':record['artifact_files'],
                    'generation':number,'snapshot_identity':record['snapshot_identity'],'optimizer_steps':record['optimizer_steps'],
                    'resume_manifest':resume_manifest}
                control=_Control(value,self.parent_budget.reserve(32*json_bound(value)+65536),32*json_bound(value)+65536)
                self._partial_controls.append(control)
                self.snapshots[number]=_ColdSnapshot(_TOKEN,self,record,banks[0],banks[1] if full else None,control)
                for bankset in banks: self._partial_banks.remove(bankset)
                self._partial_controls.remove(control)
            self.scan.finalize()
        except BaseException as error:
            self._abort(error)
            raise

    def close(self) -> None:
        if self._closed: return
        failures=[]
        for number,snapshot in tuple(self.snapshots.items()):
            try: snapshot.close()
            except BaseException as error: failures.append(error)  # noqa: BLE001 - drain all exact independent owners
            else: del self.snapshots[number]
        for collection in (self._partial_banks,self._partial_controls):
            for owner in tuple(collection):
                try:
                    if type(owner) is ReadonlyRamBankSet: _close_import_bankset(owner)
                    else: owner.close()
                except BaseException as error: failures.append(error)  # noqa: BLE001 - known view or uncertainty stays tracked
                else: collection.remove(owner)
        for receipt in tuple(self._decodes):
            if receipt.closed: self._decodes.remove(receipt)
            elif receipt.error is not None: failures.append(receipt.error)
            else: failures.append(BufferError('actual decode buffers/traceback still retain admission'))
        if failures:
            first=failures[0]
            vars(first)['cleanup_owner']=self
            for other in failures[1:]: first.add_note('additional import retirement: '+str(other))
            raise first
        self.scan.close()
        self._closed=True


def import_owned_final_policy(directory: Path, *, deadline: float, max_owned_bytes: int,
                              parent_budget_bytes: int, budget: Any=None, parent_budget: Any=None) -> Any:
    """New external final-policy owner; no historical samples or execution grant."""
    from gf_common.card_instance_rules import card_instance_rules
    from gf_common.group_pack import StorageSettings
    from gf_models.structured_config import InferenceBindingV2
    from gf_training.group_pack_resources import StorageBudget
    from gf_training.hpo_lineage import hpo_state
    from gf_training.hpo_owned_completion import _detach_external_policy
    from gf_training.lineage import run_lock
    if budget is None:
        budget=StorageBudget(StorageSettings(budget_bytes=max_owned_bytes),deadline)
    if budget.limit!=max_owned_bytes: raise ContractError('external final import Source limit mismatch')
    phase=ArtifactPhaseAdmission(budget,parent_budget_bytes) if parent_budget is None else parent_budget
    if type(phase) is not ArtifactPhaseAdmission or phase.source is not budget or phase.limit!=parent_budget_bytes:
        raise ContractError('external final import requires SAME Source/parent phase')
    with run_lock(directory) as ownership:
        imported=OwnedColdImport(ownership,budget=budget,parent_budget=phase,deadline=deadline,require_complete=True)
        candidate=None
        try:
            actions,model,_=hpo_state(imported.state)
            imported.load(model=model,binding=InferenceBindingV2(**imported.state['execution']['inference']['binding']),
                actions=actions,rules=card_instance_rules(),final_only=True)
            candidate=_detach_external_policy(imported)
            imported._scope_exit(None,None,None)
            return candidate
        except BaseException as error:
            if candidate is not None:
                try: candidate.close()
                except BaseException as cleanup:  # noqa: BLE001 - detached owner is independent of importer cleanup
                    vars(error)['hpo_final_policy_cleanup_owner']=candidate
                    error.add_note('detached final policy remains owned: '+str(cleanup))
            imported._scope_exit(type(error),error,error.__traceback__)
            raise


def audit_owned_artifacts(scan: Any, state: Json, records: list[Json], registry: Json) -> None:
    """Explicit offline structural audit of all retained checkpoints, no grant."""
    from gf_common.card_instance_rules import card_instance_rules
    from gf_models.structured_artifacts import adam_recipe
    from gf_models.structured_sealed import (
        inspect_retained_game_artifact_v4,
        inspect_retained_game_inference_v4,
    )
    from gf_training.hpo_config import hpo_training_config
    from gf_training.hpo_lineage import hpo_state
    actions,model,_=hpo_state(state)
    recipe=hpo_training_config(state['effective_config']['hpo_spec']['training_recipe'])
    optimizer=adam_recipe(recipe.adam_learning_rate,recipe.adam_beta1,recipe.adam_beta2,recipe.adam_epsilon)
    for number,record in enumerate(records):
        retained={name for name,row in registry['generations'][str(number)]['files'].items() if row['status']=='retained'}
        directory=checkpoint_path(scan.root,number)
        if 'resume.json' in retained:
            artifact=inspect_retained_game_artifact_v4(directory,expected_inference_digest=record['inference_sha256'],
                actions=actions,rules=card_instance_rules(),training_recipe=asdict(recipe),optimizer_recipe=optimizer,scan=scan,_decode=True)
            resume=artifact.resume
            if (resume is None or resume['resume_identity']!=state['resume_identity'] or resume['optimizer_steps']!=record['optimizer_steps']
                    or canonical(resume['model'])!=canonical(asdict(model)) or resume['binding']!=state['execution']['learner']['binding']):
                raise ContractError('owned external checkpoint resume mismatch')
        elif 'inference.json' in retained:
            artifact=inspect_retained_game_inference_v4(directory,expected_inference_digest=record['inference_sha256'],actions=actions,rules=card_instance_rules(),scan=scan)
        else: continue
        if artifact.files!={name:record['artifact_files'][name] for name in retained}:
            raise ContractError('owned external retained artifact map mismatch')


class _AuditExternalCharge:
    """One private parent-account charge, including observed failed effects."""
    def __init__(self, budget: Any, deadline: float) -> None:
        self.budget,self.deadline=budget,deadline
        self.amount=0
        self.closed=self.failed=self.uncertain=False

    def grow(self, size: int) -> None:
        if self.closed or self.failed:raise ContractError('external audit admission already retired or failed')
        with self.budget._condition:
            before=self.budget.used
            try:self.budget.acquire(size,self.deadline)
            except BaseException:  # Preserve the original admission and retain any actual effect.
                self.failed=True
                raise
            finally:
                if self.budget.used==before+size:self.amount+=size
                elif self.budget.used!=before:self.uncertain=True

    def close(self) -> None:
        if self.closed:return
        if self.uncertain:raise ContractError('external audit charge effect remains uncertain')
        with self.budget._condition:
            if self.amount:
                amount,before=self.amount,self.budget.used
                try:self.budget.release(amount)
                finally:
                    if self.budget.used==before-amount:self.amount=0
                    elif self.budget.used!=before:self.uncertain=True
            if self.uncertain:raise ContractError('external audit refund remains uncertain')
            self.closed=True


class _ExternalAuditCapacity:
    """Fresh scan's original-capacity loan and separately retained numeric peaks."""
    def __init__(self, scan: Any, external: int, original: int) -> None:
        from gf_training.group_pack_resources import ByteBudget
        self.scan,self.limit,self.deadline=scan,external,scan.deadline
        self.original_limit=min(external,original)
        self.nested=external>original
        self.pool: Any=None
        self.account: Any=None
        self.loan: _AuditExternalCharge | None=None
        self.retirements: list[Any]=[]
        self.closed=False
        if self.nested:
            self.account=ByteBudget(external,name='external-owned-audit',phase='originals-plus-numeric')
            self.loan=_AuditExternalCharge(self.account,self.deadline)

    def reserve_originals(self, scan: Any) -> None:
        if scan is not self.scan or not scan._owns_packed_pool or scan._packed_borrows:
            raise ContractError('external audit cannot own borrowed original capacity')
        if self.loan is not None and not self.loan.amount:
            try:self.loan.grow(self.original_limit)
            except BaseException as error:
                vars(error)['cleanup_owner']=scan
                raise

    def require_pool(self, scan: Any, pool: Any) -> None:
        if (scan is not self.scan or not scan._owns_packed_pool or scan._packed_borrows
                or self.pool is not pool or scan._packed_pool is not pool):
            raise ContractError('external audit requires its SAME independently owned pool')

    def retry_retirements(self) -> None:
        for retirement in self.retirements:
            if retirement.last_use_observed and not retirement.retired:retirement.last_use()
            retirement.require_retired()

    def close_after_scan(self, scan: Any) -> None:
        if scan is not self.scan:raise ContractError('foreign external audit capacity owner')
        self.retry_retirements()
        if self.loan is not None and self.pool is not None and (not self.pool.closed or self.pool.budget.used):
            raise ContractError('original audit pool/control capacity has not positively retired')
        if self.loan is not None:self.loan.close()
        self.closed=True


def _prepare_external_audit(scan: Any, state: Json, model: Any) -> _ExternalAuditCapacity | None:
    owner=getattr(scan,'_owned_audit_capacity',None)
    if owner is not None:return owner
    # Existing/borrowed custody remains flat; it must never receive our loan.
    if scan._packed_pool is not None or not scan._owns_packed_pool or scan._packed_borrows:return None
    config=state['effective_config']
    external=min(scan.limit,model.resources.max_owned_bytes)
    original=min(config['preprocessing']['memory_budget_mib'],config['storage']['budget_mib'])*1024**2
    owner=_ExternalAuditCapacity.__new__(_ExternalAuditCapacity)
    scan._owned_audit_capacity=owner  # Reachable before parent-account/admission effects.
    _ExternalAuditCapacity.__init__(owner,scan,external,original)
    return owner


class _AuditNumericPeak:
    """Offline reader callback is an absolute live peak, not additive demand."""
    def __init__(self, original: Any, *, capacity: _ExternalAuditCapacity | None=None) -> None:
        self.original=original
        self.peak=0
        self.capacity=capacity if capacity is not None and capacity.nested else None
        self.retirement: Any=None
        self.charge=(_AuditExternalCharge(self.capacity.account,self.capacity.deadline)
            if self.capacity is not None else None)

    def __call__(self, size: int) -> None:
        integer(size,0)
        delta=max(0,size-self.peak)
        if delta:
            if self.charge is not None:
                if self.retirement is None:raise ContractError('numeric audit lacks its actual cohort retirement owner')
                self.charge.grow(delta)
            else:self.original.charge(delta)
            self.peak=size  # Only actual successful admission advances the peak.
        else: self.original.check()

    def close(self) -> None:
        if self.charge is not None:self.charge.close()


class _AuditCohortRetirement:
    """Actual existing pool close hold, independent of decoded result objects."""
    def __init__(self, original: Any) -> None:
        self.original=original
        self.retired=False
        self.last_use_observed=False
        self.error: BaseException | None=None
        self.hold: Any=None
        self.numeric: list[_AuditNumericPeak]=[]
        try: self.hold=original.pool.hold_close(self)
        except BaseException as error:
            for hold in tuple(original.pool._close_holds):
                if hold.owner is self:
                    self.hold=hold
                    try: hold.retire(self)
                    except BaseException as cleanup:  # noqa: BLE001 - exact actual close-hold remains reachable
                        self.error=cleanup
                        vars(error)['hpo_owned_audit_retirement']=self
                        error.add_note('audit close hold remains owned: '+str(cleanup))
                    else: self.hold=None; self.retired=True
            raise

    def add_numeric(self, peak: _AuditNumericPeak) -> None:
        if peak.retirement is not None:raise ContractError('numeric audit retirement already attached')
        self.numeric.append(peak)
        peak.retirement=self
        if peak.capacity is not None and self not in peak.capacity.retirements:
            peak.capacity.retirements.append(self)

    def last_use(self) -> None:
        self.last_use_observed=True
        try:
            if self.hold is not None:
                self.hold.retire(self)
                self.hold=None
            for peak in self.numeric:peak.close()
        except BaseException as error:  # noqa: BLE001 - actual finalizer cannot invent successful retirement
            self.error=error
        else:self.error=None;self.retired=True

    def require_retired(self) -> None:
        if self.error is not None: raise self.error
        if not self.retired: raise BufferError('offline audit decoded aliases/traceback still retain originals')


def _audit_last_use(retirement: _AuditCohortRetirement) -> None:
    retirement.last_use()


def _audit_keep_anchor(anchor: Any) -> None:
    pass


class _AuditCohortAnchor:
    """Only this cohort's decoded records/tokens/arrays and stack retain the hold."""
    def __init__(self, retirement: _AuditCohortRetirement) -> None:
        self._ids: set[int]=set()
        self.retirement=retirement
        weakref.finalize(self,_audit_last_use,retirement)

    def bind(self, value: Any) -> None:
        if value is None or id(value) in self._ids: return
        self._ids.add(id(value))
        weakref.finalize(value,_audit_keep_anchor,self)

    def record(self, record: Any) -> None:
        # Bind decoded objects, never shared contract/model/config singletons.
        self.bind(record); self.bind(record.bank)
        for group in (record.frames,record.tables,record.selections):
            for value in group: self.bind(value)

    def collection(self, collection: Any) -> None:
        self.bind(collection)
        for episode in collection.episodes:
            self.bind(episode); self.record(episode.records)

    def rollout(self, rollout: Any) -> None:
        self.bind(rollout)
        for episode in rollout.episodes:
            self.bind(episode); self.record(episode.records)
            for group in (episode.frames,episode.tables):
                for value in group: self.bind(value)
            self.bind(episode.advantage); self.bind(episode.target)


def _audit_owned_cohort(scan: Any, state: Json, records: list[Json], number: int, original: Any,
                        plan: Any, label: str, model: Any, recipe: Any, actions: Any,
                        anchor: _AuditCohortAnchor) -> tuple[int,int]:
    """No decoded cohort/loop alias is exported: only scalar audit counts return."""
    from gf_common.card_instance_collection import hpo_batch_role
    from gf_common.card_instance_rules import card_instance_rules
    from gf_training.card_instance_source import _check_collection_parent
    from gf_training.hpo_rollout import read_hpo_rollout
    from gf_training.structured_source import _inspect_component_collection
    collection=_inspect_component_collection(original,actions,'train',_game=True,_game_role=hpo_batch_role(recipe.collection_games))
    anchor.collection(collection)
    manifest=collection.manifest
    _check_collection_parent(manifest,state,plan)
    update=read_hpo_update(scan.root, number + 1, state, records[number+1]['update_sha256'], scan=scan)
    if original.files['manifest.json']['sha256']!=update['collection_manifest_sha256']:
        raise ContractError('owned archive manifest differs from saved update')
    selected=tuple(row.records for row in collection.episodes if plan.linkage['learner_seats'][row.episode_id]==row.viewer)
    counts=[len(record.frames) for record in selected]
    if len(selected)!=recipe.collection_games or counts!=update['source_proof']['selection']['episode_counts']:
        raise ContractError('owned complete original learner population differs')
    # This external reconstruction owns originals and scan state; the recorded
    # live RAM-bank receiver allowance describes a different operation.
    capacity=getattr(scan,'_owned_audit_capacity',None)
    if capacity is not None and capacity.nested:
        capacity.require_pool(scan,original.pool)
        with capacity.account._condition:
            audit_limit=capacity.limit
            extra=capacity.account.used  # Full original loan includes all child/control growth.
            available=audit_limit-extra
        peak=_AuditNumericPeak(original,capacity=capacity)
        anchor.retirement.add_numeric(peak)  # Before manifest parsing or any numerical admission.
    else:
        budget=original.pool.budget
        with budget._condition:
            audit_limit=min(scan.limit,model.resources.max_owned_bytes)
            extra=scan.retained+original.used
            available=min(audit_limit-extra,budget.limit-budget.used)
        peak=_AuditNumericPeak(original)
    if available<=0:
        raise ContractError('external numeric audit has no remaining caller capacity')
    rollout=read_hpo_rollout(scan.root/update['numeric'],update['numeric_sha256'],model,recipe,
        actions=actions,rules=card_instance_rules(),expected_selection=update['source_proof']['selection'],
        expected_records=selected,expected_snapshot_identity=records[number]['snapshot_identity'],
        numeric_budget_bytes=available,
        max_owned_bytes=audit_limit,extra_owned_bytes=extra,check=original.check,
        reserve=peak)
    anchor.rollout(rollout)
    rollout.require_learning()
    if rollout.policy_version!=label: raise ContractError('owned numeric original learner identity differs')
    original.finalize()
    return len(selected),len(rollout)


def audit_owned_samples(scan: Any, state: Json, records: list[Json], *, deadline: float) -> Json:
    """Full external journals/Replay/numeric audit, NEVER a Source/live producer."""
    from gf_training.hpo_config import hpo_training_config
    from gf_training.hpo_lineage import hpo_state
    from gf_training.hpo_source import recorded_hpo_plan
    actions,model,_=hpo_state(state)
    recipe=hpo_training_config(state['effective_config']['hpo_spec']['training_recipe'])
    scan.configure_packed(state)
    _prepare_external_audit(scan,state,model)
    games=decisions=0
    for number in range(state['updates']):
        plan,label,_=recorded_hpo_plan(scan.root,state,records,number,deadline)
        original=scan.packed_owner(plan.output)
        # The SAME concrete pool already funds identical retained scan controls.
        scan.admit_pool_controls()
        retirement=_AuditCohortRetirement(original)
        anchor=_AuditCohortAnchor(retirement)
        try:
            cohort_games,cohort_decisions=_audit_owned_cohort(scan,state,records,number,original,
                plan,label,model,recipe,actions,anchor)
            del anchor  # Helper frames and every decoded record/token/array must be gone FIRST.
            retirement.require_retired()
            original.retire_decoded()  # Preserve exported-control/physical custody floors.
        except BaseException as error:
            vars(error)['cleanup_owner']=scan
            vars(error)['hpo_owned_audit_retirement']=retirement
            raise
        games+=cohort_games; decisions+=cohort_decisions
    scan.finalize()
    return {'schema_version':1,'kind':'hpo-owned-external-sample-audit','origin':'producer-owned-v1',
        'encoder':'canonical-python','qualified':False,'parent_qualification':'not_performed',
        'games':games,'used_decisions':decisions,'generation_sha256':state['generation_sha256']}
