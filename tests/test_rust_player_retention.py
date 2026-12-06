"""Artifact policy/data checks; records never confer live deletion authority."""
from copy import deepcopy

import pytest

from gf_common.domain import ContractError


def records(count):
    return {g: {'generation': g, 'used_decisions': g * 100,
        'artifact_files': {n: 'a' * 64 for n in ('inference.json', 'weights.pt', 'resume.json', 'resume.pt')},
        'parent_controls': {'snapshot_pool': [0, count - 1]}} for g in range(count)}


def test_ordinary_predecessor_policy_uses_declared_shards_and_active_references():
    from gf_training.rust_player_retention import protected_files
    rows = records(13)
    registry = {'evaluation_references': {}, 'service_references': {}}
    keep = protected_files(rows, registry, generation=12)
    assert keep[11] == {'inference.json'}
    assert keep[10] == set(rows[10]['artifact_files'])
    assert keep[0] == set(rows[0]['artifact_files'])
    registry['service_references']['live'] = {'status': 'published', 'binding': {'generation': 11}}
    assert protected_files(rows, registry, generation=12)[11] == set(rows[11]['artifact_files'])
    registry['service_references']['live']['status'] = 'released'
    assert protected_files(rows, registry, generation=12)[11] == {'inference.json'}


def test_hpo_policy_is_exact_existing_pure_recipe_with_truthful_references():
    from gf_training.hpo_lineage import protected_hpo_files_for_operating
    from gf_training.rust_player_retention import protected_files
    rows = records(13)
    operating = {'resume_latest': 2, 'inference_latest': 3, 'inference_periodic_decisions': 400}
    registry = {'evaluation_references': {'eval': {'generation': 3}},
        'service_references': {'cache': {'status': 'published', 'binding': {'generation': 5}},
            'old': {'status': 'released', 'binding': {'generation': 6}}}}
    expected = protected_hpo_files_for_operating(operating, list(rows.values()),
        {'evaluation_references': registry['evaluation_references'], 'cache_references': {'cache': {'generation': 5}}}, [{'generation': 7}])
    assert protected_files(rows, registry, generation=12, operating=operating, pending=[7]) == expected


def intent():
    return {'schema_version': 1, 'kind': 'rust-player-artifact-retirement-intent-v1',
        'run_id': 'run', 'operation_id': '1' * 32, 'invocation_id': '2' * 32, 'retirement_id': '3' * 32,
        'generation': 4, 'file': 'weights.pt', 'sha256': 'a' * 64,
        'original_identity': [1, 2, 3, 4, 5], 'staging_basename': '.prune-' + '3' * 32,
        'parent_identity': [1, 6], 'source_directory_identity': [1, 7], 'stage_directory_identity': [1, 8],
        'runtime_binding_sha256': 'b' * 64}


@pytest.mark.parametrize('field,value', [('generation', True), ('file', '../raw'), ('original_identity', [1, 2, True, 4, 5]),
    ('parent_identity', [1, -1]), ('staging_basename', '.prune-foreign'), ('sha256', 'A' * 64), ('extra', None)])
def test_strict_retirement_intent_rejects_untrusted_fields(field, value):
    from gf_training.rust_player_retention import validate_retirement_record
    row = intent()
    assert validate_retirement_record(row, receipt=False) is row
    bad = deepcopy(row)
    bad[field] = value
    with pytest.raises(ContractError):
        validate_retirement_record(bad, receipt=False)


def test_json_or_equal_field_owner_cannot_authorize_retirement(tmp_path):
    from gf_training.rust_player_retention import RustArtifactRetirement
    with pytest.raises(ContractError, match='actual'):
        RustArtifactRetirement(intent(), 4, 'weights.pt', {}, 1.)


@pytest.mark.parametrize('changed', ['sha256', 'operation_id', 'invocation_id', 'file', 'original_identity', 'intent_sha256'])
def test_receipt_must_bind_same_exact_immutable_intent(changed):
    from gf_training.rust_player_retention import validate_retirement_pair
    row = intent()
    receipt = {key: value for key, value in row.items() if key not in ('staging_basename',
        'parent_identity', 'source_directory_identity', 'stage_directory_identity')}
    receipt.update(kind='rust-player-artifact-retirement-receipt-v1', intent_sha256='c' * 64, completed_unix=1.)
    validate_retirement_pair(row, receipt, intent_sha256='c' * 64)
    receipt[changed] = [1, 2, 4, 4, 5] if changed == 'original_identity' else ('0' * 64 if changed.endswith('sha256') else 'different')
    with pytest.raises(ContractError):
        validate_retirement_pair(row, receipt, intent_sha256='c' * 64)


def run_retention_control(control, ownership):
    """Genuine CPU admission/lock/registry, synthetic artifact DATA only.

    Never calls collection, local.update/save, Prepared or any Source/Parent issuer.
    Each fault gets its own supervisor/parent; a failed parent is never reset.
    """
    import hashlib
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import patch

    from gf_cli.config import load_rust_player_effective
    from gf_common.card_instance_rules import card_instance_rules
    from gf_common.domain import digest
    from gf_common.rust_player import deadline_seconds
    from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
    from gf_models.rust_player import RustPlayerInference
    from gf_training.group_pack_pool import PackedArtifactPool
    from gf_training.group_pack_resources import CleanupError
    from gf_training.hpo_owned_lineage import OwnedControlWriter
    from gf_training.rust_player_learning import LocalGameLearner
    from gf_training.rust_player_lineage import record_fields
    from gf_training.rust_player_registry import RustRunRegistry
    from gf_training.rust_player_retention import RustArtifactRetirement, validate_retirement_pair

    case = os.environ.get('GFB_RETENTION_CONTROL_CASE', 'success')
    assert case in {'success', 'replacement', 'intent-write', 'after-intent', 'rename', 'unlink',
        'source-fsync', 'stage-fsync', 'root-fsync', 'root-fsync-after-rmdir', 'close', 'receipt-write',
        'sha', 'stage-notempty', 'stage-replacement', 'close-before-release'}
    loaded = load_rust_player_effective(Path(control.operation['config_path']), expected_sha256=control.operation['config_sha256'])
    bound = json.loads((control.root / 'component-runtime.json').read_bytes())
    assert digest(bound) == control.operation['runtime_binding_sha256']
    admission = control.admit({'managed_ram_bytes': 24 * 1024**3, 'managed_cuda_bytes': 0,
        'source_workspace_bytes': 2 * 1024**3, 'storage_bytes': 1024**3,
        'game_concurrency': 1, 'player_worker_threads': 1, 'max_batch_size': 1}, bound['producer'])
    actual = admission.observation
    deadline = deadline_seconds(control.operation['deadlines']['execution_bits'])
    pool = PackedArtifactPool(max_owned_bytes=2 * 1024**3, deadline=deadline)
    writer = OwnedControlWriter(ownership, budget=pool.budget, limit=64 * 1024**2)
    local = LocalGameLearner(loaded.config.model.architecture(layout=layout), 17, loaded.config.model.inference,
        'c' * 64, actions=loaded.config.actions, rules=card_instance_rules(), admission=admission)
    service = RustPlayerInference(device='cpu', cache_entries=1, cache_weight_bytes=2 * 1024**3)
    state = {'run_id': actual['run_id'], 'updates': 12, 'config_sha256': loaded.sha256, 'effective_config': loaded.effective,
        'identity': {'player_runtime': bound}, 'runtime_binding_sha256': digest(bound)}
    registry = RustRunRegistry(ownership, state, config=loaded.config, admission=admission,
        pool=pool, writer=writer, local=local, service=service)
    files = ('inference.json', 'weights.pt', 'resume.json', 'resume.pt')
    for generation in range(13):
        directory = ownership.directory / 'artifacts' / f'{generation:06}'
        directory.mkdir(parents=True)
        artifact_files = {}
        for name in files:
            payload = f'data-only-{generation}-{name}'.encode()
            (directory / name).write_bytes(payload)
            artifact_files[name] = hashlib.sha256(payload).hexdigest()
        row = dict.fromkeys(record_fields('generation'))
        row.update(schema_version=4, run_id=actual['run_id'], generation=generation,
            artifact_files=artifact_files, inference_sha256=artifact_files['inference.json'],
            resume_sha256=artifact_files['resume.json'], snapshot_identity=digest(artifact_files),
            parent_controls={'snapshot_pool': [0, 12]}, runtime_binding_sha256=digest(bound))
        registry.records[generation] = row
        registry.registry['generations'][str(generation)] = {'inference_sha256': row['inference_sha256'],
            'snapshot_identity': row['snapshot_identity'], 'files': {name: {'sha256': sha, 'status': 'retained',
                'deletion_intent': None, 'deletion_receipt': None} for name, sha in artifact_files.items()}}
    registry.writer.write(ownership.directory / 'artifact-registry.json', registry.registry, deadline=deadline)
    # Competitor must not acquire the actual parent's original flock.
    result = subprocess.run([sys.executable, '-c',
        'import fcntl,sys; f=open(sys.argv[1],"r+b");\ntry: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)\nexcept BlockingIOError: sys.exit(3)\nsys.exit(0)',
        str(ownership.directory / '.lock')], check=False, capture_output=True, timeout=5)
    assert result.returncode == 3, result.stderr
    assert local.learner.steps == 0
    target_name = 'weights.pt'
    row = registry.registry['generations']['11']['files'][target_name]
    owner = RustArtifactRetirement(registry, 11, target_name, row, deadline)
    target = ownership.directory / 'artifacts' / '000011' / target_name
    if case == 'sha':
        target.write_bytes(b'changed artifact content')
    events = []
    actual_write, actual_rename, actual_unlink, actual_fsync = writer.write, os.rename, os.unlink, os.fsync
    root_syncs = 0
    injected = False

    def write(path, value, **kwargs):
        nonlocal injected
        name = path.name
        events.append('write:' + name)
        if name == 'receipt.json':
            assert owner.closed and not owner.fds
            assert not target.exists() and not (target.parent.parent / owner.staging).exists()
        if not injected and ((case == 'intent-write' and name == 'intent.json')
                or (case == 'after-intent' and name == 'artifact-registry.json')
                or (case == 'receipt-write' and name == 'receipt.json')):
            injected = True
            raise OSError('injected ' + case)
        if case == 'replacement' and name == 'intent.json':
            target.rename(target.with_suffix('.old'))
            target.write_bytes(b'foreign replacement')
        checksum = actual_write(path, value, **kwargs)
        if case == 'stage-replacement' and name == 'intent.json':
            stage = target.parent.parent / owner.staging
            stage.rename(stage.with_name(stage.name + '-original'))
            stage.mkdir()
        return checksum

    def rename(*args, **kwargs):
        nonlocal injected
        if kwargs.get('src_dir_fd') == owner.fds.get('source', SimpleNamespace(fd=-1)).fd:
            events.append('rename')
            if case == 'rename':
                injected = True
                raise OSError('injected rename')
        return actual_rename(*args, **kwargs)

    def unlink(*args, **kwargs):
        nonlocal injected
        if kwargs.get('dir_fd') == owner.fds.get('stage', SimpleNamespace(fd=-1)).fd:
            events.append('unlink')
            if case == 'unlink':
                injected = True
                raise OSError('injected unlink')
        return actual_unlink(*args, **kwargs)

    def fsync(fd):
        nonlocal root_syncs, injected
        role = next((name for name, held in owner.fds.items() if held.fd == fd), None)
        if role:
            events.append('fsync:' + role)
            if case == 'stage-notempty' and role == 'stage' and owner.phase == 'unlinked':
                foreign = os.open('foreign', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd)
                os.close(foreign)
            if role == 'parent':
                root_syncs += 1
            if not injected and owner.phase in ('unlinked', 'removed') and (case == role + '-fsync' or case == 'root-fsync' and role == 'parent'
                    or case == 'root-fsync-after-rmdir' and role == 'parent' and owner.phase == 'removed'):
                # Writer durability also syncs these directories; inject only
                # after the actual artifact has been destructively unlinked.
                injected = True
                raise OSError('injected ' + case)
        return actual_fsync(fd)

    from gf_common import owned_completion
    actual_close = owned_completion._close_owned_descriptor
    from gf_training.group_pack_resources import OwnedDescriptor
    actual_owner_close = OwnedDescriptor.close

    def owner_close(held):
        nonlocal injected
        if case == 'close-before-release' and not injected and held is owner.fds.get('original'):
            injected = True
            os.fstat(held.fd)
            raise OSError('injected before owned terminal-close attempt')
        return actual_owner_close(held)

    def close(held, fd, identity, role):
        nonlocal injected
        actual_close(held, fd, identity, role)
        if case == 'close' and held is owner.fds.get('original'):
            injected = True
            error = OSError('injected uncertain terminal close after actual kernel close')
            held._uncertain_releases.append((role, fd, identity, error))
            raise error

    try:
        with patch.object(writer, 'write', write), patch('os.rename', rename), patch('os.unlink', unlink), \
                patch('os.fsync', fsync), patch.object(owned_completion, '_close_owned_descriptor', close), \
                patch.object(OwnedDescriptor, 'close', owner_close):
            if case == 'success':
                owner.run()
            else:
                with pytest.raises((OSError, ContractError)):
                    owner.run()
        if case == 'success':
            with pytest.raises(ContractError, match='single use'):
                owner.run()
            assert row['status'] == 'deleted' and owner.closed and owner.phase == 'complete'
            assert not target.exists() and not (target.parent.parent / owner.staging).exists()
            receipt_path = ownership.directory / row['deletion_receipt']['path']
            intent_path = ownership.directory / row['deletion_intent']['path']
            intent_data = json.loads(intent_path.read_bytes())
            receipt_data = json.loads(receipt_path.read_bytes())
            validate_retirement_pair(intent_data, receipt_data, intent_sha256=row['deletion_intent']['sha256'])
            assert receipt_data['operation_id'] == actual['operation_id']
            assert receipt_data['invocation_id'] == actual['invocation_id']
            assert events.index('rename') < events.index('unlink') < events.index('write:receipt.json')
            assert root_syncs >= 2
            # Existing ordinary predecessor recipe now retires every other
            # declared shard, never a raw or numeric original.
            registry._retain_artifact_files(deadline=deadline)
            assert all(registry.registry['generations']['11']['files'][name]['status'] == 'deleted' for name in files if name != 'inference.json')
            assert (target.parent / 'inference.json').exists()
            assert all((ownership.directory / 'artifacts' / '000010' / name).exists() for name in files)
            assert not (ownership.directory / 'numeric').exists()
            assert not (ownership.directory / 'collections').exists()
        else:
            assert registry.failed
            assert row['status'] == ('retained' if case in ('intent-write', 'sha') else 'deleting')
            assert row['deletion_receipt'] is None
            assert not list((ownership.directory / 'retirement').rglob('receipt.json'))
            with pytest.raises(ContractError):
                registry.require()
            if case == 'replacement':
                assert target.read_bytes() == b'foreign replacement'
            if case == 'close':
                before = pool.budget.used
                with pytest.raises(CleanupError):
                    owner.close()
                assert pool.budget.used == before and not owner.closed
            else:
                owner.close()  # explicit cleanup only; does not reset deleting/failed
                assert row['status'] != 'deleted'
        assert local.learner.steps == 0 and not local._saved
        output = {'case': case, 'events': events, 'registry_failed': registry.failed,
            'status': row['status'], 'retirement_id': owner.retirement_id,
            'admission_sha256': digest(actual), 'run_id': actual['run_id'],
            'operation_id': actual['operation_id'], 'invocation_id': actual['invocation_id'],
            'optimizer_steps': local.learner.steps, 'source_issued': False, 'prepared_issued': False}
        (control.root / 'retention-control-result.json').write_text(json.dumps(output, sort_keys=True))
    finally:
        if case != 'close':
            owner.close()
            pool.close()


@pytest.mark.parametrize('present', ['artifact', 'stage', 'symlink-stage', 'source-replaced'])
def test_cold_absence_checks_exact_held_directories_and_both_pathnames(tmp_path, present):
    import os

    from gf_training.rust_player_retention import _audit_deleted_absence
    root = tmp_path / 'parent'
    source = root / 'artifacts' / '000004'
    source.mkdir(parents=True)
    row = intent()
    row['parent_identity'] = [getattr(source.parent.stat(), key) for key in ('st_dev', 'st_ino')]
    row['source_directory_identity'] = [getattr(source.stat(), key) for key in ('st_dev', 'st_ino')]
    _audit_deleted_absence(root, 4, row['file'], row)
    if present == 'artifact':
        (source / row['file']).write_bytes(b'replaced')
    elif present == 'stage':
        (source.parent / row['staging_basename']).mkdir()
    elif present == 'symlink-stage':
        os.symlink('/nonexistent', source.parent / row['staging_basename'])
    else:
        source.rename(source.with_name('old-source'))
        source.mkdir()
    with pytest.raises(ContractError):
        _audit_deleted_absence(root, 4, row['file'], row)


def _artifact_inventory_data(tmp_path, *, hpo=False, deleted_name='weights.pt', deleted_generation=1, count=3):
    """Synthetic immutable data inventory, never a live registry/retirement cap."""
    import hashlib
    import json
    import time
    from types import SimpleNamespace

    from gf_common.rust_player import deadline_bits
    from gf_training.group_pack_pool import PackedArtifactPool
    from gf_training.rust_player_lineage import record_fields
    root = tmp_path / 'parent'
    registry = {'generations': {}, 'evaluation_references': {}, 'service_references': {}}
    deleted_intent = None
    for generation in range(count):
        directory = root / 'artifacts' / f'{generation:06}'
        directory.mkdir(parents=True)
        files = {}
        for name in ('inference.json', 'weights.pt', 'resume.json'):
            path = directory / name
            path.write_bytes(f'fixture-{generation}-{name}'.encode())
            files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        record = dict.fromkeys(record_fields('generation', hpo=hpo))
        record.update(schema_version=6 if hpo else 4, run_id='run', generation=generation, artifact_files=files,
            inference_sha256=files['inference.json'], snapshot_identity='s' + str(generation),
            parent_controls={'snapshot_pool': [0, count - 1]})
        if hpo:
            record.update(origin='producer-owned-v1', encoder='canonical-python', used_decisions=generation * 100)
        (root / 'generations').mkdir(exist_ok=True)
        (root / 'generations' / f'{generation:06}.json').write_text(json.dumps(record))
        rows = {name: {'sha256': sha, 'status': 'retained', 'deletion_intent': None, 'deletion_receipt': None} for name, sha in files.items()}
        registry['generations'][str(generation)] = {'inference_sha256': files['inference.json'],
            'snapshot_identity': record['snapshot_identity'], 'files': rows}
        if generation == deleted_generation:
            name = deleted_name
            row = intent() | {'generation': generation, 'file': name, 'sha256': files[name]}
            row['original_identity'] = [getattr((directory / name).stat(), key) for key in ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')]
            row['parent_identity'] = [getattr(directory.parent.stat(), key) for key in ('st_dev', 'st_ino')]
            row['source_directory_identity'] = [getattr(directory.stat(), key) for key in ('st_dev', 'st_ino')]
            (directory / name).unlink()  # fixture DATA setup, not an authorized deletion transaction
            stem = 'retirement/artifacts/' + row['retirement_id']
            (root / stem).mkdir(parents=True)
            payload = json.dumps(row).encode()
            sha = hashlib.sha256(payload).hexdigest()
            (root / stem / 'intent.json').write_bytes(payload)
            receipt = {key: value for key, value in row.items() if key not in ('staging_basename', 'parent_identity', 'source_directory_identity', 'stage_directory_identity')}
            receipt.update(kind='rust-player-artifact-retirement-receipt-v1', intent_sha256=sha, completed_unix=1.)
            payload = json.dumps(receipt).encode()
            (root / stem / 'receipt.json').write_bytes(payload)
            rows[name].update(status='deleted', deletion_intent={'path': stem + '/intent.json', 'sha256': sha},
                deletion_receipt={'path': stem + '/receipt.json', 'sha256': hashlib.sha256(payload).hexdigest()})
            deleted_intent = row
    pool = PackedArtifactPool(max_owned_bytes=128 * 1024**2, deadline=time.monotonic() + 30)
    return SimpleNamespace(operation={'parent_directory': str(root)}, root=tmp_path / 'protocol',
        launch={'session_deadlines': {'finish_bits': deadline_bits(time.monotonic() + 60)}}), {'run_id': 'run', 'updates': count - 1,
        'runtime_binding_sha256': 'b' * 64}, registry, pool, deleted_intent


@pytest.mark.parametrize('mutation', [None, 'deleting', 'missing-receipt', 'foreign-path', 'stage-present', 'retained-missing'])
def test_cold_inventory_audits_retained_and_exact_retired_files_without_mutating_data(tmp_path, monkeypatch, mutation):
    import traceback
    from pathlib import Path

    from gf_training import rust_player_retention as retention
    control, state, registry, pool, original_intent = _artifact_inventory_data(tmp_path)
    # Independently test the filesystem/record reader here. Historical binding
    # is separately exercised below; this DATA stub grants no live capability.
    histories = []
    monkeypatch.setattr(retention, '_retirement_history_data', lambda s, p, i, *a, **k: histories.append(i['invocation_id']))
    row = registry['generations']['1']['files']['weights.pt']
    root = Path(control.operation['parent_directory'])
    if mutation == 'deleting': row['status'] = 'deleting'
    elif mutation == 'missing-receipt': row['deletion_receipt'] = None
    elif mutation == 'foreign-path': row['deletion_receipt']['path'] = '../foreign.json'
    elif mutation == 'stage-present': (root / 'artifacts' / original_intent['staging_basename']).mkdir()
    elif mutation == 'retained-missing': (root / 'artifacts/000000/resume.json').unlink()
    loans = []
    try:
        if mutation is None:
            retention.audit_artifact_files(control, state, {}, registry, pool, loans, pool.deadline, hpo=False)
            assert histories == [original_intent['invocation_id']]
            assert not loans
        else:
            with pytest.raises((ContractError, OSError)) as failed:
                retention.audit_artifact_files(control, state, {}, registry, pool, loans, pool.deadline, hpo=False)
            cleanup = vars(failed.value).get('cleanup_owner')
            traceback.clear_frames(failed.value.__traceback__)
            if cleanup is not None:
                cleanup.close()
    finally:
        for loan in loans: loan.close()
        pool.close()


@pytest.mark.parametrize('mutation', [None, 'foreign-operation', 'failed-frozen-state', 'missing-history',
    'wrong-admission-sha', 'noncooperative-exit', 'completion-unknown', 'completion-schema',
    'completion-schema-bool', 'completion-eligible', 'completion-eligible-type', 'completion-update',
    'completion-update-bool', 'completion-metadata', 'completion-audit-path', 'completion-audit-sha',
    *['completion-missing:' + key for key in ('schema_version', 'kind', 'supervision_id', 'invocation_id',
        'operation_id', 'run_id', 'config_sha256', 'runtime_binding_sha256', 'operation_sha256',
        'prepared_sha256', 'exit_sha256', 'state_sha256', 'generation_sha256', 'source_manifest_sha256',
        'state', 'committed_update', 'audit_path', 'audit_sha256', 'eligible', 'parent_metadata_validation')],
    *['completion-foreign:' + key for key in ('supervision_id', 'invocation_id', 'operation_id', 'run_id',
        'config_sha256', 'runtime_binding_sha256', 'source_manifest_sha256')],
    'audit-missing', 'audit-unknown', 'audit-schema', 'audit-identity', 'audit-prepared', 'audit-generation',
    'audit-saved-pair', 'audit-updates', 'audit-optimizer', 'audit-full-content'])
def test_deleted_history_binds_retirement_invocation_not_current_reader(tmp_path, mutation):
    """Immutable historical DATA records, with no reconstructed live capability."""
    import hashlib
    import json
    import time
    import traceback
    from pathlib import Path
    from types import SimpleNamespace

    from gf_common.domain import canonical, digest
    from gf_common.rust_player import deadline_bits
    from gf_training.group_pack_pool import PackedArtifactPool
    from gf_training.rust_player_retention import _retirement_history
    from gf_training.rust_player_supervision import write_control_record
    from tests.test_rust_player_supervisor import _new_namespace_records
    prior = json.loads((Path(__file__).parent / 'fixtures/rust_player_run5_common_metadata.json').read_bytes())
    protocol = tmp_path / 'protocol'
    protocol.mkdir()
    parent = tmp_path / 'parent'
    parent.mkdir()
    old, current = '2' * 32, '4' * 32
    admit = _new_namespace_records()[0]['host_admission']
    admit.update(operation_id='retiring-operation', run_id=prior['run_id'], context=None, global_ticket=None,
        producer=prior['identity']['player_runtime']['producer'], config_sha256=prior['config_sha256'],
        runtime_binding_sha256=prior['runtime_binding_sha256'])
    operation = {'schema_version': 2, 'kind': 'rust-player-operation-v2',
        'operation_id': admit['operation_id'], 'run_id': prior['run_id'], 'mode': 'ordinary',
        'operation_type': 'ordinary-train', 'config_path': str(parent / 'config.json'),
        'config_sha256': prior['config_sha256'], 'runtime_binding_sha256': prior['runtime_binding_sha256'],
        'deadlines': admit['deadlines'], 'parent_directory': str(parent), 'expected_context': None,
        'execution_request': {'mode': 'fresh', 'pause_after_update': None}}
    operation_path, admission_path = protocol / 'operation.json', protocol / ('admission-' + old + '.json')
    operation_sha = write_control_record(operation_path, operation)
    admission_sha = write_control_record(admission_path, admit)
    entry = {'operation_path': str(operation_path), 'operation_sha256': operation_sha,
        'execution_request': operation['execution_request'], 'admission_path': str(admission_path),
        'admission_sha256': admission_sha, 'mode': 'fresh', 'elapsed_seconds': 1., 'host_health': {}}
    prior.update(status='paused', invocations={old: entry})
    state_bytes = (canonical(prior) + '\n').encode()
    (parent / ('state-' + old + '.json')).write_bytes(state_bytes)
    state_sha = hashlib.sha256(state_bytes).hexdigest()
    prepared = {'schema_version': 1, 'kind': 'rust-player-prepared-v1',
        **{key: admit[key] for key in ('supervision_id', 'invocation_id', 'operation_id', 'run_id', 'config_sha256', 'runtime_binding_sha256')},
        'admission_sha256': admission_sha, 'state': 'paused', 'committed_update': prior['updates'],
        'generation': prior['updates'], 'state_sha256': state_sha, 'generation_sha256': prior['generation_sha256'],
        'artifacts_sha256': digest({'inference.json': 'a' * 64, 'resume.json': 'b' * 64}),
        'source_manifest_sha256': 'b' * 64,
        'close_ack_path': str(protocol / 'unused-close.json'), 'close_ack_sha256': 'c' * 64}
    prepared_sha = write_control_record(protocol / ('prepared-' + old + '.json'), prepared)
    exit_record = {'schema_version': 1, 'kind': 'rust-player-exit-v1',
        **{key: admit[key] for key in ('supervision_id', 'invocation_id', 'nonce')},
        'admission_sha256': admission_sha, 'prepared_sha256': prepared_sha, 'host_original': admit['host'],
        'wait': {'exit_code': 0, 'signal': None, 'core_dumped': False}, 'descendants': [], 'signals': [],
        'descendants_reaped': True, 'cooperative': True, 'finished_unix_ns': time.time_ns()}
    exit_path = protocol / ('exit-' + old + '.json')
    exit_sha = write_control_record(exit_path, exit_record)
    audit = {'schema_version': 1, 'kind': 'rust-player-cold-audit-v1', 'run_id': prior['run_id'],
        'invocation_id': old, 'operation_sha256': operation_sha, 'prepared_sha256': prepared_sha,
        'exit_sha256': exit_sha, 'state_sha256': state_sha, 'generation_sha256': prior['generation_sha256'],
        'updates': [{'generation': g, 'manifest_sha256': prepared['source_manifest_sha256'],
            'numeric_sha256': 'a' * 64, 'learner_decisions': 1, 'episode_digests': ['a' * 64],
            'source_set_sha256': 'b' * 64} for g in range(1, prior['updates'] + 1)],
        'saved_pair': {'generation': prior['updates'], 'inference_sha256': 'a' * 64, 'resume_sha256': 'b' * 64,
            'artifact_files': {'inference.json': 'a' * 64, 'resume.json': 'b' * 64},
            'optimizer_steps': prior['optimizer_steps'], 'full_content_validated': True},
        'runtime_binding_sha256': prior['runtime_binding_sha256']}
    audit_path = protocol / ('cold-audit-' + old + '.json')
    audit_sha = write_control_record(audit_path, audit)
    completion = {'schema_version': 1, 'kind': 'rust-player-training-completion-v1',
        **{key: admit[key] for key in ('supervision_id', 'invocation_id', 'operation_id',
            'run_id', 'config_sha256', 'runtime_binding_sha256')},
        'operation_sha256': operation_sha, 'prepared_sha256': prepared_sha,
        'exit_sha256': exit_sha, 'state_sha256': state_sha, 'generation_sha256': prior['generation_sha256'],
        'source_manifest_sha256': prepared['source_manifest_sha256'], 'state': 'paused',
        'committed_update': prior['updates'], 'audit_path': str(protocol / ('cold-audit-' + old + '.json')),
        'audit_sha256': audit_sha, 'eligible': False, 'parent_metadata_validation': None}
    completion_path = protocol / ('completion-' + old + '.json')
    write_control_record(completion_path, completion)
    state = deepcopy(prior)
    state['invocations'][current] = {'operation_path': 'current reader is a different operation'}
    row = intent() | {'invocation_id': old, 'operation_id': admit['operation_id'],
        'runtime_binding_sha256': prior['runtime_binding_sha256']}
    if mutation == 'foreign-operation':
        completion_path.write_bytes(canonical(completion | {'operation_sha256': '0' * 64}).encode())
    elif mutation == 'failed-frozen-state':
        (parent / ('state-' + old + '.json')).write_text(canonical(prior | {'status': 'failed'}))
    elif mutation == 'missing-history':
        del state['invocations'][old]
    elif mutation == 'wrong-admission-sha':
        state['invocations'][old]['admission_sha256'] = '0' * 64
    elif mutation == 'noncooperative-exit':
        exit_path.write_text(canonical(exit_record | {'cooperative': False}))
    elif mutation is not None and mutation.startswith('completion-'):
        changed = deepcopy(completion)
        if mutation.startswith('completion-missing:'): del changed[mutation.split(':', 1)[1]]
        elif mutation.startswith('completion-foreign:'):
            key = mutation.split(':', 1)[1]
            changed[key] = '0' * (32 if key in ('supervision_id', 'invocation_id') else 64) if key.endswith('sha256') or key in ('supervision_id', 'invocation_id') else 'foreign'
        elif mutation == 'completion-unknown': changed['admission_sha256'] = admission_sha
        elif mutation == 'completion-schema': changed['schema_version'] = 2
        elif mutation == 'completion-schema-bool': changed['schema_version'] = True
        elif mutation == 'completion-eligible': changed['eligible'] = True
        elif mutation == 'completion-eligible-type': changed['eligible'] = 0
        elif mutation == 'completion-update': changed['committed_update'] += 1
        elif mutation == 'completion-update-bool': changed['committed_update'] = True
        elif mutation == 'completion-metadata': changed['parent_metadata_validation'] = 'claimed'
        elif mutation == 'completion-audit-path': changed['audit_path'] = str(protocol / 'foreign-audit.json')
        elif mutation == 'completion-audit-sha': changed['audit_sha256'] = '0' * 64
        completion_path.write_text(canonical(changed))
    elif mutation is not None and mutation.startswith('audit-'):
        changed = deepcopy(audit)
        if mutation == 'audit-missing': del changed['runtime_binding_sha256']
        elif mutation == 'audit-unknown': changed['extra'] = None
        elif mutation == 'audit-schema': changed['schema_version'] = 2
        elif mutation == 'audit-identity': changed['invocation_id'] = current
        elif mutation == 'audit-prepared': changed['prepared_sha256'] = '0' * 64
        elif mutation == 'audit-generation': changed['generation_sha256'] = '0' * 64
        elif mutation == 'audit-saved-pair': changed['saved_pair']['artifact_files']['inference.json'] = '0' * 64
        elif mutation == 'audit-updates': changed['updates'] = []
        elif mutation == 'audit-optimizer': changed['saved_pair']['optimizer_steps'] += 1
        elif mutation == 'audit-full-content': changed['saved_pair']['full_content_validated'] = False
        data = canonical(changed).encode()
        audit_path.write_bytes(data)
        completion_path.write_text(canonical(completion | {'audit_sha256': hashlib.sha256(data).hexdigest()}))
    control = SimpleNamespace(root=protocol, operation={'parent_directory': str(parent)},
        launch={'session_deadlines': {'finish_bits': deadline_bits(time.monotonic() + 60)}})
    pool = PackedArtifactPool(max_owned_bytes=128 * 1024**2, deadline=time.monotonic() + 30)
    loans = []
    try:
        if mutation is None:
            _retirement_history(control, state, {'invocation_id': current}, row, pool, loans, pool.deadline, hpo=False)
        else:
            with pytest.raises((ContractError, OSError)) as failed:
                _retirement_history(control, state, {'invocation_id': current}, row, pool, loans, pool.deadline, hpo=False)
            traceback.clear_frames(failed.value.__traceback__)
    finally:
        for loan in loans: loan.close()
        pool.close()


@pytest.mark.parametrize('case,hpo,target,generation,count,protected', [
    ('ordinary-unprotected', False, 'weights.pt', 1, 3, False),
    ('ordinary-unprotected-resume', False, 'resume.json', 1, 3, False),
    ('ordinary-inference-manifest', False, 'inference.json', 1, 3, True),
    ('ordinary-evaluation', False, 'weights.pt', 1, 3, True),
    ('ordinary-g0', False, 'weights.pt', 0, 3, True),
    ('ordinary-tenth', False, 'resume.json', 10, 12, True),
    ('ordinary-current', False, 'resume.json', 2, 3, True),
    ('hpo-unprotected', True, 'weights.pt', 1, 3, False),
    ('hpo-resume', True, 'resume.json', 1, 3, True),
    ('hpo-periodic', True, 'weights.pt', 1, 3, True),
    ('hpo-inference-latest', True, 'weights.pt', 1, 3, True),
    ('hpo-evaluation', True, 'weights.pt', 1, 3, True)])
def test_cold_requires_applicable_pure_protection_outside_latest_pool(tmp_path, monkeypatch, case, hpo, target, generation, count, protected):
    """Synthetic record/filesystem DATA; no retirement or Source capability."""
    import traceback

    from gf_training import rust_player_retention as retention
    control, state, registry, pool, _ = _artifact_inventory_data(tmp_path, hpo=hpo,
        deleted_name=target, deleted_generation=generation, count=count)
    if 'evaluation' in case:
        registry['evaluation_references']['evaluation'] = {'generation': generation,
            'run_id': state['run_id'], 'inference_sha256': registry['generations'][str(generation)]['inference_sha256'],
            'generation_sha256': 'a' * 64, 'token': 'evaluation'}
    operating = {'resume_latest': 2 if case == 'hpo-resume' else 1,
        'inference_latest': 2 if case == 'hpo-inference-latest' else 1,
        'inference_periodic_decisions': 100 if case == 'hpo-periodic' else 10000}
    # Isolate protection from separately checked historical DATA validation.
    monkeypatch.setattr(retention, '_retirement_history_data', lambda *a, **k: None)
    loans = []
    try:
        options = {'operating': operating} if hpo else {}
        if protected:
            with pytest.raises(ContractError, match='required|protected') as failed:
                retention.audit_artifact_files(control, state, {}, registry, pool, loans, pool.deadline, hpo=hpo, **options)
            traceback.clear_frames(failed.value.__traceback__)
        else:
            retention.audit_artifact_files(control, state, {}, registry, pool, loans, pool.deadline, hpo=hpo, **options)
    finally:
        for loan in loans: loan.close()
        pool.close()


@pytest.mark.parametrize('version,generation,removed,protected', [
    ('2', 2, 'inference.json', True),
    ('2', 2, 'weights.pt', True),
    ('2', 2, 'resume.json', False),
    ('2', 1, 'weights.pt', False),
    ('1', 2, 'weights.pt', False),
    (None, 2, 'weights.pt', False),
])
def test_fixed_generation_checkpoint_remains_rankable_outside_latest_and_pool(
        tmp_path, monkeypatch, version, generation, removed, protected):
    import traceback
    from dataclasses import asdict

    from gf_common.refresh_heuristic import RefreshOptions
    from gf_common.training_opponents import parse_training_opponents
    from gf_training import rust_player_retention as retention

    spec = {'schema_version': 6}
    if version == '2':
        spec['training_opponents'] = parse_training_opponents({'version': version,
            'generation_interval_updates': 2, 'weights': {'self': '0.5', 'gen-1': '0.5'}}, hpo6=True)
    elif version == '1':
        spec['training_opponents'] = parse_training_opponents({'version': version,
            'preset': 'mixed-refresh-16-v1', 'refresh': asdict(RefreshOptions())}, hpo6=True)
    control, state, registry, pool, _ = _artifact_inventory_data(tmp_path, hpo=True,
        deleted_name=removed, deleted_generation=generation, count=5)
    state['effective_config'] = {'hpo_spec': spec}
    operating = {'resume_latest': 2, 'inference_latest': 2, 'inference_periodic_decisions': 10000}
    monkeypatch.setattr(retention, '_retirement_history_data', lambda *a, **k: None)
    loans = []
    try:
        if protected:
            with pytest.raises(ContractError, match='required artifact') as rejected:
                retention.audit_artifact_files(control, state, {}, registry, pool, loans, pool.deadline,
                    hpo=True, operating=operating)
            traceback.clear_frames(rejected.value.__traceback__)
        else:
            retention.audit_artifact_files(control, state, {}, registry, pool, loans, pool.deadline,
                hpo=True, operating=operating)
    finally:
        for loan in loans: loan.close()
        pool.close()

    live = retention.protected_files(records(5), registry, generation=4, operating=operating,
        curriculum=spec.get('training_opponents'))
    assert live[1] == set()
    assert live[2] == ({'inference.json', 'weights.pt'} if version == '2' else set())
    assert live[3] == live[4] == {'inference.json', 'weights.pt', 'resume.json', 'resume.pt'}


@pytest.fixture
def recorded_retention_parent(tmp_path, monkeypatch):
    """Real run lock, admission record and ledger with no learner or service use."""
    import hashlib
    import os
    import socket
    import threading
    import time
    from types import SimpleNamespace

    from gf_common.domain import digest
    from gf_common.rust_player import BUILD_KEYS, DEADLINE_KEYS, deadline_bits, runtime_binding
    from gf_models.rust_player import RustPlayerInference
    from gf_training.group_pack_pool import PackedArtifactPool
    from gf_training.hpo_owned_lineage import OwnedControlWriter
    from gf_training.lineage import run_lock
    from gf_training.rust_player_lineage import record_fields
    from gf_training.rust_player_registry import RustRunRegistry
    from gf_training.rust_player_supervision import HostControl, write_control_record

    def make_parent(ownership, *, keep_inference, parent_bytes, source_bytes, hpo=True, singleton=False):
        parent = ownership.directory
        deadline = time.monotonic() + 30
        build = dict.fromkeys(BUILD_KEYS, 'fixture')
        build.update(abi='cp314-gil', allocator='system', rustflags='',
            native_source_sha256='1' * 64, cargo_lock_sha256='2' * 64)
        producer = dict.fromkeys(('python_source_digest', 'python_runtime_digest', 'extension_sha256',
            'supervisor_sha256', 'sampling_runtime_sha256'), 'a' * 64)
        producer.update(schema_version=1, kind='rust-player-producer-v1', build=build)
        binding = runtime_binding({'mode': 'rust-player-runtime-v1', 'scheduler': 'tokio',
            'game_concurrency': 1, 'player_worker_threads': 1, 'max_batch_size': 1,
            'formation_wait_ms': 0.0}, producer)
        context = {'campaign_id': 'test-campaign', 'operation_id': 'test-operation',
            'run_id': 'test-run', 'kind': 'training', 'evaluation_id': None}
        deadlines = {key: deadline_bits(deadline + i) for i, key in enumerate(DEADLINE_KEYS)}
        expected_context = context if hpo else None
        ticket = '7' * 32 if hpo else None
        envelope = {'supervision_id': '3' * 32, 'invocation_id': '4' * 32, 'nonce': '5' * 32}
        operation = {'schema_version': 2, 'kind': 'rust-player-operation-v2',
            'run_id': context['run_id'], 'operation_id': context['operation_id'],
            'mode': 'hpo' if hpo else 'ordinary', 'operation_type': 'hpo-train' if hpo else 'ordinary-train',
            'deadlines': deadlines, 'config_path': str(parent / 'config.json'),
            'execution_request': {'mode': 'fresh', 'pause_after_update': None},
            'parent_directory': str(parent), 'config_sha256': '6' * 64,
            'runtime_binding_sha256': digest(binding), 'expected_context': expected_context}
        budget = {'managed_ram_bytes': 2**30, 'managed_cuda_bytes': 0, 'source_workspace_bytes': 2**30,
            'storage_bytes': 2**30, 'game_concurrency': 1, 'player_worker_threads': 1, 'max_batch_size': 1}
        record = {**envelope, 'schema_version': 1, 'kind': 'rust-player-admission-v1',
            'operation_id': operation['operation_id'], 'run_id': operation['run_id'],
            'config_sha256': operation['config_sha256'], 'runtime_binding_sha256': digest(binding),
            'context': expected_context, 'budget': budget, 'producer': producer, 'global_ticket': ticket,
            'supervisor': {'pid': os.getppid(), 'start_ticks': 1},
            'host': {'pid': os.getpid(), 'pgid': os.getpid(), 'start_ticks': 1},
            'deadlines': deadlines}
        operation_path = tmp_path / 'operation.json'
        operation_sha = write_control_record(operation_path, operation)
        path = tmp_path / 'admission.json'
        checksum = write_control_record(path, record)
        control = HostControl.__new__(HostControl)
        control._socket = control_socket
        control._pid, control._thread, control._parent_pid = os.getpid(), threading.get_ident(), os.getppid()
        control._closed = control._prepared = control._terminal = False
        control._admission, control._next_sequence = None, 1
        control.root, control.operation, control._envelope = tmp_path, operation, envelope

        def acknowledge(kind, payload, response, keys):
            assert kind == 'admit' and response == 'admitted'
            assert payload['context'] == expected_context and payload['producer'] == producer
            assert keys == {'admission_path', 'admission_sha256', 'global_ticket'}
            return {'admission_path': str(path), 'admission_sha256': checksum, 'global_ticket': ticket}

        # The fault suite substitutes only supervisor transport. Admission
        # validation, the same-thread run lock and artifact I/O are real.
        monkeypatch.setattr(control, '_request', acknowledge)
        admission = control.admit(budget, producer)
        pool = PackedArtifactPool(max_owned_bytes=2**30, deadline=deadline)
        writer = OwnedControlWriter(ownership, budget=pool.budget, limit=parent_bytes)
        writer.budget.limit = writer.budget.used + source_bytes
        service = RustPlayerInference.__new__(RustPlayerInference)  # No inference is exercised.
        service.runtime = binding['sampling_runtime_sha256']
        op = {'resume_latest': 1, 'inference_latest': 2 if keep_inference else 1,
            'inference_periodic_decisions': 1000}
        config = SimpleNamespace(hpo_spec={'schema_version': 6, 'operating': op} if hpo else {})
        state = {'run_id': operation['run_id'], 'updates': 2, 'config_sha256': operation['config_sha256'],
            'runtime_binding_sha256': digest(binding), 'identity': {'player_runtime': binding},
            'effective_config': {}, 'invocations': {envelope['invocation_id']: {
                'operation_path': str(operation_path), 'operation_sha256': operation_sha,
                'admission_path': str(path), 'admission_sha256': checksum,
                'execution_request': operation['execution_request']}}}
        registry = RustRunRegistry(ownership, state, config=config, admission=admission, pool=pool,
            writer=writer, local=SimpleNamespace(admission=admission), service=service)
        registry.records.update(records(3))
        generation_dir = parent / 'generations'
        generation_dir.mkdir()
        for generation, generation_record in registry.records.items():
            source = parent / 'artifacts' / f'{generation:06}'
            source.mkdir(parents=True)
            files = generation_record['artifact_files']
            if singleton and generation == 1:
                del files['resume.pt']
            rows = {}
            for name in files:
                payload = f'original {generation} {name}'.encode()
                (source / name).write_bytes(payload)
                files[name] = hashlib.sha256(payload).hexdigest()
                rows[name] = {'sha256': files[name], 'status': 'retained',
                    'deletion_intent': None, 'deletion_receipt': None}
            record = dict.fromkeys(record_fields('generation', hpo=hpo))
            record.update(schema_version=6 if hpo else 4, run_id=state['run_id'], generation=generation,
                artifact_files=files, parent_controls=generation_record['parent_controls'],
                inference_sha256=files['inference.json'], snapshot_identity=digest(files))
            if hpo:
                record.update(origin='producer-owned-v1', encoder='canonical-python',
                    used_decisions=generation_record['used_decisions'])
            writer.write(generation_dir / f'{generation:06}.json', record, immutable=True, deadline=deadline)
            registry.registry['generations'][str(generation)] = {'files': rows,
                'inference_sha256': record['inference_sha256'], 'snapshot_identity': record['snapshot_identity']}
        writer.write(parent / 'artifact-registry.json', registry.registry, deadline=deadline)
        return registry, deadline

    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as control_socket, run_lock(
            tmp_path / 'parent', create=True) as ownership:
        yield lambda **options: make_parent(ownership, **options)


@pytest.mark.parametrize('retired_count,budget_limit', [
    (2, 'none'), (4, 'none'), (4, 'parent'), (4, 'source'),
])
def test_hpo_retirement_groups_one_generation_when_both_budgets_fit(
        recorded_retention_parent, monkeypatch, retired_count, budget_limit):
    import hashlib
    import json
    import os
    import stat
    from pathlib import Path

    from gf_training.rust_player_retention import (
        audit_artifact_files_data,
        validate_retirement_pair,
    )

    registry, deadline = recorded_retention_parent(keep_inference=retired_count == 2,
        parent_bytes=960 * 1024 if budget_limit == 'parent' else 2**24,
        source_bytes=960 * 1024 if budget_limit == 'source' else 2**24)
    parent = registry.directory
    source = parent / 'artifacts' / '000001'
    before = registry.budget.used
    events = []
    source_id, parent_id = source.stat().st_ino, parent.stat().st_ino
    link, replace, rename, fsync = os.link, os.replace, os.rename, os.fsync

    def record_link(old, new, **kwargs):
        name = Path(new).name
        events.append(name)
        if name == 'receipt.json' and budget_limit == 'none':
            assert all(owner.closed for owner in registry._retirement_owners)
        return link(old, new, **kwargs)

    def record_replace(old, new, **kwargs):
        if Path(new).name == 'artifact-registry.json':
            events.append('ledger')
        return replace(old, new, **kwargs)

    def record_rename(old, new, **kwargs):
        if 'src_dir_fd' in kwargs:
            events.append('move')
        return rename(old, new, **kwargs)

    def record_fsync(fd):
        info = os.fstat(fd)
        if stat.S_ISREG(info.st_mode):
            events.append('file-sync')
        elif info.st_ino == source_id:
            events.append('source-sync')
        elif info.st_ino == parent_id:
            events.append('run-sync')
        return fsync(fd)

    monkeypatch.setattr(os, 'link', record_link)
    monkeypatch.setattr(os, 'replace', record_replace)
    monkeypatch.setattr(os, 'rename', record_rename)
    monkeypatch.setattr(os, 'fsync', record_fsync)
    registry.retain_hpo(None, consumer_settlement_sha256='8' * 64, deadline=deadline)
    if budget_limit == 'none':
        assert events.count('ledger') == 2
        assert events.count('source-sync') == 1
        assert events.count('run-sync') == 8
        assert events.count('file-sync') == 2 * retired_count + 2
        assert max(index for index, event in enumerate(events) if event == 'intent.json') < events.index('ledger') < events.index('move')
        assert max(index for index, event in enumerate(events) if event == 'move') < events.index('source-sync') < events.index('receipt.json')
    else:
        assert events.count('ledger') == 2 * retired_count
        assert events.count('source-sync') == retired_count
        assert events.index('receipt.json') < len(events) - 1 - events[::-1].index('intent.json')
    assert registry.writer.parent_budget.used == 0
    assert registry.budget.used == before
    assert not registry._retirement_owners
    saved = json.loads((parent / 'artifact-registry.json').read_bytes())
    rows = saved['generations']['1']['files']
    deleted = {name for name, row in rows.items() if row['status'] == 'deleted'}
    assert deleted == ({'resume.json', 'resume.pt'} if retired_count == 2 else set(rows))
    for name in deleted:
        row = rows[name]
        result = {}
        for kind in ('intent', 'receipt'):
            ref = row[f'deletion_{kind}']
            raw = (parent / ref['path']).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == ref['sha256']
            result[kind] = json.loads(raw)
            assert result[kind]['file'] == name and result[kind]['invocation_id'] == '4' * 32
        validate_retirement_pair(result['intent'], result['receipt'], intent_sha256=row['deletion_intent']['sha256'])
    assert {path.name for path in source.iterdir()} == set(rows) - deleted
    for generation in ('0', '2'):
        assert all(row['status'] == 'retained' for row in saved['generations'][generation]['files'].values())
    actual = registry.admission.observation
    invocation = actual['invocation_id']
    evidence = {'invocation_id': invocation, 'operation_id': actual['operation_id'],
        'admission_sha256': registry.state['invocations'][invocation]['admission_sha256']}
    loans = []
    audit_artifact_files_data(registry.state, evidence, saved, registry.pool, loans, deadline, hpo=True,
        operating=registry.config.hpo_spec['operating'], parent_directory=parent, record_root=parent.parent,
        session_finish=actual['deadlines']['finish_bits'])
    assert not loans
    registry.pool.close()


def test_pending_retirement_rechecks_protected_references_before_unlink(recorded_retention_parent):
    from gf_common.domain import ContractError

    registry, deadline = recorded_retention_parent(keep_inference=False, parent_bytes=2**24,
        source_bytes=2**24)
    paths = registry.directory / 'artifacts' / '000001'
    registry.retain_hpo(None, consumer_settlement_sha256='8' * 64, deadline=deadline,
        defer_artifacts=True)
    assert registry.pending_artifact_retirement == 2
    assert {path.name for path in paths.iterdir()} == {'inference.json', 'weights.pt', 'resume.json', 'resume.pt'}
    with pytest.raises(ContractError):
        registry.finish_artifact_retirement(1, deadline=deadline)

    # An active service reference acquired for the next plan protects
    # inference files while leaving expired resume files eligible.
    registry.registry['service_references']['next'] = {'status': 'active', 'binding': {'generation': 1}}
    registry.finish_artifact_retirement(2, deadline=deadline)
    assert registry.pending_artifact_retirement is None
    assert {path.name for path in paths.iterdir()} == {'inference.json', 'weights.pt'}
    with pytest.raises(ContractError):
        registry.finish_artifact_retirement(2, deadline=deadline)

    registry.retain_hpo(None, consumer_settlement_sha256='8' * 64, deadline=deadline,
        defer_artifacts=True)
    assert registry.pending_artifact_retirement is None
    registry.pool.close()


@pytest.mark.parametrize('source_mib,parent_in_use_mib,prejoin,option,reserve_parent,expected_mib,overlaps', [
    (24, 0, True, True, False, 8, True),
    (12, 2, True, True, False, 8, True),
    (12, 2, True, True, True, 8, True),
    (11, 2, True, True, True, 5, False),
    (10, 0, True, True, False, 10, False),
    (6, 0, True, True, False, 6, False),
    (24, 0, False, True, False, 24, False),
    (24, 0, True, False, False, 24, False),
])
def test_collection_workspace_switch_uses_actual_parent_source(
        recorded_retention_parent, source_mib, parent_in_use_mib, prejoin, option,
        reserve_parent, expected_mib, overlaps):
    from types import SimpleNamespace

    from gf_common.card_instance import GROUPED_GENERATOR_V7
    from gf_training.rust_player_collection import RustPlayerCollector

    mib = 2**20
    registry, deadline = recorded_retention_parent(keep_inference=False,
        parent_bytes=4*mib, source_bytes=source_mib*mib)
    registry.config.server = SimpleNamespace(shared_max_active_games=2 if prejoin else None)
    registry.config.actions = SimpleNamespace(generator=GROUPED_GENERATOR_V7)
    if option:
        registry.config.hpo_spec['operating']['prejoin_retirement_workspace_bytes'] = 8*mib
    registry.retain_hpo(None, consumer_settlement_sha256='8' * 64, deadline=deadline, defer_artifacts=option)
    collector = RustPlayerCollector.__new__(RustPlayerCollector)
    collector.registry, collector.config = registry, registry.config
    collector.declaration = {'game_concurrency': 2}
    plan = SimpleNamespace(groups=[SimpleNamespace(episodes=[None, None])], execution_deadline=deadline,
        linkage={'collection_generation': 2})
    original = registry.directory / 'artifacts' / '000001' / 'resume.pt'
    with registry.writer.parent_budget.reserve(parent_in_use_mib*mib):
        grant, retirement = collector._writer_workspace(plan, native_rollout=True,
            actor_owned_journal=True, waves=False, reserve_parent=reserve_parent)
        assert grant == expected_mib*mib
        assert original.exists() is overlaps
        if overlaps:
            assert retirement is not None
            # Use the same Source loan the writer would reserve at startup.
            with registry.budget.reserve(grant):
                retirement()
            assert not original.exists()
        else:
            assert retirement is None
    assert registry.pending_artifact_retirement is None
    registry.pool.close()


@pytest.mark.parametrize('boundary', ['continuing', 'pause', 'explicit', 'live-cadence', 'budget', 'updates', 'time', 'v8'])
def test_hpo_commit_boundary_defers_only_continuing_updates(recorded_retention_parent, boundary):
    import time
    from types import SimpleNamespace

    from gf_cli.rust_player_evaluation import LiveRustValidation
    from gf_training.rust_player_learning import RustHpoOperations

    registry, deadline = recorded_retention_parent(keep_inference=False, parent_bytes=2**24,
        source_bytes=2**24)
    config = registry.config
    config.training = SimpleNamespace(max_updates=2 if boundary == 'updates' else 3)
    config.hpo_spec.update(decision_budget=100,
        training_opponents={'version': '2', 'generation_interval_updates': 2 if boundary == 'live-cadence' else 3})
    if boundary != 'v8':
        config.hpo_spec['operating']['prejoin_retirement_workspace_bytes'] = 2**20
    if boundary == 'explicit':
        config.hpo_spec['operating']['checkpoint_evaluation'] = {'updates': (2,), 'retain_updates': ()}
    registry.state['used_decisions'] = 100 if boundary == 'budget' else 20
    ops = RustHpoOperations.__new__(RustHpoOperations)
    validation = LiveRustValidation(None, SimpleNamespace(config=SimpleNamespace(checkpoint_evaluation=None)),
        None, None)
    vars(ops).update(config=config, registry=registry, collector=SimpleNamespace(runtime=None),
        last_consumer_settlement_sha256='8' * 64, live_checkpoint=validation)
    ops.retain(registry.directory, 2, config, deadline,
        next_collection_admission=time.monotonic() - 1 if boundary == 'time' else deadline,
        pause_after_update=2 if boundary == 'pause' else None)
    old = registry.directory / 'artifacts' / '000001' / 'resume.pt'
    assert old.exists() is (boundary == 'continuing')
    assert registry.pending_artifact_retirement == (2 if boundary == 'continuing' else None)
    registry.pool.close()


@pytest.mark.parametrize('hpo,retirements', [(True, 1), (False, 3)])
def test_single_hpo_and_ordinary_use_individual_writes(recorded_retention_parent, monkeypatch, hpo, retirements):
    import os
    from pathlib import Path

    registry, deadline = recorded_retention_parent(keep_inference=True, parent_bytes=2**24,
        source_bytes=2**24, hpo=hpo, singleton=hpo)
    replace = os.replace
    writes = []

    def ledger_write(old, new, **kwargs):
        if Path(new).name == 'artifact-registry.json':
            writes.append(new)
        return replace(old, new, **kwargs)

    monkeypatch.setattr(os, 'replace', ledger_write)
    retain = registry.retain_hpo if hpo else registry.retain_ordinary
    retain(None, consumer_settlement_sha256='8' * 64, deadline=deadline)
    assert writes == [registry.directory / 'artifact-registry.json'] * (2 * retirements)
    rows = registry.registry['generations']['1']['files']
    assert len([row for row in rows.values() if row['status'] == 'deleted']) == retirements
    registry.pool.close()


@pytest.mark.parametrize('fault', ['second-intent', 'control-ancestor-swap', 'control-open-swap',
    'control-fsync-and-close', 'deleting-ledger-sync',
    'second-move', 'second-unlink', 'stage-fsync', 'after-rmdir-swap', 'member-close',
    'second-receipt', 'receipt-final-sync', 'final-ledger-sync'])
def test_hpo_retirement_quarantines_a_partially_published_generation(
        recorded_retention_parent, monkeypatch, fault, tmp_path):
    import errno
    import os
    import stat
    from pathlib import Path

    from gf_training.group_pack_resources import OwnedDescriptor

    registry, deadline = recorded_retention_parent(keep_inference=False, parent_bytes=2**24, source_bytes=2**24)
    parent = registry.directory
    writer = registry.writer
    link, rename, replace, fsync, unlink = os.link, os.rename, os.replace, os.fsync, os.unlink
    close, mkdir, open_file, close_fd = OwnedDescriptor.close, os.mkdir, os.open, os.close
    counts = dict.fromkeys(('intent.json', 'receipt.json', 'moves', 'ledger', 'unlink'), 0)
    control_directories = []
    injected = False
    failed_fd = None
    failed_close = False
    outside = tmp_path / 'foreign'
    outside.mkdir()

    def record_mkdir(path, *args, **kwargs):
        result = mkdir(path, *args, **kwargs)
        if getattr(path, 'parent', None) == parent / 'retirement/artifacts':
            control_directories.append(path)
        return result

    def fail_link(old, new, **kwargs):
        name = Path(new).name
        counts[name] += 1
        if (fault, name, counts[name]) in {
                ('second-intent', 'intent.json', 2), ('second-receipt', 'receipt.json', 2)}:
            raise OSError(fault)
        result = link(old, new, **kwargs)
        if fault == 'control-ancestor-swap' and counts['intent.json'] == 1:
            other = control_directories[1]
            other.rename(tmp_path / 'old-control')
            other.symlink_to(outside, target_is_directory=True)
        return result

    def swap_at_open(path, flags, *args, **kwargs):
        nonlocal injected
        if fault == 'control-open-swap' and not injected and Path(path).name.startswith('.owned-'):
            injected = True
            original = control_directories[0]
            original.rename(tmp_path / 'old-control')
            original.symlink_to(outside, target_is_directory=True)
        return open_file(path, flags, *args, **kwargs)

    def fail_rename(old, new, **kwargs):
        counts['moves'] += 1
        if fault == 'second-move' and counts['moves'] == 2:
            raise OSError(fault)
        return rename(old, new, **kwargs)

    def record_replace(old, new, **kwargs):
        counts['ledger'] += 1
        return replace(old, new, **kwargs)

    def fail_fsync(fd):
        nonlocal injected, failed_fd
        if not injected and stat.S_ISDIR(os.fstat(fd).st_mode):
            if fault == 'control-fsync-and-close' and control_directories and os.fstat(fd).st_ino == control_directories[0].stat().st_ino:
                injected = True
                failed_fd = fd
                raise OSError(fault)
            if ((fault, counts['ledger']) in {('deleting-ledger-sync', 1), ('final-ledger-sync', 2)}
                    or fault == 'receipt-final-sync' and counts['receipt.json'] == 4
                    or fault == 'stage-fsync' and any(
                        getattr(owner, 'fds', {}).get('stage') is not None and owner.fds['stage'].fd == fd
                        for owner in registry._retirement_owners)):
                injected = True
                raise OSError(fault)
            if fault == 'after-rmdir-swap' and any(
                    owner.phase == 'removed' and owner.fds['parent'].fd == fd
                    for owner in registry._retirement_owners):
                injected = True
                (parent / 'artifacts/000001/weights.pt').write_bytes(b'foreign file')
        return fsync(fd)

    def fail_unlink(name, **kwargs):
        if 'dir_fd' in kwargs and not Path(name).name.startswith('.owned-'):
            counts['unlink'] += 1
            if fault == 'second-unlink' and counts['unlink'] == 2:
                raise OSError(fault)
        return unlink(name, **kwargs)

    def fail_close(descriptor):
        nonlocal injected
        if fault == 'member-close' and not injected and any(
                getattr(owner, 'fds', {}).get('original') is descriptor and owner.phase == 'removed'
                for owner in registry._retirement_owners):
            injected = True
            raise OSError(errno.EIO, fault)
        return close(descriptor)

    def fail_close_fd(fd):
        nonlocal failed_close
        close_fd(fd)
        if fd == failed_fd and not failed_close:
            failed_close = True
            raise OSError('uncertain ancestry descriptor close')

    monkeypatch.setattr(os, 'link', fail_link)
    monkeypatch.setattr(os, 'mkdir', record_mkdir)
    monkeypatch.setattr(os, 'open', swap_at_open)
    monkeypatch.setattr(os, 'close', fail_close_fd)
    monkeypatch.setattr(os, 'rename', fail_rename)
    monkeypatch.setattr(os, 'replace', record_replace)
    monkeypatch.setattr(os, 'fsync', fail_fsync)
    monkeypatch.setattr(os, 'unlink', fail_unlink)
    monkeypatch.setattr(OwnedDescriptor, 'close', fail_close)
    with pytest.raises((OSError, ContractError)) as caught:
        registry.retain_hpo(None, consumer_settlement_sha256='8' * 64, deadline=deadline)
    if fault not in ('control-ancestor-swap', 'control-open-swap', 'after-rmdir-swap'):
        assert fault in str(caught.value)
    assert registry.failed
    assert all(owner.phase != 'complete' for owner in registry._retirement_owners)
    assert all(row['status'] != 'deleted' and row['deletion_receipt'] is None
        for row in registry.registry['generations']['1']['files'].values())
    assert len(list((parent / 'retirement').rglob('intent.json'))) == {
        'control-fsync-and-close': 0, 'control-open-swap': 0,
        'second-intent': 1, 'control-ancestor-swap': 1}.get(fault, 4)
    published_receipts = list((parent / 'retirement').rglob('receipt.json'))
    assert len(published_receipts) == {'second-receipt': 1, 'receipt-final-sync': 4, 'final-ledger-sync': 4}.get(fault, 0)
    if fault in ('second-receipt', 'receipt-final-sync'):
        assert all(path not in writer._completed for path in published_receipts)
    if fault == 'final-ledger-sync':
        evidence = writer._completed[parent / 'artifact-registry.json']
        with pytest.raises(ContractError):
            evidence.require(writer, evidence.path, evidence.sha256)
    if fault in ('second-intent', 'control-ancestor-swap', 'control-open-swap',
            'control-fsync-and-close', 'deleting-ledger-sync'):
        assert not list((parent / 'artifacts').glob('.prune-*'))
    if fault in ('control-ancestor-swap', 'control-open-swap'):
        assert not list(outside.iterdir())
    if fault == 'control-fsync-and-close':
        assert any(item[0] == failed_fd for item in writer._uncertain_closes)
        assert any('uncertain ancestry descriptor close' in note for note in caught.value.__notes__)
    if fault == 'after-rmdir-swap':
        assert (parent / 'artifacts/000001/weights.pt').read_bytes() == b'foreign file'
    with pytest.raises(ContractError):
        registry.require()
    assert hasattr(caught.value, 'cleanup_owner')
    for owner in registry._retirement_owners:
        owner.close()
    registry.pool.close()
