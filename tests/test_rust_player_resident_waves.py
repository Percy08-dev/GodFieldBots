from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from gf_common.domain import ContractError, digest


def wave_manifest(parent: Path):
    run_id, batch, invocation, service = 'wave-run', 'batch-000007', 'f' * 32, '9' * 32
    policies = {'current': (7, 'a' * 64, '1' * 32),
        'gen-1': (6, 'b' * 64, '2' * 32), 'gen-3': (2, 'c' * 64, '3' * 32)}
    rows, schedule, reports = [], [], []
    for i, opponent in enumerate(('gen-1', 'gen-3')):
        episode = f'game-{i}'
        rows.append({'episode_id': episode, 'game_id': f'actual-{i}', 'end_kind': 'natural',
            'outcome': 'draw', 'decisions': 5, 'failure': None})
        schedule.append({'seed': f'seed-{i}', 'episodes': [{'episode_id': episode,
            'policies': ['current', opponent], 'opponent_role': opponent, 'learner_viewers': [1]}]})
        reports.append({'run': run_id, 'trial': batch, 'episode': episode,
            'report': {'episode': episode, 'game': f'actual-{i}', 'end_kind': 'natural',
                       'outcome': 'draw', 'decisions': 5, 'error': None}})
    binding = {name: {'checkpoint': sha, 'token': token} for name, (_, sha, token) in policies.items()}
    waves = [{'schema_version': 2, 'kind': 'rust-player-resident-wave-retirement-v2',
        'run_id': run_id, 'batch_id': batch, 'service_id': service, 'group_ordinals': [i],
        'reports_sha256': digest(reports[i:i + 1]), 'gpu_fenced': True,
        'bindings': {name: {**binding[name], 'epoch': policies[name][0]} for name in ('current', opponent)}}
        for i, opponent in enumerate(('gen-1', 'gen-3'))]
    digest_a = '8' * 64
    return {'run_id': run_id, 'schedule_schema_version': 5, 'schedule': schedule, 'episodes': rows,
        'runtime_binding_sha256': '7' * 64,
        'config': {'hpo_spec': {'training_opponents': {'version': '2'}}, 'run': {}},
        'linkage': {'parent_run_id': run_id, 'parent_run_path': str(parent), 'batch_id': batch, 'collection_generation': 7},
        'policy_bindings': {name: {'model_id': 'mlp',
            'policy_options': {'checkpoint': str(parent / 'artifacts' / f'{epoch:06}'),
                'expected_manifest_digest': sha}} for name, (epoch, sha, _) in policies.items()},
        'capture_authority': {'completed_reports_sha256': digest(reports)},
        'logical_retirement': {'completed_reports': reports, 'run_id': run_id, 'batch_id': batch,
            'service_id': service, 'invocation_id': invocation, 'admission_sha256': digest_a, 'gpu_fenced': True,
            'episode_ids': [item['episode_id'] for item in rows]},
        'service_usage': {'bindings': binding, 'run_id': run_id, 'batch_id': batch, 'invocation_id': invocation,
            'service_id': service, 'admission_sha256': digest_a, 'generation': 7},
        'resident_waves': waves}


@pytest.mark.parametrize('fault', ('overlap', 'missing', 'reports', 'policy', 'epoch', 'different-current-token'))
def test_wave_partition_binds_original_games_reports_and_publication_epochs(tmp_path, fault):
    from gf_training.rust_player_lineage import validate_resident_waves

    manifest = wave_manifest(tmp_path)
    assert validate_resident_waves(manifest) == manifest['resident_waves']
    damaged = deepcopy(manifest)
    first, second = damaged['resident_waves']
    if fault == 'overlap':
        second['group_ordinals'] = [0, 1]
    elif fault == 'missing':
        damaged['resident_waves'].pop()
    elif fault == 'reports':
        second['reports_sha256'] = first['reports_sha256']
    elif fault == 'policy':
        second['bindings']['gen-1'] = first['bindings']['gen-1']
    elif fault == 'epoch':
        second['bindings']['gen-3']['epoch'] = 0
    else:
        second['bindings']['current']['token'] = '4' * 32
    with pytest.raises(ContractError):
        validate_resident_waves(damaged)


def test_v1_collection_cannot_adopt_v2_wave_metadata(tmp_path):
    from gf_training.rust_player_lineage import record_fields, validate_record_shape

    manifest = wave_manifest(tmp_path)
    value = dict.fromkeys(record_fields('collection', hpo=True)) | manifest
    value.update(schema_version=11, kind='card-instance-collection', command='collect', encoder='canonical-python')
    assert validate_record_shape(value, 'collection', hpo=True) == value
    value['config']['hpo_spec']['training_opponents']['version'] = '1'
    with pytest.raises(ContractError):
        validate_record_shape(value, 'collection', hpo=True)


def _saved_waves(parent: Path, manifest):
    import hashlib

    from gf_common.domain import canonical
    from gf_training.rust_player_lineage import record_fields

    def put(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = (canonical(value) + '\n').encode()
        path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    registry = dict.fromkeys(record_fields('registry', hpo=True))
    registry.update(schema_version=8, run_id=manifest['run_id'],
        runtime_binding_sha256=manifest['runtime_binding_sha256'], service_references={})
    usage, link = manifest['service_usage'], manifest['linkage']
    for wave in manifest['resident_waves']:
        path = parent / 'retirement' / f"resident-wave-{wave['batch_id']}-{wave['group_ordinals'][0]:06}.json"
        checksum = put(path, wave)
        for label, observation in wave['bindings'].items():
            token = observation['token']
            if token in registry['service_references']:
                continue
            epoch, checkpoint = observation['epoch'], observation['checkpoint']
            generation = dict.fromkeys(record_fields('generation', hpo=True)) | {
                'schema_version': 6, 'generation': epoch, 'run_id': usage['run_id'], 'snapshot_identity': '5' * 64,
                'inference_sha256': checkpoint}
            generation_sha = put(parent / 'generations' / f'{epoch:06}.json', generation)
            binding = {'run_id': usage['run_id'], 'generation': epoch, 'generation_sha256': generation_sha,
                'snapshot_identity': generation['snapshot_identity'], 'inference_sha256': checkpoint, 'token': token,
                'runtime_binding_sha256': manifest['runtime_binding_sha256'], 'admission_sha256': usage['admission_sha256'],
                'policy_sha256': digest(manifest['policy_bindings'][label]['policy_options']),
                'invocation_id': usage['invocation_id'], 'service_id': usage['service_id'], 'cache_identity': '4' * 64}
            receipt_dir = parent / 'rust-cache-references' / token
            acquired = put(receipt_dir / 'acquisition.json', {'kind': 'rust-player-cache-acquisition-v1', 'binding': binding})
            identity = {key: binding[key] for key in ('invocation_id', 'service_id', 'cache_identity')}
            ack = {**identity, 'checkpoint': checkpoint, 'generation': epoch, 'source_binding_sha256': digest(binding)}
            published = put(receipt_dir / 'publication.json', {'kind': 'rust-player-cache-publication-v1',
                'acquisition_sha256': acquired, 'checkpoint': checkpoint, 'generation': epoch,
                'ack': ack, 'ack_sha256': digest(ack), 'source_binding_sha256': digest(binding)})
            evidence = {**identity, 'checkpoint': checkpoint, 'entry_absent': True}
            if epoch != link['collection_generation']:
                evidence.update(kind='rust-player-cache-eviction-ack-v1',
                    resident_wave_path=str(path), consumer_settlement_sha256=checksum,
                    active_policy_references=0, native_pending=0, started_producers=0)
            released = put(receipt_dir / 'release.json', {'kind': 'rust-player-cache-release-v1', 'binding': binding,
                'acquisition_sha256': acquired, 'publication_sha256': published,
                'evidence': evidence, 'evidence_sha256': digest(evidence)})
            registry['service_references'][token] = {'status': 'released', 'binding': binding,
                'acquisition_sha256': acquired, 'publication_sha256': published, 'release_sha256': released}
    put(parent / 'artifact-registry.json', registry)
    return put, registry


@pytest.mark.parametrize('fault', ('unknown-token', 'same-version-stale-token', 'rehashed-release', 'dropped-witness'))
def test_witness_audits_actual_publication_and_release_receipts(tmp_path, fault):
    import time
    from contextlib import closing

    from gf_training.group_pack_pool import PackedArtifactPool
    from gf_training.rust_player_completion import _audit_resident_waves

    manifest = wave_manifest(tmp_path)
    put, registry = _saved_waves(tmp_path, manifest)
    usage = manifest['service_usage']
    state = {'run_id': manifest['run_id'], 'runtime_binding_sha256': manifest['runtime_binding_sha256'],
        'invocations': {usage['invocation_id']: {'admission_sha256': usage['admission_sha256']}}}
    with closing(PackedArtifactPool(max_owned_bytes=96 * 1024**2, deadline=time.monotonic() + 30)) as pool:
        loans = []

        def audit():
            _audit_resident_waves(manifest, parent=tmp_path, state=state, pool=pool,
                deadline=pool.budget.deadline, loans=loans)

        audit()
        wave = manifest['resident_waves'][0]
        wave_path = tmp_path / 'retirement/resident-wave-batch-000007-000000.json'
        if fault == 'unknown-token':
            wave['bindings']['gen-1']['token'] = '9' * 32
            usage['bindings']['gen-1']['token'] = '9' * 32
            put(wave_path, wave)
        elif fault == 'dropped-witness':
            del manifest['resident_waves']
        elif fault == 'same-version-stale-token':
            # Rehash the sealed metadata and replace both declarations. The
            # independently saved release still owns the earlier wave identity.
            wave['bindings']['gen-1']['token'] = '4' * 32
            usage['bindings']['gen-1']['token'] = '4' * 32
            stale_wave = deepcopy(manifest)
            stale_wave['resident_waves'][0]['reports_sha256'] = '5' * 64
            _saved_waves(tmp_path, stale_wave)
            put(wave_path, wave)
        else:
            # A valid-looking digest alone cannot supply a retirement witness.
            token = wave['bindings']['gen-1']['token']
            directory = tmp_path / 'rust-cache-references' / token
            import json

            release = json.loads((directory / 'release.json').read_bytes())
            release['evidence']['resident_wave_path'] = str(tmp_path / 'retirement' / 'other-wave.json')
            release['evidence_sha256'] = digest(release['evidence'])
            registry['service_references'][token]['release_sha256'] = put(directory / 'release.json', release)
            put(tmp_path / 'artifact-registry.json', registry)
        try:
            with pytest.raises(ContractError):
                audit()
        finally:
            for loan in loans:
                loan.close()


def test_sealed_report_cannot_substitute_outcomes_even_with_a_new_digest(tmp_path):
    import hashlib
    import sqlite3
    import time
    from contextlib import closing

    from gf_common.domain import canonical
    from gf_training.group_pack_pool import PackedArtifactPool
    from gf_training.rust_ppo_pack import _check_resident_wave_report

    manifest = wave_manifest(tmp_path)
    report = {'schema_version': 1, 'healthy': True, 'comparison_valid': True, 'planned_games': 2,
        'recorded_games': 2, 'natural_denominator': 2, 'episodes': deepcopy(manifest['episodes'])}
    with closing(sqlite3.connect(':memory:')) as connection, closing(PackedArtifactPool(
            max_owned_bytes=96 * 1024**2, deadline=time.monotonic() + 30)) as pool:
        connection.execute('CREATE TABLE controls(name TEXT PRIMARY KEY, data BLOB)')
        for tampered in (False, True):
            if tampered:
                report['episodes'][0]['outcome'] = {'win': {'winner': 1}}
            raw = canonical(report).encode()
            manifest['report_sha256'] = hashlib.sha256(raw).hexdigest()
            connection.execute('INSERT OR REPLACE INTO controls VALUES (?,?)', ('report.json', raw))
            if tampered:
                with pytest.raises(ContractError, match='sealed original report'):
                    _check_resident_wave_report(connection, manifest, pool.budget, max_source_file_bytes=1024**2)
            else:
                _check_resident_wave_report(connection, manifest, pool.budget, max_source_file_bytes=1024**2)
