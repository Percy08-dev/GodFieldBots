"""Physical hash verification and default diagnostic projection."""

import hashlib
import importlib.util
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pytest

from gf_common.domain import ContractError
from gf_common.group_pack import canonical_json
from gf_training.group_pack_resources import StorageBudget, StorageSettings
from gf_training.group_pack_source import OriginalFile
from gf_training.rust_ppo_pack import verify_numeric_files, verify_saved_pack


def seal(directory, content, *, controls=None):
    database = directory / 'collection.sqlite3'
    seal_id = str(uuid4())
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value BLOB)')
        connection.executemany('INSERT INTO metadata VALUES (?,?)', [
            ('format', canonical_json('sqlite-group-pack-v1')),
            ('run_id', canonical_json('run')),
            ('seal', canonical_json({'schema_version': 1, 'run_id': 'run', 'seal_id': seal_id,
                                     'logical_sha256': 'b' * 64})),
        ])
        connection.execute('CREATE TABLE evidence (value TEXT)')
        connection.execute('INSERT INTO evidence VALUES (?)', (content,))
        if controls is not None:
            connection.execute('CREATE TABLE controls (name TEXT PRIMARY KEY, data BLOB)')
            connection.executemany('INSERT INTO controls VALUES (?, ?)', controls.items())
    index = [{'name': 'manifest.json', 'bytes': 8, 'sha256': 'a' * 64}] if controls is None else [
        {'name': name, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()} for name, raw in sorted(controls.items())]
    physical = {'database_sha256': hashlib.sha256(database.read_bytes()).hexdigest(),
        'database_bytes': database.stat().st_size, 'seal_id': seal_id}
    descriptor = {'format': 'sqlite-group-pack-v1', 'schema_version': 1, 'run_id': 'run',
        **physical, 'database': database.name, 'publication': 'pending',
        'controls': index}
    path = directory / 'collection.pending.json'
    data = canonical_json(descriptor)
    path.write_bytes(data)
    return path, physical | {'descriptor_sha256': hashlib.sha256(data).hexdigest(), 'logical_sha256': 'b' * 64}


def test_sealed_custody_checks_size_and_seal_and_hashes_only_when_enabled(tmp_path, monkeypatch):
    path, evidence = seal(tmp_path, 'first collection')
    deadline = time.monotonic() + 10
    budget = StorageBudget(StorageSettings(), deadline)

    original_hash = OriginalFile.hash
    database_reads = []

    def counted_hash(owner):
        if owner.path.name == 'collection.sqlite3':
            database_reads.append(owner.identity.st_size)
        return original_hash(owner)

    monkeypatch.setattr(OriginalFile, 'hash', counted_hash)
    with_args = {'run_id': 'run', 'manifest_sha256': 'a' * 64, 'deadline': deadline, 'budget': budget}
    assert verify_saved_pack(path, evidence, **with_args) == evidence
    assert not database_reads
    database = path.with_name('collection.sqlite3')
    raw = database.read_bytes()
    database.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ContractError, match='database checksum'):
        verify_saved_pack(path, evidence, **with_args, verify_hashes=True)
    assert database_reads == [evidence['database_bytes']]
    assert budget.used == 0


def test_swapping_valid_sealed_collection_is_rejected(tmp_path):
    left, right = tmp_path / 'left', tmp_path / 'right'
    left.mkdir()
    right.mkdir()
    _, expected = seal(left, 'first collection')
    path, _ = seal(right, 'other collection')
    deadline = time.monotonic() + 10
    budget = StorageBudget(StorageSettings(), deadline)
    with pytest.raises(ContractError, match='descriptor checksum'):
        verify_saved_pack(path, expected, run_id='run', manifest_sha256='a' * 64,
            deadline=deadline, budget=budget)


def test_large_in_pack_controls_use_original_source_limit_and_shared_budget(tmp_path):
    mib = 1024**2
    episode = {'episode_id': 'game', 'result': 'draw'}
    report = canonical_json({'schema_version': 1, 'healthy': True, 'comparison_valid': True, 'planned_games': 1,
        'recorded_games': 1, 'natural_denominator': 1, 'episodes': [episode], 'details': 'r' * mib})
    manifest = canonical_json({'resident_waves': [{}], 'report_sha256': hashlib.sha256(report).hexdigest(),
        'episodes': [episode], 'details': 'm' * mib})
    path, evidence = seal(tmp_path, 'original collection', controls={'manifest.json': manifest, 'report.json': report})
    deadline = time.monotonic() + 10
    budget = StorageBudget(StorageSettings(), deadline)
    audited = []
    options = {'run_id': 'run', 'manifest_sha256': hashlib.sha256(manifest).hexdigest(), 'deadline': deadline,
        'budget': budget, 'audit_manifest': lambda row: audited.append(row['episodes'])}

    assert verify_saved_pack(path, evidence, **options, max_source_file_bytes=2 * mib) == evidence
    assert audited == [[episode]]
    with pytest.raises(ContractError, match='manifest exceeds'):
        verify_saved_pack(path, evidence, **options, max_source_file_bytes=mib)
    assert len(manifest) < len(report)
    with pytest.raises(ContractError, match='report exceeds'):
        verify_saved_pack(path, evidence, **options, max_source_file_bytes=len(manifest))
    with budget.reserve(budget.limit - 48 * mib), pytest.raises(ValueError, match='budget exhausted'):
        verify_saved_pack(path, evidence, **options, max_source_file_bytes=2 * mib)
    assert audited == [[episode]] and budget.used == 0


@pytest.mark.parametrize('name', ['rollout.pt', 'rollout.pt.zst'])
def test_numeric_verification_rejects_missing_and_detects_corrupt_pt_when_requested(tmp_path, monkeypatch, name):
    path = tmp_path / name
    path.write_bytes(b'original')
    deadline = time.monotonic() + 10
    budget = StorageBudget(StorageSettings(), deadline)
    descriptor = {'format': 'torch-weights-only-v1', 'file': path.name, 'size': 8, 'tensor_bytes': 0,
                  'sha256': hashlib.sha256(b'original').hexdigest()}
    if name.endswith('.zst'):
        descriptor['archive_bytes'] = 10
    verify_numeric_files(tmp_path, descriptor, deadline=deadline, budget=budget)
    path.write_bytes(b'changed!')
    verify_numeric_files(tmp_path, descriptor, deadline=deadline, budget=budget)
    monkeypatch.setenv('GFB_VERIFY_HASHES', '1')
    with pytest.raises(ContractError, match='PT checksum'):
        verify_numeric_files(tmp_path, descriptor, deadline=deadline, budget=budget)
    path.unlink()
    with pytest.raises(ContractError, match='missing neural PT payload'):
        verify_numeric_files(tmp_path, descriptor, deadline=deadline, budget=budget)
    assert budget.used == 0


def test_default_operation_projection_uses_verified_writer_counts(monkeypatch):
    from gf_training import group_pack_source

    spec = importlib.util.spec_from_file_location('verify_ppo_operation',
        Path(__file__).parents[1] / 'tools/rust_player_verify_operation.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def unexpected_pack(*args, **kwargs):
        pytest.fail('normal operation projection opened packed members')

    monkeypatch.setattr(group_pack_source, 'PackedSource', unexpected_pack)
    update = {'batch_id': 'batch-000000', 'pack_verification': {'database_sha256': 'b' * 64},
        'actual_games': 16, 'planned_games': 16, 'collection_seconds': 2.0, 'update_seconds': 1.0,
        'generation': 1, 'source_proof': {'accepted_decisions': 64, 'closure_counts': {'natural': 16}}}
    data, = module._project_collections({'updates': [update],
        'measurement_scope': {'start_generation': 0, 'end_generation': 1}},
        limit=10**7, deadline=10, retained=(), native=True)
    assert data['accepted_decisions'] == 64 and data['natural_games'] == 16
    assert data['pack_verification'] == update['pack_verification']


@pytest.mark.parametrize('verify_hashes,streaming', [
    (False, None), (True, None), (True, 'unsupported'), (True, 'oversized'),
])
def test_cold_pack_reuses_connection_for_authenticated_manifest_and_report(
        tmp_path, monkeypatch, verify_hashes, streaming):
    import os

    from gf_training._cold_audit import ColdCanonical
    from gf_training.rust_ppo_pack import _open_cold_pack

    episode = {'episode_id': 'game', 'result': 'draw'}
    report = canonical_json({'schema_version': 1, 'healthy': True, 'comparison_valid': True,
        'planned_games': 1, 'recorded_games': 1, 'natural_denominator': 1, 'episodes': [episode]})
    manifest = canonical_json({'resident_waves': [{}], 'report_sha256': hashlib.sha256(report).hexdigest(),
        'episodes': [episode]})
    content = 'x' * 200000 if streaming == 'oversized' else 'source'
    path, evidence = seal(tmp_path, content, controls={'manifest.json': manifest, 'report.json': report})
    deadline = time.monotonic() + 10
    budget = StorageBudget(StorageSettings(), deadline)
    queries = []
    databases = []
    database_bytes = 0
    origin = path.with_name('collection.sqlite3').stat()
    pread, connect = os.pread, sqlite3.connect

    def track_pread(fd, size, offset):
        nonlocal database_bytes
        raw = pread(fd, size, offset)
        if os.fstat(fd).st_ino == origin.st_ino:
            database_bytes += len(raw)
        return raw

    class Connection(sqlite3.Connection):
        def deserialize(self, data, /, *, name='main'):
            if streaming == 'unsupported':
                raise sqlite3.NotSupportedError('deserialize disabled')
            return super().deserialize(data, name=name)

    def track_connect(database, *args, **kwargs):
        databases.append(database)
        db = connect(database, *args, factory=Connection, **kwargs)
        db.set_trace_callback(queries.append)
        return db

    monkeypatch.setattr(os, 'pread', track_pread)
    monkeypatch.setattr(sqlite3, 'connect', track_connect)
    audited = []
    with budget.reserve(budget.limit - 300000 if streaming == 'oversized' else 0):
        pack = _open_cold_pack(path, evidence, run_id='run', manifest_sha256=hashlib.sha256(manifest).hexdigest(),
            deadline=deadline, budget=budget, verify_hashes=verify_hashes, image_floor=64 * 1024)
        try:
            with ColdCanonical(budget, deadline, slot_cap=2) as canonical:
                assert pack.prepare(canonical, limit=1024, required=True)
                assert pack.audit(canonical, limit=1024, audit_manifest=audited.append) == evidence
                pack.finish('run')
        finally:
            pack.close()
    assert audited[0]['episodes'] == [episode]
    assert budget.used == 0
    assert len(databases) == (2 if streaming == 'unsupported' else 1)
    assert (databases[0] == ':memory:') is (verify_hashes and streaming != 'oversized')
    assert [q for q in queries if 'FROM controls' in q] == [
        "SELECT length(data) FROM controls WHERE name='manifest.json'",
        f"SELECT data FROM controls WHERE name='manifest.json' AND length(data)={len(manifest)}",
        "SELECT length(data) FROM controls WHERE name='report.json'",
        f"SELECT data FROM controls WHERE name='report.json' AND length(data)={len(report)}",
    ]
    assert database_bytes == evidence['database_bytes'] * int(verify_hashes)


def test_prefetched_pack_keeps_a_single_read_snapshot(tmp_path):
    from gf_training._cold_audit import ColdCanonical
    from gf_training.rust_ppo_pack import _open_cold_pack

    manifest = canonical_json({'episodes': []})
    path, evidence = seal(tmp_path, 'source', controls={'manifest.json': manifest})
    deadline = time.monotonic() + 5
    budget = StorageBudget(StorageSettings(), deadline)
    pack = _open_cold_pack(path, evidence, run_id='run', manifest_sha256=hashlib.sha256(manifest).hexdigest(),
        deadline=deadline, budget=budget, verify_hashes=False)
    try:
        with (closing(sqlite3.connect(path.with_name('collection.sqlite3'), timeout=0)) as writer,
              pytest.raises(sqlite3.OperationalError, match='locked')):
            writer.execute('BEGIN EXCLUSIVE')
        with ColdCanonical(budget, deadline, slot_cap=1) as canonical:
            assert pack.prepare(canonical, limit=1024, required=True)
            assert pack.audit(canonical, limit=1024, audit_manifest=lambda row: None) == evidence
            pack.finish('run')
    finally:
        pack.close()
    assert budget.used == 0
