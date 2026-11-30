"""Bind a sealed Rust PPO Pack to its producer and check requested payload hashes."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from gf_common.artifact_hash_policy import verify_hashes_enabled
from gf_common.domain import ContractError, Json, closed, integer
from gf_common.group_pack import MAX_JSON, parse_json
from gf_training.group_pack_db import DATABASE, metadata, validate_descriptor, validate_seal_object
from gf_training.group_pack_source import OriginalFile


def validate_pack_verification(value: Json, *, run_id: str) -> Json:
    from gf_common.rust_player import hex_identity

    row = closed(value, {'descriptor_sha256', 'database_sha256', 'database_bytes',
        'seal_id', 'logical_sha256'})
    hex_identity(row['descriptor_sha256'])
    hex_identity(row['database_sha256'])
    integer(row['database_bytes'], 1)
    validate_seal_object({'schema_version': 1, 'run_id': run_id, 'seal_id': row['seal_id'],
        'logical_sha256': row['logical_sha256']}, run_id)
    return row


def check_sealed_pack(descriptor_raw: bytes, database: OriginalFile, *,
                      descriptor_sha256: str, manifest_sha256: str, logical_sha256: str,
                      run_id: str, expected: Json | None = None, verify_hashes: bool = False) -> Json:
    """Check the held originals using the actual writer's checksum receipt."""
    observed_descriptor = hashlib.sha256(descriptor_raw).hexdigest()
    if observed_descriptor != descriptor_sha256:
        raise ContractError('sealed PPO descriptor checksum differs')
    descriptor = validate_descriptor(parse_json(descriptor_raw, limit=MAX_JSON))
    if (descriptor['run_id'] != run_id or descriptor['publication'] != 'pending'
            or database.path.name != DATABASE or database.mutable
            or database.identity.st_size != descriptor['database_bytes']
            or database.sha256 != descriptor['database_sha256']
            or not any(row['name'] == 'manifest.json' and row['sha256'] == manifest_sha256
                for row in descriptor['controls'])):
        raise ContractError('sealed PPO descriptor differs from the actual collection')
    database.check_identity()
    if verify_hashes and database.hash() != database.sha256:
        raise ContractError('sealed PPO database checksum differs')
    database.check_identity()
    observed = validate_pack_verification({'descriptor_sha256': observed_descriptor,
        'database_sha256': database.sha256, 'database_bytes': database.identity.st_size,
        'seal_id': descriptor['seal_id'], 'logical_sha256': logical_sha256}, run_id=run_id)
    if expected is not None and observed != expected:
        raise ContractError('sealed PPO database verification differs from saved evidence')
    return observed


def verify_saved_pack(path: Path, expected: Json, *, run_id: str, manifest_sha256: str,
                      deadline: float, budget: Any, verify_hashes: bool | None = None) -> Json:
    """Verify committed saved evidence under the caller's actual workspace."""
    witness = validate_pack_verification(expected, run_id=run_id)
    with budget.reserve(2 * 64 * 1024):
        descriptor = OriginalFile(path, deadline)
        try:
            if descriptor.sha256 != witness['descriptor_sha256']:
                raise ContractError('sealed PPO descriptor checksum differs')
            size = descriptor.identity.st_size
            if size > MAX_JSON:
                raise ContractError('sealed PPO descriptor exceeds its format bound')
            with budget.reserve(32 * size):
                raw = descriptor.read(MAX_JSON)
                database = OriginalFile(path.parent / DATABASE, deadline,
                    expected_sha256=witness['database_sha256'])
                try:
                    observed = check_sealed_pack(raw, database,
                        descriptor_sha256=witness['descriptor_sha256'], manifest_sha256=manifest_sha256,
                        logical_sha256=witness['logical_sha256'], run_id=run_id, expected=witness,
                        verify_hashes=verify_hashes_enabled() if verify_hashes is None else verify_hashes)
                    with closing(sqlite3.connect(f'file:/proc/self/fd/{database.fd}?mode=ro', uri=True)) as connection:
                        seal = metadata(connection, sealed=True)['seal']
                    if seal != {'schema_version': 1, 'run_id': run_id, 'seal_id': witness['seal_id'],
                                'logical_sha256': witness['logical_sha256']}:
                        raise ContractError('sealed PPO database metadata differs from the writer receipt')
                    database.recheck()
                    descriptor.check_identity()
                    return observed
                finally:
                    database.close()
        finally:
            descriptor.close()


def verify_numeric_files(directory: Path, descriptor: Json, *, deadline: float, budget: Any,
                         verify_hash: bool | None = None) -> None:
    """Verify the committed PT boundary without reconstructing PPO rows."""
    from gf_models.arrays import sha256
    from gf_models.pt import open_pt, pt_descriptor

    info = pt_descriptor(descriptor, 'rollout')
    path = directory / info['file']
    verify = verify_hashes_enabled() if verify_hash is None else verify_hash
    with open_pt(path, info) as (source, _):
        if verify:
            with budget.reserve(min(info['size'], 2 * 1024**2)):
                if sha256(path, deadline, _source=source) != info['sha256']:
                    raise ContractError('sealed PPO numeric PT checksum differs')
