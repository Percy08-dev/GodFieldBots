"""Bind a sealed Rust PPO Pack to its producer and check requested payload hashes."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any

from gf_common.artifact_hash_policy import verify_hashes_enabled
from gf_common.domain import ContractError, Json, closed, integer
from gf_common.group_pack import MAX_JSON, parse_json
from gf_training.group_pack_db import (
    DATABASE,
    configure,
    metadata,
    validate_descriptor,
    validate_seal_object,
)
from gf_training.group_pack_resources import (
    StorageBudget,
    StorageReservation,
    close_resources,
    remaining,
    retain_cleanup,
)
from gf_training.group_pack_source import ColdOriginalFile, OriginalFile

if TYPE_CHECKING:
    from gf_training._cold_audit import CanonicalTicket, ColdCanonical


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


def _check_resident_wave_report(connection: sqlite3.Connection, manifest: Json, budget: Any, *,
                                max_source_file_bytes: int) -> None:
    size = connection.execute("SELECT length(data) FROM controls WHERE name='report.json'").fetchone()
    if size is None or not 0 < size[0] <= max_source_file_bytes:
        raise ContractError('sealed original report exceeds the pinned Source file bound')
    with budget.reserve(32 * size[0]):
        raw, = connection.execute("SELECT data FROM controls WHERE name='report.json'").fetchone()
        if hashlib.sha256(raw).hexdigest() != manifest['report_sha256']:
            raise ContractError('sealed original report bytes differ from the writer receipt')
        report = parse_json(raw, limit=max_source_file_bytes)
        _validate_report(report, manifest)


def _validate_report(report: Json, manifest: Json) -> None:
    games = len(manifest['episodes'])
    if (integer(report['schema_version'], 1, 1) != 1 or report['healthy'] is not True
            or report['comparison_valid'] is not True or report['episodes'] != manifest['episodes']
            or any(integer(report[key], games, games) != games for key in
                ('planned_games', 'recorded_games', 'natural_denominator'))):
        raise ContractError('sealed original report differs from the completed resident wave cohort')


def verify_saved_pack(path: Path, expected: Json, *, run_id: str, manifest_sha256: str,
                      deadline: float, budget: Any, verify_hashes: bool | None = None,
                      audit_manifest: Callable[[Json], None] | None = None,
                      max_source_file_bytes: int | None = None) -> Json:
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
                        if audit_manifest is not None:
                            limit = integer(max_source_file_bytes, 1)
                            size = connection.execute("SELECT length(data) FROM controls WHERE name='manifest.json'").fetchone()
                            if size is None or not 0 < size[0] <= limit:
                                raise ContractError('sealed v2 collection manifest exceeds the pinned Source file bound')
                            with budget.reserve(32 * size[0]):
                                manifest_raw, = connection.execute(
                                    "SELECT data FROM controls WHERE name='manifest.json'").fetchone()
                                if hashlib.sha256(manifest_raw).hexdigest() != manifest_sha256:
                                    raise ContractError('sealed v2 manifest bytes differ from the writer receipt')
                                manifest = parse_json(manifest_raw, limit=limit)
                                if 'resident_waves' in manifest:
                                    _check_resident_wave_report(connection, manifest, budget, max_source_file_bytes=limit)
                                audit_manifest(manifest)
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


class _ColdPack:
    def __init__(self, manifest_sha256: str, budget: StorageBudget, deadline: float) -> None:
        self.manifest_sha256, self.budget, self.deadline = manifest_sha256, budget, deadline
        self.manifest: CanonicalTicket | None = None
        self.loans: list[StorageReservation] = []
        self.manifest_size: int | None = None
        self.connection: sqlite3.Connection
        self.descriptor: ColdOriginalFile
        self.database: OriginalFile
        self.observed: Json
        self.seal: Json
        self.resources: list[Any] = []
        self._cleanup_children: list[Any] = []

    def _connect(self, location: str, *, uri: bool = False) -> sqlite3.Connection:
        connection = sqlite3.connect(location, uri=uri, timeout=remaining(self.deadline))
        self.resources.insert(0, connection)
        configure(connection, self.deadline)
        return connection

    def open_connection(self, *, verify: bool, image_floor: int) -> sqlite3.Connection:
        database, budget = self.database, self.budget
        size = database.identity.st_size
        # Original bytes and the sqlite3_deserialize copy coexist. During
        # read/join a 64 KiB chunk has a Python object header and list pointer.
        image_bytes = 2 * size + 64 * ((size + 65535) // 65536 + 1)
        hashed = False
        if verify and hasattr(sqlite3.Connection, 'deserialize') and image_bytes + image_floor <= budget.limit - budget.used:
            image_loan = budget.reserve(image_bytes)
            self.loans.append(image_loan)
            raw = database.read(size)
            if hashlib.sha256(raw).hexdigest() != database.sha256:
                raise ContractError('sealed PPO database checksum differs')
            hashed = True
            connection = self._connect(':memory:')
            try:
                connection.deserialize(raw)
            except (AttributeError, sqlite3.NotSupportedError):
                connection.close()
                self.resources.remove(connection)
                del raw
                image_loan.close()
            else:
                del raw
                image_loan.resize(size)
                connection.execute('PRAGMA query_only=ON')
                return connection
        if verify and not hashed:
            with budget.reserve(2 * 64 * 1024):
                database.check_identity()
                if database.hash() != database.sha256:
                    raise ContractError('sealed PPO database checksum differs')
                database.check_identity()
        return self._connect(f'file:/proc/self/fd/{database.fd}?mode=ro', uri=True)

    def _control_size(self, name: str, limit: int, *, label: str) -> int:
        remaining(self.deadline)
        row = self.connection.execute(f"SELECT length(data) FROM controls WHERE name='{name}'").fetchone()
        if row is None or type(row[0]) is not int or not 0 < row[0] <= limit:
            raise ContractError(f'{label} exceeds the pinned Source file bound')
        return row[0]

    def _control_bytes(self, name: str, size: int, checksum: str, *, label: str) -> bytes:
        remaining(self.deadline)
        row = self.connection.execute(
            f"SELECT data FROM controls WHERE name='{name}' AND length(data)=?", (size,)).fetchone()
        if (row is None or type(row[0]) is not bytes or len(row[0]) != size
                or hashlib.sha256(row[0]).hexdigest() != checksum):
            raise ContractError(f'{label} bytes differ from the writer receipt')
        return row[0]

    def prepare(self, canonical: ColdCanonical, *, limit: int, required: bool, floor: int = 0) -> bool:
        if self.manifest_size is None:
            self.manifest_size = self._control_size('manifest.json', limit, label='sealed v2 collection manifest')
        size = self.manifest_size
        charge = canonical.admission(size)
        available = self.budget.limit - self.budget.used
        if not required and charge + floor > available:
            return False
        # A serial audit admitted by the original Python workspace must not
        # depend on extra concurrent canonical scratch being available.
        worker = charge <= available
        loan = self.budget.reserve(charge if worker else 32 * size)
        self.loans.append(loan)
        raw = self._control_bytes('manifest.json', size, self.manifest_sha256, label='sealed v2 manifest')
        self.manifest = canonical.submit(raw, loan, worker=worker)
        return True

    def audit(self, canonical: ColdCanonical, *, limit: int, audit_manifest: Callable[[Json], None]) -> Json:
        assert self.manifest is not None
        manifest = canonical.parse(self.manifest, limit=limit)
        self.manifest = None
        if 'resident_waves' in manifest:
            size = self._control_size('report.json', limit, label='sealed original report')
            worker = canonical.admission(size) <= self.budget.limit - self.budget.used
            loan = self.budget.reserve(canonical.admission(size) if worker else 32 * size)
            self.loans.append(loan)
            raw = self._control_bytes('report.json', size, manifest['report_sha256'], label='sealed original report')
            report = canonical.parse(canonical.submit(raw, loan, worker=worker), limit=limit)
            _validate_report(report, manifest)
            del raw, report
            loan.close()
        audit_manifest(manifest)
        return self.observed

    def finish(self, run_id: str) -> None:
        if self.seal != {'schema_version': 1, 'run_id': run_id, 'seal_id': self.observed['seal_id'],
                         'logical_sha256': self.observed['logical_sha256']}:
            raise ContractError('sealed PPO database metadata differs from the writer receipt')
        self.database.check_identity()
        self.descriptor.check_identity()

    def close(self, failure_loans: list[StorageReservation] | None = None) -> None:
        close_resources(self, self.resources)
        self.resources.clear()
        self.manifest = None
        if failure_loans is not None:
            failure_loans.extend(self.loans)
        else:
            for loan in self.loans:
                loan.close()
        self.loans.clear()

    def close_after_error(self, error: BaseException,
                          failure_loans: list[StorageReservation] | None = None) -> None:
        try:
            self.close(failure_loans)
        except BaseException as cleanup:  # noqa: BLE001 -- preserve primary and retain uncertain ownership
            retain_cleanup(self, error)
            error.add_note(f'cold Pack cleanup remains owned ({type(cleanup).__name__})')


def _open_cold_pack(path: Path, expected: Json, *, run_id: str, manifest_sha256: str,
                    deadline: float, budget: StorageBudget, verify_hashes: bool | None = None,
                    image_floor: int = 0,
                    failure_loans: list[StorageReservation] | None = None) -> _ColdPack:
    witness = validate_pack_verification(expected, run_id=run_id)
    pack = _ColdPack(manifest_sha256, budget, deadline)
    try:
        pack.descriptor = ColdOriginalFile(path, deadline, max_bytes=MAX_JSON)
        pack.resources.append(pack.descriptor)
        pack.database = OriginalFile(path.parent / DATABASE, deadline, expected_sha256=witness['database_sha256'])
        pack.resources.insert(0, pack.database)
        loan = budget.reserve(32 * pack.descriptor.identity.st_size + 65536)
        pack.loans.append(loan)
        pack.observed = check_sealed_pack(pack.descriptor.read(MAX_JSON), pack.database,
            descriptor_sha256=witness['descriptor_sha256'], manifest_sha256=manifest_sha256,
            logical_sha256=witness['logical_sha256'], run_id=run_id, expected=witness)
        loan.close()
        verify = verify_hashes_enabled() if verify_hashes is None else verify_hashes
        pack.connection = pack.open_connection(verify=verify, image_floor=image_floor)
        pack.connection.execute('BEGIN')
        pack.seal = metadata(pack.connection, sealed=True)['seal']
        return pack
    except BaseException as error:
        pack.close_after_error(error, failure_loans)
        raise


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
