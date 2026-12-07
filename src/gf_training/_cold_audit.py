"""Private bounded readers and canonical comparison for the sealed cold coordinator."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

from gf_common import hpo_update_bytes
from gf_common.domain import ContractError, Json, canonical
from gf_common.group_pack import parse_json
from gf_common.rust_player import CONTROL_RECORD_LIMIT
from gf_models.sharded_arrays import COMPRESSED_ROLLOUT_MANIFEST, MAX_MANIFEST_BYTES
from gf_models.structured_sealed import checksum as sealed_checksum
from gf_models.structured_sealed import parse_sealed_object
from gf_training.group_pack_resources import (
    StorageBudget,
    StorageReservation,
    close_resources,
    remaining,
    retain_cleanup,
)
from gf_training.group_pack_source import ColdOriginalFile, _no_symlink_path, _stat_key
from gf_training.hpo_update_storage import update_name
from gf_training.rust_ppo_pack import _ColdPack, _open_cold_pack
from gf_training.structured_rollout import _owned_bytes

if TYPE_CHECKING:
    from gf_training.group_pack_pool import PackedArtifactPool

# Includes the coordinator. Both 8-slot full audits beat both 16-slot
# audits with the pinned v9 wheel (ADR0127).
_COLD_TOTAL_SLOTS = 8


def _document_bytes(size: int) -> int:
    return 32 * size + 65536


def _read_record(original: ColdOriginalFile, budget: StorageBudget, deadline: float,
                 expected: str | None, *, loans: list[StorageReservation], hpo_update: bool,
                 protocol: bool = False) -> tuple[Json, str]:
    path = original.path
    rollout = path.name == COMPRESSED_ROLLOUT_MANIFEST
    if hpo_update or rollout:
        expected = sealed_checksum(expected)
    size = original.identity.st_size
    compressed = rollout or hpo_update and path.name.endswith('.json.zst')
    loan = budget.reserve(2 * size + 1 if compressed else _document_bytes(size))
    loans.append(loan)
    raw = original.read(size)
    checksum = hashlib.sha256(raw).hexdigest()
    if expected is not None and checksum != expected:
        raise ContractError('cold original control checksum differs')
    if compressed:
        raw = hpo_update_bytes.decode_zstd_update(raw, charge=loan.resize,
            check=lambda: remaining(deadline), label='rollout manifest' if rollout else 'HPO update')
        loan.resize(_document_bytes(len(raw)))
    value = (parse_sealed_object if hpo_update or rollout else json.loads)(raw)
    if protocol:
        if type(value) is not dict or raw != canonical(value).encode():
            raise ContractError('new protocol requires exact canonical JSON without newline')
        if value.get('kind') == 'rust-player-training-failure-v1' and size > CONTROL_RECORD_LIMIT:
            raise ContractError('whole canonical training failure record exceeds control envelope')
    remaining(deadline)
    original.check_identity()
    return value, checksum


def read_cold_record(path: Path, budget: StorageBudget, deadline: float, expected: str | None = None,
                     *, loans: list[StorageReservation], hpo_update: bool = False) -> tuple[Json, str]:
    limit = (MAX_MANIFEST_BYTES if path.name == COMPRESSED_ROLLOUT_MANIFEST else
             hpo_update_bytes.UPDATE_MAX_BYTES if hpo_update else None)
    original = ColdOriginalFile(path, deadline, max_bytes=limit)
    try:
        return _read_record(original, budget, deadline, expected, loans=loans, hpo_update=hpo_update)
    finally:
        original.close()


@dataclass
class _Record:
    identity: tuple[int, ...]
    value: Json | None
    checksum: str
    loan: StorageReservation


class ColdRecords:
    """Coordinator-only records pinned to both the original path identity and digest."""
    def __init__(self, budget: StorageBudget, deadline: float, *,
                 failure_loans: list[StorageReservation] | None = None) -> None:
        self.budget, self.deadline = budget, deadline
        self.failure_loans = failure_loans
        self.loans: list[StorageReservation] = []
        self.records: dict[tuple[str, bool], _Record] = {}
        self.witnesses: dict[tuple[str, bool, str, str, str], tuple[Json, Json]] = {}
        self.history: dict[str, tuple[tuple[str, bool], ...]] = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None,
                 trace: TracebackType | None) -> None:
        self.records.clear()
        self.witnesses.clear()
        self.history.clear()
        if error is not None and self.failure_loans is not None:
            self.failure_loans.extend(self.loans)
        else:
            for loan in self.loans:
                loan.close()
        self.loans.clear()

    def _check_identity(self, path: Path, record: _Record) -> None:
        remaining(self.deadline)
        if _stat_key(_no_symlink_path(path).lstat()) != record.identity:
            raise ValueError('cold cached original path identity changed')

    def recheck(self) -> None:
        for (path, _), record in self.records.items():
            self._check_identity(Path(path), record)

    def read(self, path: Path, expected: str | None = None, *,
             protocol_root: Path | None = None) -> tuple[Json, str]:
        protocol = protocol_root is not None
        if protocol_root is not None and (
            not path.is_absolute() or not path.is_relative_to(protocol_root) or '..' in path.parts
        ):
            raise ContractError('control original outside owned record namespace')
        key = (str(path), protocol)
        cached = self.records.get(key)
        if cached is None:
            original = ColdOriginalFile(path, self.deadline)
            try:
                if protocol and (original.identity.st_uid != os.getuid() or original.identity.st_nlink != 1):
                    raise ContractError('owned regular control original required')
                value, checksum = _read_record(original, self.budget, self.deadline, expected,
                    loans=self.loans, hpo_update=False, protocol=protocol)
                cached = _Record(_stat_key(original.identity), value, checksum, self.loans[-1])
                index_bytes = sys.getsizeof(self.records)
                self.records[key] = cached
                cached.loan.resize(_owned_bytes((key, cached.identity, cached.value, cached.checksum))
                    + sys.getsizeof(cached) + sys.getsizeof(self.records) - index_bytes)
            finally:
                original.close()
        else:
            self._check_identity(path, cached)
            if expected is not None and cached.checksum != expected:
                raise ContractError('cold original control checksum differs')
        assert cached.value is not None
        return cached.value, cached.checksum


    def transfer(self, path: Path, target: list[StorageReservation]) -> None:
        record = self.records[(str(path), False)]
        record.loan.resize(_owned_bytes(record.value))
        self.loans.remove(record.loan)
        target.append(record.loan)

    def cached_witness(self, key: tuple[str, bool, str, str, str],
                       paths: tuple[Path, Path, Path]) -> tuple[Json, Json] | None:
        value = self.witnesses.get(key)
        if value is not None:
            for path, checksum in zip(paths, key[2:], strict=True):
                record = self.records[str(path), False]
                self._check_identity(path, record)
                if record.checksum != checksum:
                    raise ContractError('cold cached witness checksum differs')
        return value

    def retain_witness(self, key: tuple[str, bool, str, str, str], paths: tuple[Path, Path, Path],
                       binding: Json, evidence: Json) -> None:
        # Binding comes from the retained registry; only the release evidence
        # and witness index are new owners. The three path pins remain live.
        prior_index = sys.getsizeof(self.witnesses)
        self.witnesses[key] = binding, evidence
        for index, path in enumerate(paths):
            index_key = (str(path), False)
            record = self.records[index_key]
            record.value = evidence if index == 2 else None
            charge = _owned_bytes((index_key, record.identity, record.checksum, record.value)) + sys.getsizeof(record)
            if index == 2:
                charge += sys.getsizeof(self.witnesses) - prior_index + sys.getsizeof(key)
            record.loan.resize(charge)


    def validated_history(self, invocation: str) -> bool:
        keys = self.history.get(invocation)
        if keys is None:
            return False
        for key in keys:
            self._check_identity(Path(key[0]), self.records[key])
        return True

    def retain_validated_history(self, invocation: str, paths: tuple[tuple[Path, bool], ...]) -> None:
        keys = tuple((str(path), protocol) for path, protocol in paths)
        size = sys.getsizeof(self.history)
        self.history[invocation] = keys
        self.loans.append(self.budget.reserve(_owned_bytes((invocation, keys)) + sys.getsizeof(self.history) - size))
        for key in keys:
            record = self.records[key]
            record.value = None
            record.loan.resize(_owned_bytes((key, record.identity, record.checksum)) + sys.getsizeof(record))


def _native_bytes(size: int) -> int:
    # Python-compatible formatting can expand a 3-byte number to at most 24
    # bytes. Other tokens do not grow by this factor. BudgetVec can hold an
    # old capacity below output length and a replacement up to twice it.
    # PyBytes is copied after the document is gone and fits the same bound.
    return _document_bytes(size) + 3 * max(4, 8 * size)


def _same_canonical(native: Callable[[bytes, int, float], bytes],
                    raw: bytes, memory: int, deadline: float) -> bool:
    try:
        return native(raw, memory, deadline) == raw
    except ValueError:
        # The pinned native parser can reject a Python-compatible dialect.
        return False


@dataclass
class CanonicalTicket:
    raw: bytes
    loan: StorageReservation
    future: Future[bool] | None


class ColdCanonical:
    """Only byte comparison crosses threads; all decode and loans stay here."""
    def __init__(self, budget: StorageBudget, deadline: float, *, slot_cap: int = _COLD_TOTAL_SLOTS) -> None:
        self.budget, self.deadline = budget, deadline
        self.workers = max(0, min(slot_cap, len(os.sched_getaffinity(0))) - 1)
        self.executor = ThreadPoolExecutor(max_workers=self.workers) if self.workers else None
        if self.executor is not None:
            import gf_native
            self.native = gf_native.canonical_json

    def __enter__(self) -> Self:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None,
                 trace: TracebackType | None) -> None:
        try:
            self.close()
        except BaseException as cleanup:
            if error is None:
                raise
            error.add_note(f'cold executor cleanup remains owned ({type(cleanup).__name__})')

    def close(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.executor = None

    def admission(self, size: int) -> int:
        return _native_bytes(size) + sys.getsizeof(b'') + size if self.executor is not None else 32 * size

    def submit(self, raw: bytes, loan: StorageReservation, *, worker: bool = True) -> CanonicalTicket:
        loan.resize(self.admission(len(raw)) if worker else 32 * len(raw))
        future = (self.executor.submit(_same_canonical, self.native, raw, _native_bytes(len(raw)), self.deadline)
            if worker and self.executor is not None else None)
        return CanonicalTicket(raw, loan, future)

    def reclaim(self, ticket: CanonicalTicket) -> None:
        if ticket.future is not None and ticket.future.done():
            ticket.loan.resize(sys.getsizeof(ticket.raw))

    def parse(self, ticket: CanonicalTicket, *, limit: int) -> Json:
        exact = ticket.future is not None and ticket.future.result(timeout=remaining(self.deadline))
        ticket.loan.resize(32 * len(ticket.raw))
        value = parse_json(ticket.raw, canonical=not exact, limit=limit)
        remaining(self.deadline)
        return value


@dataclass
class _ColdBatch:
    loans: list[StorageReservation] = field(default_factory=list)
    update_loan: StorageReservation | None = None
    update: Json | None = None
    pack: _ColdPack | None = None
    failure: Exception | None = None
    failed_owner: Any = None

    def record_failure(self, error: Exception) -> None:
        self.failure = error
        # The outer finalizer can attach itself to the same propagated error.
        self.failed_owner = vars(error).get('cleanup_owner')


class _ColdSealedScope:
    def __init__(self, *, pool: PackedArtifactPool, record_root: Path, admission: Json,
                 limit: int, records: ColdRecords, canonical: ColdCanonical,
                 control_loans: list[Any]) -> None:
        self.pool, self.record_root, self.admission, self.limit = pool, record_root, admission, limit
        self.records, self.canonical, self.control_loans = records, canonical, control_loans
        self.pending: dict[int, _ColdBatch] = {}
        self._cleanup_children: list[Any] = []
        self.report_floor = 32 * limit
        self.rollout_floor = _document_bytes(MAX_MANIFEST_BYTES)

    def _headroom(self) -> int:
        # Later batches keep their authenticated bytes. In order consumption
        # needs at most one of their Python graphs, plus its conditional report,
        # or a numeric manifest after closing that batch's Pack.
        extra = 0
        for batch in self.pending.values():
            if batch.pack is not None and (ticket := batch.pack.manifest) is not None:
                self.canonical.reclaim(ticket)
                extra = max(extra, 32 * len(ticket.raw) - ticket.loan.size)
        return max(self.rollout_floor, self.report_floor + extra)

    def fill(self, first: int, *, parent: Path, collection_root: Path, run_id: str, count: int,
             compressed: bool) -> None:
        budget, deadline = self.pool.budget, self.pool.deadline
        stop = first + max(1, self.canonical.workers)
        for generation in range(first, min(count + 1, stop)):
            required = generation == first
            batch = self.pending.get(generation)
            if batch is None:
                if not required and self._headroom() + _document_bytes(
                    hpo_update_bytes.UPDATE_MAX_BYTES) > budget.limit - budget.used:
                    break
                batch = self.pending[generation] = _ColdBatch()
                try:
                    record, _ = self.records.read(parent / 'generations' / f'{generation:06}.json')
                    update_path = parent / 'updates' / update_name(generation, compressed=compressed)
                    batch.update, _ = read_cold_record(update_path, budget, deadline, record['update_sha256'],
                        loans=batch.loans, hpo_update=True)
                    batch.update_loan = batch.loans[0]
                    proof = batch.update['source_proof']
                    path = collection_root / f'batch-{generation - 1:06}' / 'collection.pending.json'
                    batch.pack = _open_cold_pack(path, proof['pack_verification'],
                        run_id=run_id, manifest_sha256=proof['manifest_sha256'], deadline=deadline, budget=budget,
                        image_floor=(2 * self.report_floor if required else self._headroom() + self.report_floor),
                        failure_loans=batch.loans)
                except (KeyError, OSError, TypeError, ValueError, sqlite3.Error) as error:
                    batch.record_failure(error)
            if batch.failure is not None:
                break
            assert batch.pack is not None
            if batch.pack.manifest is None:
                try:
                    if not batch.pack.prepare(self.canonical, limit=self.limit, required=required,
                            floor=0 if required else self._headroom()):
                        break
                except (KeyError, OSError, TypeError, ValueError, sqlite3.Error) as error:
                    batch.record_failure(error)
                    break

    def _pending_resources(self) -> Iterator[Any]:
        seen = {id(self)}
        for batch in self.pending.values():
            for resource in (batch.pack, batch.failed_owner):
                if resource is not None and id(resource) not in seen:
                    seen.add(id(resource))
                    yield resource

    def close(self) -> None:
        self.canonical.close()
        close_resources(self, list(self._pending_resources()))
        for batch in self.pending.values():
            for loan in batch.loans:
                loan.close()
        self.pending.clear()

    def abort(self, error: BaseException) -> None:
        # Every worker retires before its Pack closes or its byte loans move.
        try:
            self.canonical.close()
        except BaseException as cleanup:  # noqa: BLE001 -- preserve the first error and its worker custody
            retain_cleanup(self, cleanup)
            retain_cleanup(self, error)
            error.add_note(f'cold canonical worker cleanup remains owned ({type(cleanup).__name__})')
            return
        for batch in self.pending.values():
            self.control_loans.extend(batch.loans)
        for resource in self._pending_resources():
            try:
                if isinstance(resource, _ColdPack):
                    resource.close(self.control_loans)
                else:
                    resource.close()
            except BaseException as cleanup:  # noqa: BLE001 -- all originals must be attempted
                retain_cleanup(self, cleanup)
                if all(child is not resource for child in self._cleanup_children):
                    self._cleanup_children.append(resource)
                error.add_note(f'cold batch cleanup remains owned ({type(cleanup).__name__})')
        for batch in self.pending.values():
            if batch.failure is not None and batch.failure is not error:
                batch.failure.__traceback__ = None
        self.pending.clear()
        if self._cleanup_children:
            retain_cleanup(self, error)
