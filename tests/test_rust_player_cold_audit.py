"""The sealed cold coordinator reads and authenticates each immutable original once."""
import hashlib
import os
import threading
import time

import pytest

from gf_common.domain import ContractError
from gf_training.group_pack_resources import StorageBudget, StorageSettings


def test_cold_record_reads_each_content_byte_once(tmp_path, monkeypatch):
    from gf_training._cold_audit import read_cold_record

    path = tmp_path / 'control.json'
    raw = b'{"body":"' + b'x' * 84000 + b'"}\n'
    path.write_bytes(raw)
    checksum = hashlib.sha256(raw).hexdigest()
    pread = os.pread
    offsets = []

    def count(fd, size, offset):
        result = pread(fd, size, offset)
        offsets.append((offset, len(result)))
        return result

    monkeypatch.setattr(os, 'pread', count)
    deadline = time.monotonic() + 10
    budget = StorageBudget(StorageSettings(), deadline)
    loans = []
    try:
        assert read_cold_record(path, budget, deadline, checksum, loans=loans) == (
            {'body': 'x' * 84000}, checksum)
        assert offsets == [(0, 65536), (65536, len(raw) - 65536)]
    finally:
        for loan in loans:
            loan.close()


def test_cached_records_pin_digest_and_recheck_physical_identity(tmp_path):
    from gf_training._cold_audit import ColdRecords

    path = tmp_path / 'generation.json'
    raw = b'{"generation":4}\n'
    path.write_bytes(raw)
    checksum = hashlib.sha256(raw).hexdigest()
    deadline = time.monotonic() + 10
    budget = StorageBudget(StorageSettings(), deadline)
    with ColdRecords(budget, deadline) as records:
        first, seen = records.read(path)
        assert seen == checksum and first == {'generation': 4}
        assert records.read(path, checksum)[0] is first
        with pytest.raises(ContractError, match='checksum'):
            records.read(path, 'f' * 64)
        replacement = tmp_path / 'replacement'
        replacement.write_bytes(raw)
        replacement.replace(path)
        with pytest.raises(ValueError, match='identity'):
            records.recheck()


def test_native_canonical_tickets_drain_on_failure_after_out_of_order_work(monkeypatch):
    import gf_native

    from gf_training._cold_audit import ColdCanonical

    started = threading.Event()
    fast_done = threading.Event()
    slow_done = threading.Event()
    deadline = time.monotonic() + 10
    budget = StorageBudget(StorageSettings(), deadline)

    def native(raw, memory, finish):
        if raw == b'{"slow":1}':
            started.set()
            assert fast_done.wait(5)
            slow_done.set()
            raise MemoryError('native workspace')
        assert started.wait(5)
        fast_done.set()
        return raw

    monkeypatch.setattr(gf_native, 'canonical_json', native)
    monkeypatch.setattr(os, 'sched_getaffinity', lambda _: {0, 1, 2})
    with (
        budget.reserve(0) as first_loan,
        budget.reserve(0) as second_loan,
        pytest.raises(MemoryError, match='native workspace'),
        ColdCanonical(budget, deadline, slot_cap=3) as canonical,
    ):
        first = canonical.submit(b'{"slow":1}', first_loan)
        second = canonical.submit(b'{"fast":2}', second_loan)
        canonical.parse(first, limit=128)
        pytest.fail('failed ordinal allowed result publication')
    assert fast_done.is_set() and slow_done.is_set() and second.future.done()
    assert budget.used == 0


@pytest.mark.parametrize('native_result', ['contract-error', 'different'])
def test_native_canonical_mismatch_uses_python_on_same_bytes(monkeypatch, native_result):
    import gf_native

    from gf_training._cold_audit import ColdCanonical

    def native(raw, memory, finish):
        if native_result == 'contract-error':
            raise ValueError('native dialect differs')
        return b'{}'

    monkeypatch.setattr(gf_native, 'canonical_json', native)
    monkeypatch.setattr(os, 'sched_getaffinity', lambda _: {0, 1, 2})
    deadline = time.monotonic() + 10
    budget = StorageBudget(StorageSettings(), deadline)
    with budget.reserve(0) as loan, ColdCanonical(budget, deadline, slot_cap=2) as canonical:
        assert canonical.parse(canonical.submit(b'{"safe":1}', loan), limit=128) == {'safe': 1}
        with pytest.raises(ValueError, match='noncanonical'):
            canonical.parse(canonical.submit(b'{"safe": 1}', loan), limit=128)


def test_data_only_cold_entry_requires_sealed_native6_v2(tmp_path):
    from types import SimpleNamespace

    from gf_training.group_pack_pool import PackedArtifactPool
    from gf_training.lineage import run_lock
    from gf_training.rust_player_completion import _audit_cold_sealed_data

    deadline = time.monotonic() + 10
    pool = PackedArtifactPool(max_owned_bytes=64 * 1024**2, deadline=deadline)
    loaded = SimpleNamespace(config=SimpleNamespace(hpo_spec={'schema_version': 6,
        'training_recipe': {'version': 'hpo-ppo-v2'}}))
    try:
        with run_lock(tmp_path) as ownership, pytest.raises(ContractError, match='sealed'):
            _audit_cold_sealed_data(ownership, pool, loaded, {'effective_config': {}}, {}, deadline,
                admission={}, record_root=tmp_path, session_finish='', control_loans=[], slot_cap=1)
    finally:
        pool.close()


def test_cold_abort_preserves_primary_and_tries_all_independent_batches(tmp_path):
    from types import SimpleNamespace

    from gf_training._cold_audit import ColdCanonical, ColdRecords, _ColdBatch, _ColdSealedScope
    from gf_training.group_pack_pool import PackedArtifactPool

    deadline = time.monotonic() + 10
    pool = PackedArtifactPool(max_owned_bytes=128 * 1024**2, deadline=deadline)
    closed = []
    retained = []

    def original(number):
        def close(failure_loans=None):
            closed.append(number)
            if number == 1:
                raise OSError('failed physical close')
        return SimpleNamespace(close=close)

    try:
        with ColdCanonical(pool.budget, deadline, slot_cap=1) as canonical, ColdRecords(pool.budget, deadline) as records:
            scope = _ColdSealedScope(pool=pool, record_root=tmp_path, admission={}, limit=1024,
                records=records, canonical=canonical, control_loans=retained)
            for number in (1, 2):
                scope.pending[number] = _ColdBatch(pack=original(number), loans=[pool.budget.reserve(number)])
            later_owner = original(1)
            later_error = OSError('later Pack open failed')
            vars(later_error)['cleanup_owner'] = later_owner
            failed_open = _ColdBatch(loans=[pool.budget.reserve(3)])
            failed_open.record_failure(later_error)
            scope.pending[3] = failed_open
            with pytest.raises(RuntimeError, match='primary audit failure') as failed:
                try:
                    raise RuntimeError('primary audit failure')
                except RuntimeError as error:
                    scope.abort(error)
                    raise
            assert vars(failed.value)['cleanup_owner'] is scope
            assert closed == [1, 2, 1]
            assert any(owner is later_owner for owner in scope._cleanup_children)
            assert sum(loan.size for loan in retained) == 6
    finally:
        for loan in retained:
            loan.close()
        pool.close()


def test_finished_comparison_leaves_only_authenticated_raw_buffer(monkeypatch):
    import sys

    import gf_native

    from gf_training._cold_audit import ColdCanonical

    monkeypatch.setattr(os, 'sched_getaffinity', lambda _: {0, 1})
    monkeypatch.setattr(gf_native, 'canonical_json', lambda raw, memory, deadline: raw)
    deadline = time.monotonic() + 10
    budget = StorageBudget(StorageSettings(), deadline)
    raw = b'{"counter":42}'
    with budget.reserve(0) as loan, ColdCanonical(budget, deadline, slot_cap=2) as canonical:
        ticket = canonical.submit(raw, loan)
        assert ticket.future.result(timeout=5) is True
        assert loan.size > sys.getsizeof(raw)
        canonical.reclaim(ticket)
        assert loan.size == sys.getsizeof(raw)
        assert canonical.parse(ticket, limit=128) == {'counter': 42}


def test_cold_abort_cancels_queued_worker_and_joins_active_before_pack_close(tmp_path, monkeypatch):
    import gf_native

    from gf_training._cold_audit import ColdCanonical, ColdRecords, _ColdBatch, _ColdSealedScope
    from gf_training.group_pack_pool import PackedArtifactPool
    from gf_training.rust_ppo_pack import _ColdPack

    deadline = time.monotonic() + 10
    pool = PackedArtifactPool(max_owned_bytes=128 * 1024**2, deadline=deadline)
    retained = []
    started, returned = threading.Event(), threading.Event()

    def native(raw, memory, finish):
        assert raw == b'{"first":1}'
        started.set()
        assert queued_cancelled.wait(5)
        returned.set()
        return raw

    class Pack(_ColdPack):
        def close(self, failure_loans=None):
            assert returned.is_set()
            assert not first.loan.closed and not second.loan.closed
            failure_loans.extend((first.loan, second.loan))

    monkeypatch.setattr(gf_native, 'canonical_json', native)
    monkeypatch.setattr(os, 'sched_getaffinity', lambda _: {0, 1})
    try:
        with ColdRecords(pool.budget, deadline) as records, ColdCanonical(pool.budget, deadline, slot_cap=2) as canonical:
            queued_cancelled = threading.Event()
            first = canonical.submit(b'{"first":1}', pool.budget.reserve(0))
            second = canonical.submit(b'{"second":2}', pool.budget.reserve(0))
            second.future.add_done_callback(lambda future: queued_cancelled.set() if future.cancelled() else None)
            assert started.wait(5)
            scope = _ColdSealedScope(pool=pool, record_root=tmp_path, admission={}, limit=1024,
                records=records, canonical=canonical, control_loans=retained)
            scope.pending[1] = _ColdBatch(pack=Pack('a' * 64, pool.budget, deadline))
            scope.abort(RuntimeError('semantic failure'))
            assert returned.is_set() and second.future.cancelled()
    finally:
        for loan in retained:
            loan.close()
        pool.close()


def test_cold_abort_retry_recovers_later_failed_open_owner(tmp_path):
    from types import SimpleNamespace

    from gf_training._cold_audit import ColdRecords, _ColdBatch, _ColdSealedScope
    from gf_training.group_pack_pool import PackedArtifactPool

    deadline = time.monotonic() + 10
    pool = PackedArtifactPool(max_owned_bytes=128 * 1024**2, deadline=deadline)
    calls = []

    def join():
        calls.append('join')
        if len(calls) == 1:
            raise OSError('interrupted before positive worker join')

    primary = OSError('head Pack open failed')
    vars(primary)['cleanup_owner'] = SimpleNamespace(close=lambda: calls.append('head original closed'))
    later = OSError('later Pack open failed')
    vars(later)['cleanup_owner'] = SimpleNamespace(close=lambda: calls.append('later original closed'))
    loan = pool.budget.reserve(1)
    try:
        with ColdRecords(pool.budget, deadline) as records:
            scope = _ColdSealedScope(pool=pool, record_root=tmp_path, admission={}, limit=1024,
                records=records, canonical=SimpleNamespace(close=join), control_loans=[])
            head = scope.pending[1] = _ColdBatch()
            head.record_failure(primary)
            later_batch = scope.pending[2] = _ColdBatch(loans=[loan])
            later_batch.record_failure(later)
            scope.abort(primary)
            assert vars(primary)['cleanup_owner'] is scope
            assert calls == ['join'] and not loan.closed
            vars(primary)['cleanup_owner'] = SimpleNamespace(close=scope.close)
            scope.close()
            assert calls == ['join', 'join', 'head original closed', 'later original closed'] and loan.closed
    finally:
        loan.close()
        pool.close()


def test_resident_waves_repeat_from_same_pinned_receipts(tmp_path, monkeypatch):
    from collections import Counter
    from contextlib import closing

    from gf_training._cold_audit import ColdRecords
    from gf_training.group_pack_pool import PackedArtifactPool
    from gf_training.rust_player_completion import _audit_resident_waves
    from tests.test_rust_player_resident_waves import _saved_waves, wave_manifest

    manifest = wave_manifest(tmp_path)
    _saved_waves(tmp_path, manifest)
    usage = manifest['service_usage']
    state = {'run_id': manifest['run_id'], 'runtime_binding_sha256': manifest['runtime_binding_sha256'],
        'invocations': {usage['invocation_id']: {'admission_sha256': usage['admission_sha256']}}}
    deadline = time.monotonic() + 10
    seen = Counter()
    pread = os.pread

    def count_reads(fd, size, offset):
        if offset == 0:
            seen[os.fstat(fd).st_ino] += 1
        return pread(fd, size, offset)

    with closing(PackedArtifactPool(max_owned_bytes=128 * 1024**2, deadline=deadline)) as pool:
        loans = []
        kwargs = {'parent': tmp_path, 'state': state, 'pool': pool, 'deadline': deadline, 'loans': loans}
        _audit_resident_waves(manifest, **kwargs)
        assert not loans
        monkeypatch.setattr(os, 'pread', count_reads)
        with ColdRecords(pool.budget, deadline) as records:
            _audit_resident_waves(manifest, **kwargs, records=records)
            _audit_resident_waves(manifest, **kwargs, records=records)
            assert len(seen) == 15 and set(seen.values()) == {1}
            sidecar = tmp_path / 'retirement/resident-wave-batch-000007-000000.json'
            raw = sidecar.read_bytes()
            replacement = tmp_path / 'replacement'
            replacement.write_bytes(raw)
            replacement.replace(sidecar)
            with pytest.raises(ValueError, match='path identity changed'):
                _audit_resident_waves(manifest, **kwargs, records=records)
