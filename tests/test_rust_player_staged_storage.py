"""Native PPO RAM collection becomes Source after its sealed HDD copy is registered."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import sqlite3
import sys
import time
from collections.abc import Iterator
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from gf_cli.config import load_config, load_rust_player_effective
from gf_cli.hpo_config import campaign_config, materialize_hpo_run
from gf_common.domain import ContractError, canonical
from gf_common.group_pack import FORMAT
from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
from gf_training.group_pack_db import DATABASE, catalog_update
from gf_training.group_pack_source import OriginalFile, PackedOriginals
from gf_training.hpo_config import effective_settings
from tests.test_group_pack_storage import settings, submit, writer
from tests.test_rust_player_config import BASE, NORMAL_BASE, RUN_ID, campaign_raw, runtime


def _base_with_staging(tmp_path: Path, base: Path) -> Path:
    raw = base.read_text().replace('"../', '"' + str(base.parent.parent) + '/')
    if "[storage]" not in raw:
        raw += "\n[storage]\n"
    raw = raw.replace("[storage]", '[storage]\ncollection_work_root = "local-work"')
    file = tmp_path / "base.toml"
    file.write_text(raw)
    return file


def test_staging_round_trips_native_effective_and_hpo_materialization(tmp_path: Path) -> None:
    old = load_config(NORMAL_BASE, {"run": {"player_runtime": runtime()}})
    assert "collection_work_root" not in old.effective["storage"]

    file = _base_with_staging(tmp_path, NORMAL_BASE)
    native = load_config(file, {"run": {"player_runtime": runtime()}})
    expected = str(tmp_path / "local-work")
    assert native.effective["storage"]["collection_work_root"] == expected
    out = tmp_path / "effective.json"
    out.write_text(canonical(native.effective))
    assert load_rust_player_effective(out, expected_sha256=native.sha256).effective == native.effective

    raw = campaign_raw()
    raw["base_experiment"] = str(_base_with_staging(tmp_path, BASE))
    raw["storage"]["originals_root"] = str(tmp_path / "durable")
    loaded = campaign_config(raw, origin=tmp_path)
    chosen = effective_settings(loaded.config.model, loaded.config.training, {}, layout=layout)
    hpo = materialize_hpo_run(loaded, chosen, learning_seed=17, run_id=RUN_ID)
    assert hpo.effective["storage"]["collection_work_root"] == expected
    assert hpo.effective["storage"]["db_root"] == str(tmp_path / "durable")
    out.write_text(canonical(hpo.effective))
    assert load_rust_player_effective(out, expected_sha256=hpo.sha256).effective == hpo.effective


def test_staged_destination_refuses_distro_ext4_and_non_tmpfs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from gf_common import hpo_storage

    ram, hdd = tmp_path / "ram", tmp_path / "hdd"
    ram.mkdir()
    hdd.mkdir()
    root = hpo_storage.Mount(1, "0:1", "/", "/", "ext4", "distro", ("rw",))
    tmpfs = hpo_storage.Mount(2, "0:2", "/", str(ram), "tmpfs", "tmpfs", ("rw",))
    ext4 = hpo_storage.Mount(3, "0:3", "/", str(hdd), "ext4", "hdd", ("rw",))
    monkeypatch.setattr(hpo_storage, "read_mounts", lambda: (root, tmpfs, ext4))
    assert hpo_storage.check_staged_collection_destinations(
        ram / "work", hdd / "parent", catalog_root=hdd / "originals",
        originals=hdd / "originals/run/collection",
    ) == (tmpfs, ext4)
    with pytest.raises(ContractError, match="tmpfs"):
        hpo_storage.check_staged_collection_destinations(hdd, hdd, catalog_root=hdd)
    with pytest.raises(ContractError, match="ext4"):
        hpo_storage.check_staged_collection_destinations(ram, hdd, catalog_root=tmp_path / "on-ssd")
    with pytest.raises(ContractError, match="ext4"):
        hpo_storage.check_staged_collection_destinations(ram, tmp_path / "on-ssd", catalog_root=hdd)
    assert list(hdd.iterdir()) == []


@pytest.fixture
def sealed(tmp_path: Path):
    stage = tmp_path / "ram"  # Unit fixture simulates separate namespaces.
    owner = writer(stage)
    submit(owner, "pair")
    owner.store_control("manifest.json", b'{"example":true}')
    locator = owner.seal(publication="pending")
    descriptor = json.loads(locator.path.read_bytes())
    original = OriginalFile(locator.path.parent / DATABASE, time.monotonic() + 30)
    try:
        yield original, descriptor, locator.path.read_bytes()
    finally:
        original.close()


def _promote(tmp_path: Path, sealed):
    from gf_training.rust_player_promotion import promote_collection

    source, descriptor, raw = sealed
    final = tmp_path / "hdd/catalog/run-1/collections/batch-000000"
    owner = promote_collection(
        source, directory=final, descriptor=descriptor, raw=raw,
        settings=settings(tmp_path / "hdd"), deadline=source.deadline,
        mount_root=tmp_path,
    )
    return final, owner


def test_returns_same_verified_hdd_files_and_final_catalog(tmp_path: Path, sealed) -> None:
    final, owner = _promote(tmp_path, sealed)
    source, descriptor, raw = sealed
    try:
        owner.recheck()
        assert owner.directory == final
        assert owner.raw == raw
        assert owner.database.path == final / DATABASE
        assert owner.database.identity.st_ino != source.identity.st_ino
        assert sha256((final / DATABASE).read_bytes()).hexdigest() == descriptor["database_sha256"]
        assert {p.name for p in final.iterdir()} == {DATABASE, owner.path.name}
        assert (owner.snapshot.st_dev, owner.snapshot.st_ino) == (
            owner.path.stat().st_dev, owner.path.stat().st_ino,
        )
        original_path = source.path
        source.close()
        original_path.unlink()
        with closing(PackedOriginals(
            owner.path, allow_pending=True, deadline=time.monotonic() + 30,
            max_owned_bytes=512 * 1024**2,
        )) as durable:
            assert durable.descriptor == descriptor
        with closing(sqlite3.connect(tmp_path / "hdd/catalog/catalog.sqlite3")) as catalog:
            assert catalog.execute("select database,state,seal_id,descriptor_sha256 from collections").fetchone() == (
                str(final / DATABASE), "sealed", descriptor["seal_id"], sha256(raw).hexdigest(),
            )
        assert descriptor["format"] == FORMAT
    finally:
        owner.close()


def test_normal_promotion_uses_pinned_copy_without_payload_audit(tmp_path: Path, sealed, monkeypatch) -> None:
    from gf_training import group_pack_db

    def unexpected(*args, **kwargs):
        pytest.fail("promotion re-read already sealed payloads")

    monkeypatch.setattr(group_pack_db, "verified_pack", unexpected)
    monkeypatch.setattr(OriginalFile, "hash", unexpected)
    _, owner = _promote(tmp_path, sealed)
    with closing(owner):
        owner.recheck()
        assert owner.descriptor["database_sha256"] == sealed[1]["database_sha256"]


@pytest.mark.parametrize("number", [errno.EIO, errno.ENOSPC])
def test_failed_copy_leaves_no_completed_destination_and_can_reuse_same_seal(
    tmp_path: Path, sealed, monkeypatch: pytest.MonkeyPatch, number: int,
) -> None:
    with monkeypatch.context() as nested:
        def fail_write(_fd, _buffer):
            raise OSError(number, os.strerror(number))

        nested.setattr(os, "write", fail_write)
        with pytest.raises(OSError) as failure:
            _promote(tmp_path, sealed)
        assert failure.value.errno == number
    final = tmp_path / "hdd/catalog/run-1/collections/batch-000000"
    assert not final.exists()
    assert not (tmp_path / "hdd/catalog/catalog.sqlite3").exists()
    assert list(final.parent.iterdir()) == []
    final, recovered = _promote(tmp_path, sealed)
    assert recovered.descriptor["seal_id"] == sealed[1]["seal_id"]
    recovered.close()


def test_independent_audit_detects_same_length_corruption_during_copy(
    tmp_path: Path, sealed, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gf_training.group_pack_db import metadata
    from gf_training.group_pack_resources import StorageBudget
    from gf_training.rust_ppo_pack import verify_saved_pack

    source, descriptor, raw = sealed
    with closing(sqlite3.connect(source.path.as_uri() + "?mode=ro", uri=True)) as db:
        logical_sha256 = metadata(db, sealed=True)["seal"]["logical_sha256"]
        (pack,) = db.execute("SELECT pack FROM groups").fetchone()
    body = source.path.read_bytes()
    assert body.count(pack) == 1
    offset = body.index(pack) + len(pack) - 1
    write = os.write
    corrupted = False

    def mutate(fd, buffer):
        nonlocal corrupted
        if not corrupted and bytes(buffer[:16]) == b"SQLite format 3\0":
            corrupted = True
            assert len(buffer) > offset
            buffer = bytearray(buffer)
            buffer[offset] ^= 1
        return write(fd, buffer)

    with monkeypatch.context() as copying:
        copying.setattr(os, "write", mutate)
        final, owner = _promote(tmp_path, sealed)
    with closing(owner):
        assert corrupted and (final / DATABASE).stat().st_size == len(body)
        assert owner.path.read_bytes() == raw
        evidence = {key: descriptor[key] for key in ("database_sha256", "database_bytes", "seal_id")}
        evidence.update(logical_sha256=logical_sha256, descriptor_sha256=sha256(raw).hexdigest())
        manifest_sha256 = next(row["sha256"] for row in descriptor["controls"] if row["name"] == "manifest.json")
        budget = StorageBudget(settings(tmp_path / "hdd"), source.deadline)
        args = {
            "run_id": descriptor["run_id"], "manifest_sha256": manifest_sha256,
            "deadline": source.deadline, "budget": budget,
        }
        assert verify_saved_pack(owner.path, evidence, **args, verify_hashes=False) == evidence
        with pytest.raises(ContractError, match="database checksum"):
            verify_saved_pack(owner.path, evidence, **args, verify_hashes=True)
    assert budget.used == 0


def test_stale_sealed_catalog_is_never_overwritten(tmp_path: Path, sealed) -> None:
    source, descriptor, _ = sealed
    conf = settings(tmp_path / "hdd")
    final = conf.db_root / "run-1/collections/batch-000000"
    old_seal = "00000000-0000-0000-0000-000000000001"
    catalog_update(conf, final / DATABASE, "run-1", "sealed", source.deadline, descriptor | {"seal_id": old_seal})
    with pytest.raises(ValueError, match="catalog"):
        _promote(tmp_path, sealed)
    with closing(sqlite3.connect(conf.db_root / "catalog.sqlite3")) as catalog:
        assert catalog.execute("select state, seal_id from collections").fetchone() == ("sealed", old_seal)
    assert not final.exists()


@pytest.mark.parametrize("missing", [DATABASE, "collection.pending.json"])
def test_catalog_row_cannot_admit_incomplete_collection(tmp_path: Path, sealed, missing: str) -> None:
    final, owner = _promote(tmp_path, sealed)
    descriptor_path = owner.path
    owner.close()
    (final / missing).unlink()
    with closing(sqlite3.connect(tmp_path / "hdd/catalog/catalog.sqlite3")) as catalog:
        assert catalog.execute("select state from collections").fetchall() == [("sealed",)]
    with pytest.raises(ValueError, match="physical collection namespace changed"):
        PackedOriginals(descriptor_path, allow_pending=True, deadline=time.monotonic() + 30,
                        max_owned_bytes=512 * 1024**2)


def test_existing_durable_batch_is_not_replaced(tmp_path: Path, sealed) -> None:
    final = tmp_path / "hdd/catalog/run-1/collections/batch-000000"
    final.mkdir(parents=True)
    (final / "sentinel").write_bytes(b"prior")
    with pytest.raises(FileExistsError):
        _promote(tmp_path, sealed)
    assert {p.name for p in final.iterdir()} == {"sentinel"}
    assert (final / "sentinel").read_bytes() == b"prior"


def test_promotion_uses_sqlite_only_for_catalog_and_does_not_sync(
    tmp_path: Path, sealed, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gf_training import rust_player_promotion as promotion

    copy, connect = promotion._copy, sqlite3.connect
    rename, catalog = os.rename, promotion.catalog_update
    observed = []

    def copy_database(*args, **kwargs):
        observed.append("copy")
        return copy(*args, **kwargs)

    def connect_catalog(database, *args, **kwargs):
        assert database == tmp_path / "hdd/catalog/catalog.sqlite3", f"unexpected SQLite open: {database}"
        observed.append("catalog-sqlite")
        return connect(database, *args, **kwargs)

    def unexpected_sync(fd):
        path = Path(os.readlink(f"/proc/self/fd/{fd}"))
        pytest.fail(f"explicit synchronization during staged promotion: {path}")

    def install(source, target, **kwargs):
        observed.append("rename:" + Path(target).name)
        return rename(source, target, **kwargs)

    def catalog_seal(*args, **kwargs):
        observed.append("catalog")
        return catalog(*args, **kwargs)

    monkeypatch.setattr(promotion, "_copy", copy_database)
    monkeypatch.setattr(sqlite3, "connect", connect_catalog)
    monkeypatch.setattr(promotion, "catalog_update", catalog_seal)
    monkeypatch.setattr(os, "fsync", unexpected_sync)
    monkeypatch.setattr(os, "rename", install)
    _, owner = _promote(tmp_path, sealed)
    owner.close()
    assert observed == [
        "copy", f"rename:{DATABASE}", "rename:collection.pending.json", "catalog", "catalog-sqlite",
    ]


def test_catalog_commit_then_pending_recheck_failure_retains_complete_descriptor(
    tmp_path: Path, sealed, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gf_training import rust_player_promotion as promotion

    catalog, recheck = promotion.catalog_update, promotion.PendingDescriptorOwner.recheck
    catalog_committed = False

    def catalog_seal(*args, **kwargs):
        nonlocal catalog_committed
        result = catalog(*args, **kwargs)
        catalog_committed = True
        return result

    def fail_final_recheck(owner):
        if catalog_committed:
            raise OSError(errno.EIO, "injected final pending recheck failure")
        return recheck(owner)

    monkeypatch.setattr(promotion, "catalog_update", catalog_seal)
    monkeypatch.setattr(promotion.PendingDescriptorOwner, "recheck", fail_final_recheck)
    with pytest.raises(OSError, match="final pending recheck"):
        _promote(tmp_path, sealed)
    assert catalog_committed
    _, descriptor, raw = sealed
    final = tmp_path / "hdd/catalog/run-1/collections/batch-000000"
    assert (final / "collection.pending.json").read_bytes() == raw
    assert sha256((final / DATABASE).read_bytes()).hexdigest() == descriptor["database_sha256"]


def test_wrong_copied_size_leaves_no_publication(
    tmp_path: Path, sealed, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gf_training import rust_player_promotion as promotion

    final = tmp_path / "hdd/catalog/run-1/collections/batch-000000"
    catalog = tmp_path / "hdd/catalog/catalog.sqlite3"
    copy = promotion._copy

    def copy_then_truncate(source, fd, deadline):
        copy(source, fd, deadline)
        os.ftruncate(fd, source.identity.st_size - 1)

    monkeypatch.setattr(promotion, "_copy", copy_then_truncate)
    with pytest.raises(ValueError, match="database size differs"):
        _promote(tmp_path, sealed)
    assert not final.exists() and not catalog.exists()
    assert list(final.parent.iterdir()) == []


def test_bad_descriptor_bytes_do_not_claim_final_directory(
    tmp_path: Path, sealed, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gf_training import rust_player_promotion as promotion

    final = tmp_path / "hdd/catalog/run-1/collections/batch-000000"
    raw = sealed[2]
    write = promotion._write

    def corrupt_descriptor(fd, data, deadline):
        if data is raw:
            data = bytes([data[0] ^ 1]) + data[1:]
        write(fd, data, deadline)

    with monkeypatch.context() as copying:
        copying.setattr(promotion, "_write", corrupt_descriptor)
        with pytest.raises(ValueError, match="does not match the exact pending seal"):
            _promote(tmp_path, sealed)
    assert not final.exists()
    assert not (tmp_path / "hdd/catalog/catalog.sqlite3").exists()
    assert list(final.parent.iterdir()) == []
    _, owner = _promote(tmp_path, sealed)
    with closing(owner):
        assert owner.path.read_bytes() == raw


def _rewrite_and_restore(path: Path) -> None:
    with path.open("r+b") as file:
        fd = file.fileno()
        info = os.fstat(fd)
        first = os.pread(fd, 1, 0)
        assert os.pwrite(fd, bytes([first[0] ^ 1]), 0) == 1
        assert os.pwrite(fd, first, 0) == 1
        os.utime(fd, ns=(info.st_atime_ns, info.st_mtime_ns - 1_000_000_000))


@pytest.mark.parametrize("affected", [DATABASE, "collection.pending.json"])
def test_staged_publication_rejects_rewrite_after_each_write(
    tmp_path: Path, sealed, monkeypatch: pytest.MonkeyPatch, affected: str,
) -> None:
    from gf_training import rust_player_promotion as promotion

    final = tmp_path / "hdd/catalog/run-1/collections/batch-000000"
    if affected == DATABASE:
        write = promotion._write
        raw = sealed[2]

        def rewrite_database_during_descriptor_write(fd, data, deadline):
            if data is raw:
                stage = next(final.parent.glob(".*.staging"))
                _rewrite_and_restore(stage / DATABASE)
            write(fd, data, deadline)

        monkeypatch.setattr(promotion, "_write", rewrite_database_during_descriptor_write)
    else:
        checked_directory = promotion._checked_directory

        def check_then_rewrite_descriptor(path, owner, device):
            checked_directory(path, owner, device)
            if path.name.endswith(".staging"):
                _rewrite_and_restore(path / affected)

        monkeypatch.setattr(promotion, "_checked_directory", check_then_rewrite_descriptor)
    with pytest.raises(ValueError, match="staged HDD file changed before publication"):
        _promote(tmp_path, sealed)
    assert not final.exists()
    assert not (tmp_path / "hdd/catalog/catalog.sqlite3").exists()
    assert list(final.parent.iterdir()) == []


def test_replaced_staged_name_is_not_installed_or_retired_as_owned(
    tmp_path: Path, sealed, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gf_training import rust_player_promotion as promotion

    final = tmp_path / "hdd/catalog/run-1/collections/batch-000000"
    checked_directory = promotion._checked_directory

    def check_then_replace_database(path, owner, device):
        checked_directory(path, owner, device)
        if path.name.endswith(".staging"):
            database = path / DATABASE
            database.rename(path / "displaced-original")
            database.write_bytes(b"foreign")

    monkeypatch.setattr(promotion, "_checked_directory", check_then_replace_database)
    # Cleanup refuses to retire the foreign name and preserves it for inspection.
    with pytest.raises(ValueError, match="foreign file in private HDD collection staging") as error:
        _promote(tmp_path, sealed)
    assert "staged HDD file changed before publication" in str(error.value.__context__)
    stage = next(final.parent.glob(".*.staging"))
    assert (stage / DATABASE).read_bytes() == b"foreign"
    assert not final.exists()
    assert not (tmp_path / "hdd/catalog/catalog.sqlite3").exists()


def test_final_database_mtime_must_match_the_staged_write(
    tmp_path: Path, sealed, monkeypatch: pytest.MonkeyPatch,
) -> None:
    final = tmp_path / "hdd/catalog/run-1/collections/batch-000000"
    rename = os.rename

    def install_then_rewrite(source, target, **kwargs):
        rename(source, target, **kwargs)
        if target == DATABASE:
            _rewrite_and_restore(final / DATABASE)

    monkeypatch.setattr(os, "rename", install_then_rewrite)
    with pytest.raises(ValueError, match="published database differs from copied HDD inode"):
        _promote(tmp_path, sealed)
    assert not (tmp_path / "hdd/catalog/catalog.sqlite3").exists()


def test_descriptor_rename_failure_cannot_publish_source(tmp_path: Path, sealed,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    rename = os.rename

    def fail_marker(source, target, **kwargs):
        if Path(target).name == "collection.pending.json":
            raise OSError(errno.EIO, "injected descriptor rename failure")
        return rename(source, target, **kwargs)

    monkeypatch.setattr(os, "rename", fail_marker)
    with pytest.raises(OSError, match="descriptor rename"):
        _promote(tmp_path, sealed)
    final = tmp_path / "hdd/catalog/run-1/collections/batch-000000"
    assert {path.name for path in final.iterdir()} == {DATABASE}
    assert not (tmp_path / "hdd/catalog/catalog.sqlite3").exists()


def test_workspace_released_only_after_original_workers_retire(tmp_path: Path) -> None:
    from gf_training.rust_player_collection import RustPlayerCollector

    work = tmp_path / "volatile"
    work.mkdir()
    (work / DATABASE).write_bytes(b"retained until join")
    info = work.stat()
    collector = object.__new__(RustPlayerCollector)
    collector._work = work, info.st_dev, info.st_ino
    collector._active_writer = SimpleNamespace(staging_input_retired=lambda: False)
    collector._matches = SimpleNamespace(_pending_http={})
    generator = SimpleNamespace(done=lambda: False)
    server = SimpleNamespace(stopped=True, drainers=[generator])
    collector._servers = {0: server}
    with pytest.raises(ContractError, match="original activity"):
        collector.retire_work()
    assert work.is_dir()

    collector._active_writer.staging_input_retired = lambda: True
    with pytest.raises(ContractError, match="original activity"):
        collector.retire_work()
    assert work.is_dir()

    generator.done = lambda: True
    collector.retire_work()
    assert not work.exists() and collector._work is None


def test_removed_tmpfs_is_refused_before_writer_or_simulator(tmp_path: Path) -> None:
    from gf_training.rust_player_collection import RustPlayerCollector

    collector = object.__new__(RustPlayerCollector)
    collector._work = None
    collector._matches = SimpleNamespace(_pending_http={})
    collector._servers = {}
    with pytest.raises(ContractError, match="admitted tmpfs"):
        collector._create_work(tmp_path, tmp_path.stat().st_dev + 1)
    assert collector._active_writer is None
    assert collector._work is not None and list(collector._work[0].iterdir()) == []
    collector.retire_work()
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def resource_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
) -> Iterator[bool]:
    from gf_simulator_client.performance_diagnostics import (
        DIRECTORY_ENV,
        OBSERVATION_ENV,
        PROFILE_ENV,
        host_diagnostics,
    )

    for key in (DIRECTORY_ENV, OBSERVATION_ENV, PROFILE_ENV):
        monkeypatch.delenv(key, raising=False)
    if request.param:
        directory = tmp_path / "diagnostics"
        directory.mkdir()
        monkeypatch.setenv(DIRECTORY_ENV, str(directory))
        monkeypatch.setenv(OBSERVATION_ENV, "resource-diagnostics-test")
    host_diagnostics.cache_clear()
    owner = host_diagnostics()
    assert (owner is not None) == request.param
    try:
        yield request.param
    finally:
        if owner is not None:
            owner.close()
        host_diagnostics.cache_clear()


@pytest.mark.parametrize("resource_diagnostics", [False, True], indirect=True)
def test_hpo_resource_diagnostics_require_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resource_diagnostics: bool,
) -> None:
    from gf_training.rust_player_learning import RustHpoOperations

    ops = object.__new__(RustHpoOperations)
    ops._ownership = SimpleNamespace(directory=tmp_path)
    ops._progress = None
    ops._gpu_samples = []
    ops.deadlines = lambda: {"term_bits": 2.0}
    plan = SimpleNamespace(linkage={"batch_id": "batch-000000"}, execution_deadline=1.0)
    collection = SimpleNamespace(writer=SimpleNamespace(_workspace_lease=None))
    writes = []

    async def collect(request, registry):
        assert (request, registry) == (plan, ops.registry)
        return collection

    def record(path, value, **options):
        assert resource_diagnostics
        writes.append((path, json.loads(canonical(value)), options))

    def require_debug():
        assert resource_diagnostics, "CUDA resource sampling is disabled"

    def unexpected_sync(_fd):
        pytest.fail("unexpected diagnostic synchronization")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(
        memory_allocated=lambda device: 12 + device, memory_reserved=lambda device: 32 + device,
    )))
    ops.admission = SimpleNamespace(require=require_debug, observation={"invocation_id": "invocation"})
    ops.collector = SimpleNamespace(collect=collect, _inventory=None, _source_control_charge=None)
    ops.registry = SimpleNamespace(service=SimpleNamespace(process_cuda_peaks=lambda: (16, 40)),
                                   policies={0: SimpleNamespace(_inference_backings=1, inference=SimpleNamespace(size=7))})
    ops.pool = (SimpleNamespace(_base_charge=3, budget=SimpleNamespace(limit=100, used=10, peak=20))
                if resource_diagnostics else None)
    ops.writer = SimpleNamespace(write=record)
    monkeypatch.setattr(os, "fsync", unexpected_sync)
    assert asyncio.run(ops.collect(plan, ops.registry)) is collection
    ops.sample_cuda("update-saved")

    retirement = tmp_path / "retirement"
    if not resource_diagnostics:
        assert not retirement.exists()
        assert not writes and not ops._gpu_samples
        return

    cuda_path = retirement / "cuda-invocation.json"
    assert [path for path, _, _ in writes] == [retirement / "accounting-batch-000000.json", cuda_path, cuda_path]
    assert writes[0][1] == {
        "schema_version": 1, "kind": "rust-player-source-accounting-v1", "phase": "sealed-before-source",
        "source_limit": 100, "source_used": 10, "source_peak": 20, "writer_holder_absent": True,
        "inventory_holder_absent": True, "static_context_absent": True, "pool_base": 3,
        "inference_bank_data_bytes": 7, "saved_metadata_bytes": 0,
    }
    assert writes[0][2] == {"deadline": 1.0, "immutable": True}
    assert writes[1][1]["kind"] == writes[2][1]["kind"] == "rust-player-process-cuda-metrics-v1"
    sample = {
        "allocated_bytes": 12, "reserved_bytes": 32, "process_peak_allocated_bytes": 16,
        "process_peak_reserved_bytes": 40, "captured_policy_backings": {"0": 1},
    }
    first = sample | {"phase": "collection-settled"}
    assert writes[1][1]["samples"] == [first]
    assert writes[2][1]["samples"] == [first, sample | {"phase": "update-saved"}]
    assert writes[1][2] == writes[2][2] == {"deadline": 2.0}


@pytest.mark.parametrize("resource_diagnostics", [True], indirect=True)
def test_hpo_accounting_failure_retires_unclaimed_durable_collection(
    tmp_path: Path, sealed, resource_diagnostics: bool,
) -> None:
    from gf_training.rust_player_collection import _ISSUER, RustCollectedBatch
    from gf_training.rust_player_learning import RustHpoOperations

    final, pending = _promote(tmp_path, sealed)
    closed = []
    registry = SimpleNamespace(pending=None, policies={})
    collector = SimpleNamespace(registry=registry, _inventory=None, _source_control_charge=None)
    plan = SimpleNamespace(output=tmp_path, linkage={"batch_id": "batch-000000"}, execution_deadline=pending.database.deadline)
    writer = SimpleNamespace(_workspace_lease=None)
    trajectory = SimpleNamespace(close=lambda: closed.append("trajectory"))
    collector.current = RustCollectedBatch(_ISSUER, collector, plan, writer, pending, "sha", "capture", "retirement",
                                           training=(trajectory,))

    async def collect(request, actual_registry):
        assert request is plan and actual_registry is registry
        return collector.current

    def fail_accounting(path, record, **kwargs):
        assert path.name == "accounting-batch-000000.json"
        assert record["phase"] == "sealed-before-source"
        raise OSError(errno.EIO, "injected pre-Source accounting failure")

    collector.collect = collect
    ops = object.__new__(RustHpoOperations)
    ops._ownership = SimpleNamespace(directory=tmp_path)
    ops._progress = None
    ops.registry, ops.collector = registry, collector
    ops.pool = SimpleNamespace(_base_charge=0, budget=SimpleNamespace(limit=10, used=0, peak=0))
    ops.writer = SimpleNamespace(write=fail_accounting)
    with pytest.raises(OSError, match="pre-Source accounting"):
        asyncio.run(ops.collect(plan, registry))
    assert registry.pending is None
    pending.recheck()
    ops.close_batch()
    assert pending.fd < 0 and pending.database.fd < 0
    assert closed == ["trajectory"] and collector.current._closed
    assert (final / "collection.pending.json").read_bytes() == sealed[2]
