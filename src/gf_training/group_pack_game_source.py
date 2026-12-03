"""Concrete corrected original Source owner over retained DB members and custody."""
from __future__ import annotations

import fnmatch
import sys
import traceback
from pathlib import Path
from typing import Any

from gf_common.artifacts import json_bound
from gf_common.domain import ContractError, Json, canonical, closed, digest, integer
from gf_common.group_pack import MAX_JSON, MIB, canonical_json, parse_json, safe_name
from gf_common.group_pack_game import checked_storage_binding, same_storage_custody
from gf_training.group_pack_pool import OriginalArtifactReader, PackedArtifactPool
from gf_training.group_pack_resources import StorageReservation, close_resources, retain_cleanup
from gf_training.group_pack_source import OriginalFile, PackedSource, _no_symlink_path, _stat_key
from gf_training.structured_source import _json, _SourceOwner

_AUDIT_REF_BYTES = sys.getsizeof((None,)) - sys.getsizeof(())
_AUDIT_PAIR_MEMBERS = frozenset({
    'native-terminal.json', 'player-1.jsonl', 'player-2.jsonl', 'replay-player-1.json', 'replay-player-2.json',
})


def parent_external_roots(state: Json) -> tuple[Path, ...]:
    from gf_common.group_pack_game import packed_state
    if not packed_state(state):
        return ()
    root = Path(state['effective_config']['storage']['db_root'])
    return (root / state['run_id'], root / 'catalog.sqlite3',
        root / 'catalog.sqlite3-wal', root / 'catalog.sqlite3-shm', root / 'catalog.sqlite3-journal')


class PackedSourceOwner(_SourceOwner):
    def __init__(self, directory: Path, settings: Any, deadline: float, *, storage_binding: Json,
                 max_owned_bytes: int, extra_owned_bytes: int = 0,
                 storage_limit: int | None = None, pool: PackedArtifactPool | None = None,
                 expected_descriptor_root: Path | None = None,
                 _issued_pending: Any = None, _final_parent: Any = None) -> None:
        checked_storage_binding(storage_binding)
        if _issued_pending is not None:
            from gf_training.card_instance_final_validation import _IssuedFinalValidationCollection
            if type(_issued_pending) is not _IssuedFinalValidationCollection or _issued_pending._context is None:
                raise ContractError('SAME actual issued packed final collection required')
            context = _issued_pending._context
            _issued_pending.require(context)
            if context._parent is not _final_parent or context._output != directory.absolute():
                raise ContractError('pending packed Source differs from SAME actual parent/context')
        if _final_parent is not None:
            from gf_training.card_instance_formal import FormalGameParent
            slot = getattr(_final_parent, '_packed_final_originals', None)
            if type(_final_parent) is not FormalGameParent or slot is None or slot.owner is not self:
                raise ContractError('actual parent must preown this final original wrapper before effects')
            _final_parent.require_active()
        elif _issued_pending is not None:
            raise ContractError('pending packed Source requires actual parent-owned originals')
        self._issued_pending = _issued_pending
        self._locator_name = 'collection.locator.json' if _issued_pending is None else 'collection.locator.json.tmp'
        self.root, self.settings, self.deadline = directory.absolute(), settings, deadline
        self.limit = min(max_owned_bytes, settings.memory_budget_mib * 1024**2,
                         storage_limit or max_owned_bytes)
        self.extra_owned_bytes = extra_owned_bytes
        self.used = 0
        self.files: Json = {}
        self.inventories: list[Any] = []
        self._cleanup_children: list[Any] = []
        self._closed = False
        self._owns_pool = pool is None
        self.pool = pool or PackedArtifactPool(max_owned_bytes=self.limit, deadline=deadline)
        if type(self.pool) is not PackedArtifactPool or self.pool.budget.limit > self.limit:
            raise ContractError('same bounded concrete original pool required')
        self.locator: OriginalFile | None = None
        self.artifacts: PackedSource | None = None
        self._charge_bytes = 0
        self._control_object_charge = 0
        self._retained_metadata_bytes = 0
        self._charge_uncertain = False
        self._acquisition_state = 'unattempted'
        self._release_state = 'unattempted'
        self._failure: BaseException | None = None
        try:
            self.charge(extra_owned_bytes + 65536)
            self.directory_identity = _no_symlink_path(self.root).stat()
            self.locator = OriginalFile(self.root / self._locator_name, deadline)
            self.charge(32 * self.locator.identity.st_size + 65536)
            value = closed(parse_json(self.locator.read(MAX_JSON)),
                {'format', 'schema_version', 'descriptor', 'descriptor_sha256'})
            if (value['format'] != 'sqlite-group-pack-locator-v1'
                    or type(value['schema_version']) is not int or value['schema_version'] != 1
                    or type(value['descriptor']) is not str or not Path(value['descriptor']).is_absolute()):
                raise ContractError('explicit original collection locator required')
            descriptor = Path(value['descriptor'])
            if expected_descriptor_root is not None and descriptor.parent != expected_descriptor_root.absolute():
                raise ContractError('packed locator targets foreign parent batch root')
            self.artifacts = PackedSource(descriptor, deadline=deadline,
                max_owned_bytes=self.limit, pool=self.pool, _allow_pending=_issued_pending is not None)
            originals = self.artifacts._originals
            if (originals.descriptor is None or originals.descriptor['publication'] != ('pending' if _issued_pending is not None else 'published')
                    or originals.descriptor_file is None or originals.descriptor_file.sha256 != value['descriptor_sha256']):
                raise ContractError('original locator/descriptor hash mismatch')
            self.reader = OriginalArtifactReader(self.artifacts, self.read_raw, self.charge, self.root)
            self._entries = {m['name']: m for m in self.artifacts._index['members']}
            self._entries.update({c['name']: c for c in self.artifacts._index['controls']})
            self.finalize()
        except BaseException as error:
            retain_cleanup(self, error)
            try:
                self.close()
            except BaseException as cleanup:  # noqa: BLE001 -- actual owner retained on failure.
                error.add_note('packed Source cleanup: ' + str(cleanup))
            raise

    def check(self) -> None:
        super().check()
        if self._closed:
            raise RuntimeError('packed original Source closed')
        if self._failure is not None:
            raise self._failure

    def charge(self, size: int) -> None:
        self.check()
        budget = self.pool.budget
        # The same local account is exclusive through the effect evidence check.
        with budget._condition:
            before = budget.used
            self._acquisition_state = 'attempting'
            try:
                budget.acquire(size, self.deadline)
            except BaseException as error:
                self._remember_account_failure(error)
                raise
            finally:
                if budget.used == before + size:
                    self._charge_bytes += size
                    self.used += size
                    self._acquisition_state = 'admitted'
                elif budget.used == before:
                    self._acquisition_state = 'no-effect'
                else:
                    self._charge_uncertain = True
                    self._acquisition_state = 'uncertain'
            if self._acquisition_state != 'admitted':
                admission_error = ContractError('packed wrapper admission lacks exact same-account evidence')
                self._remember_account_failure(admission_error)
                raise admission_error

    def _remember_account_failure(self, error: BaseException) -> None:
        self._failure = self._failure or error
        retain_cleanup(self, error)
        vars(self._failure)['cleanup_owner'] = self

    def _release_charge(self, size: int) -> None:
        if self._charge_uncertain:
            error = self._failure or ContractError('packed wrapper account remains uncertain')
            self._remember_account_failure(error)
            raise error
        if not size:
            return
        budget = self.pool.budget
        with budget._condition:
            before = budget.used
            self._release_state = 'attempting'
            try:
                budget.release(size)
            except BaseException as error:
                self._remember_account_failure(error)
                raise
            finally:
                if budget.used == before - size:
                    self._charge_bytes -= size
                    self._release_state = 'refunded'
                elif budget.used == before:
                    self._release_state = 'held'
                else:
                    self._charge_uncertain = True
                    self._release_state = 'uncertain'
            if self._release_state != 'refunded':
                refund_error = ContractError('packed wrapper refund lacks exact same-account evidence')
                self._remember_account_failure(refund_error)
                raise refund_error

    def _safe(self, path: Path) -> None:
        if not path.is_relative_to(self.root):
            raise ContractError('foreign logical source path')
        safe_name(path.relative_to(self.root).as_posix())

    def contains(self, path: Path) -> bool:
        self._safe(path)
        return path.relative_to(self.root).as_posix() in self._entries

    def member_identity(self, name: str) -> Json:
        assert self.artifacts is not None
        entry = self._entries[name]
        group = entry.get('group_id')
        return {'format': 'packed-member-v1', 'database_sha256': self.storage['database_sha256'],
            'group_id': group, 'pack_sha256': self.artifacts._groups[group]['sha256'] if group is not None else None,
            'name': name, 'offset': entry.get('offset'), 'length': entry.get('length', entry.get('bytes')),
            'sha256': entry['sha256']}

    def read(self, path: Path) -> bytes:
        """Generic original read retains its existing JSON/decode allowance."""
        return self._read_original(path, decode=True)

    def read_raw(self, path: Path) -> bytes:
        """Journal/column bytes only; their parser admits its own live graphs."""
        return self._read_original(path, decode=False)

    def object(self, path: Path) -> Json:
        value = super().object(path)
        assert self.artifacts is not None
        name = path.relative_to(self.root).as_posix()
        if name in self.artifacts._controls:
            # The caller may retain every successful exported parsed graph.
            # Preserve its already acquired decode charge, including repeats.
            self._control_object_charge += 32*self._entries[name]['bytes']+65536
        return value

    def _read_original(self, path: Path, *, decode: bool) -> bytes:
        self.check()
        self._safe(path)
        name = path.relative_to(self.root).as_posix()
        entry = self._entries[name]
        size = entry.get('length', entry.get('bytes'))
        if size > self.settings.max_source_file_mib * 1024**2:
            raise ContractError('bounded original logical file required')
        # Each read's immutable raw bytes/aliases remain conservatively held
        # through actual graph retirement or close. Never deduplicate a second
        # live read/parse by filename; only stable evidence metadata is shared.
        self.charge((32 if decode else 2) * size + 65536)
        assert self.artifacts is not None
        if name in self.artifacts._member_groups:
            with self.artifacts.borrow_group(self.artifacts._member_groups[name]) as loan:
                raw = loan.read(name)
        else:
            raw = self.artifacts.read(name)
        self._remember_entry(name)
        return raw

    def _remember_entry(self, name: str) -> Json:
        if name not in self.files:
            # Reserve the actual stable identity/evidence graph BEFORE creating
            # it. The constructor already admitted and validated the complete
            # index; this additional map has its own retained metadata charge.
            self.charge(2048 + 32 * len(name))
            identity = self.member_identity(name)
            self.files[name] = {'sha256': identity['sha256'], 'bytes': identity['length'], 'identity': identity}
        return self.files[name]

    def remember_inventory_entry(self, name: str, size: int, checksum: str) -> None:
        self.check()
        self._safe(self.root / name)
        integer(size, 0)
        if size > self.settings.max_source_file_mib * 1024**2:
            raise ContractError('bounded original logical file required')
        original = self._entries.get(name)
        if (original is None or original.get('length', original.get('bytes')) != size
                or original['sha256'] != checksum):
            raise ContractError('original packed inventory hash/size/name mismatch')
        # This is the SAME constructor-validated DB/Pack/member index, not fresh
        # SQL or caller-supplied evidence. Finalize still checks actual originals.
        self._remember_entry(name)

    def remember(self, path: Path, identity: Any, checksum: str) -> None:
        self.check()
        self._safe(path)
        name = path.relative_to(self.root).as_posix()
        expected = self._remember_entry(name)
        if canonical(identity) != canonical(expected['identity']) or checksum != expected['sha256']:
            raise ContractError('packed logical identity differs from original member')

    def _inventory_names(self, pattern: str, *, retain: bool) -> tuple[str, ...]:
        self.check()
        assert self.artifacts is not None
        names = tuple(name for name in self.artifacts.names()
            if pattern == '**/*' or fnmatch.fnmatchcase(name, pattern))
        if retain:
            self.charge(512 + sum(512 + 4 * len(name) for name in names))
        return names

    def _collection_index(self, manifest: Json) -> tuple[Json, Json, Json]:
        assert self.artifacts is not None
        index = self.artifacts._index
        groups = {row['group_id']: row for row in index['groups']}
        episodes = {row['episode_id']: row for row in index['episodes']}
        expected_episodes = {row['episode_id']: row for row in manifest['episodes']}
        expected_groups = {group['episodes'][0]['episode_id'] for group in manifest['schedule']}
        if set(groups) != expected_groups or set(episodes) != set(expected_episodes):
            raise ContractError('packed group/episode index differs from original complete schedule')
        episode_groups = {spec['episode_id']: group['episodes'][0]['episode_id']
                          for group in manifest['schedule'] for spec in group['episodes']}
        for row in index['members']:
            prefix = row['name'].split('/')[0]
            if prefix in episode_groups and row['group_id'] != episode_groups[prefix]:
                raise ContractError('packed own episode member belongs to a different group')
        return groups, episodes, expected_episodes

    def validate_index(self, manifest: Json) -> None:
        groups, episodes, expected_episodes = self._collection_index(manifest)
        native_eval = manifest.get("schema_version") == 8 and manifest.get("collection_role") == "hpo-evaluation"
        for schedule, health in zip(manifest['schedule'], manifest['groups'], strict=True):
            group_id = schedule['episodes'][0]['episode_id']
            expected_group = ({"seed": schedule["seed"], "episode_ids": [
                spec["episode_id"] for spec in schedule["episodes"]]} if native_eval else health)
            if canonical(groups[group_id]['record']) != canonical(expected_group):
                raise ContractError('packed group index differs from original group health')
            for spec in schedule['episodes']:
                name = spec['episode_id']
                original = expected_episodes[name]
                row = episodes[name]
                if native_eval:
                    original_terminal = self.object(self.root / name / "native-terminal.json")
                    terminal = original_terminal["report"]
                    observations = original_terminal["terminal_observations"]
                    shared_slot = next(slot for slot in health["shared_slots"] if slot["slot_id"] == name)
                    if (terminal["episode"] != name or terminal["game"] != original["game_id"]
                            or terminal["end_kind"] != original["end_kind"] or terminal["error"] != original["failure"]
                            or terminal["outcome"] != original["outcome"] or terminal["decisions"] != original["decisions"]
                            or terminal["shared_slot"] != shared_slot or terminal["inference_released"] is not True
                            or len(observations) != 2
                            or any(view["first_player"] != original["first_player"] for view in observations)):
                        raise ContractError("native archived terminal differs from the original actor and result")
                    expected_record = terminal
                else:
                    expected_record = {key: original[key] for key in ('end_kind', 'failure')}
                if (row['group_id'] != group_id or row['game_id'] != original['game_id']
                        or canonical(row['record']) != canonical(expected_record)):
                    raise ContractError('packed episode index differs from original result')

    @staticmethod
    def _audit_json(value: Json, staged: StorageReservation) -> bytes:
        # Use the Source's existing JSON graph allowance through serialization;
        # only the resulting byte object remains when the encoder returns.
        encoded_bound = json_bound(value)
        previous = staged.size
        staged.resize(previous + 32 * encoded_bound + sys.getsizeof(b''))
        raw = canonical_json(value, limit=encoded_bound)
        staged.resize(previous + sys.getsizeof(raw))
        return raw

    def _audit_pair_snapshot(
        self, group_id: str, ids: tuple[str, ...], staged: StorageReservation,
    ) -> tuple[tuple[str, bytes], ...]:
        assert self.artifacts is not None
        source = self.artifacts
        with self.borrow_group(group_id) as loan:
            names = loan.names()
            count = len(names) + len(ids)
            # The staged list and final tuple coexist during the transfer.
            staged.resize(staged.size + sys.getsizeof([]) + sys.getsizeof(())
                          + count * (sys.getsizeof((None, None)) + 3 * _AUDIT_REF_BYTES))
            members: list[tuple[str, bytes]] = []
            for name in names:
                episode, _, leaf = name.partition('/')
                if not (leaf.endswith('.columns') or (episode in ids and leaf in _AUDIT_PAIR_MEMBERS)):
                    continue
                raw = loan.read(name)
                if len(raw) > self.settings.max_source_file_mib * MIB:
                    raise ContractError('bounded original Eval8 Pack member required')
                # Copy before the actual loan ends. Its cache and the detached
                # input own different allocations during this handoff.
                staged.resize(staged.size + sys.getsizeof(raw))
                members.append((name, memoryview(raw).tobytes()))
            for episode_id in ids:
                name = f'{episode_id}/result.json'
                self._safe(self.root / name)
                if (name not in source._controls
                        or source._controls[name]['bytes'] > self.settings.max_source_file_mib * MIB):
                    raise ContractError('bounded original Eval8 result control required')
                # PackedSource.read verifies and funds the actual control bytes.
                members.append((name, source.read(name)))
        return tuple(members)

    def audit_eval8_pairs(self, manifest: Json, *, workers: int) -> int:
        """Run joined Rust checks on bounded immutable snapshots of original pairs."""
        from gf_training.native_backend import require_native_eval8_audit

        integer(workers, 1)
        if manifest.get('schema_version') != 8 or manifest.get('collection_role') != 'hpo-evaluation':
            raise ContractError('Rust pair audit requires Native Eval8 originals')
        audit = require_native_eval8_audit()
        groups, index_episodes, episodes = self._collection_index(manifest)
        if not groups:
            raise ContractError('complete original Eval8 pairs required')
        require_journals = {f'{name}/player-{seat}.jsonl' for name in episodes for seat in (1, 2)}
        require_replays = {f'{name}/replay-player-{seat}.json' for name in episodes for seat in (1, 2)}
        if (set(self.inventory('*/player-*.jsonl')) != require_journals
                or self.inventory('*/player-*.partial.jsonl')
                or set(self.inventory('*/result.json')) != {f'{name}/result.json' for name in episodes}
                or set(self.inventory('*/replay-player-*.json')) != require_replays):
            raise ContractError('incomplete original Eval8 journal/result/replay inventory')
        column_count = len(self.inventory('*/*.columns'))
        budget = self.pool.budget
        width = min(workers, len(groups))
        with budget.reserve(0) as static:
            shared = self._audit_json({
                'run_id': manifest['run_id'], 'actions': manifest['config']['actions'],
                'policy_bindings': manifest['policy_bindings'], 'neural_inputs': manifest['neural_inputs'],
            }, static)
            try:
                plans = zip(manifest['schedule'], manifest['groups'], manifest['runtime_evidence'], strict=True)
                accepted = referenced_columns = 0
                for offset in range(0, len(groups), width):
                    count = min(width, len(groups) - offset)
                    window_bytes = 2 * sys.getsizeof([]) + sys.getsizeof(()) + 5 * count * _AUDIT_REF_BYTES
                    with budget.reserve(window_bytes) as staged:
                        pairs: list[tuple[bytes, tuple[tuple[str, bytes], ...]]] = []
                        group_ids: list[str] = []
                        ctx = None
                        try:
                            for _ in range(count):
                                group, health, runtime = next(plans)
                                ids = tuple(spec['episode_id'] for spec in group['episodes'])
                                staged.resize(staged.size + sys.getsizeof((None, None)))
                                ctx = self._audit_json({
                                    'group': group, 'group_health': health, 'runtime_evidence': runtime,
                                    'episodes': [episodes[name] for name in ids],
                                    'index_group': groups[ids[0]]['record'],
                                    'index_episodes': [index_episodes[name] for name in ids],
                                }, staged)
                                group_ids.append(ids[0])
                                pairs.append((ctx, self._audit_pair_snapshot(ids[0], ids, staged)))
                                ctx = None
                            assert self.artifacts is not None
                            self.artifacts.evict_group()
                            verified, referenced = self._audit_eval8_window(audit, shared, group_ids, pairs)
                            accepted += verified
                            referenced_columns += referenced
                        except BaseException as error:
                            # Rust joins before returning. Drop any staged aliases
                            # held by already unwound frames before refunding.
                            traceback.clear_frames(error.__traceback__)
                            raise
                        finally:
                            ctx = None
                            pairs.clear()
                            group_ids.clear()
                if referenced_columns != column_count:
                    raise ContractError('missing original Eval8 candidate sidecar evidence')
                if accepted != sum(episode['decisions'] for episode in episodes.values()):
                    raise ContractError('native Eval8 accepted count differs from original terminal results')
                self.check()
                self.pool.check()
                return accepted
            finally:
                del shared

    def _audit_eval8_window(
        self, audit: Any, shared: bytes, group_ids: list[str],
        pairs: list[tuple[bytes, tuple[tuple[str, bytes], ...]]],
    ) -> tuple[int, int]:
        from gf_training.preparation import ResourceLimit

        self.check()
        self.pool.check()
        budget = self.pool.budget
        with budget._condition:
            scratch = budget.limit - budget.used
            if scratch <= 0:
                raise ResourceLimit('shared Source budget cannot admit native Eval8 work')
            grant = budget.reserve(scratch)
        raw = facts = None
        row: Json | None = None
        expected: list[str] | None = None
        try:
            raw = audit(shared, tuple(pairs), len(pairs), scratch, self.settings.max_source_file_mib * MIB,
                        self.settings.max_record_mib * MIB, min(self.deadline, self.pool.deadline))
            self.check()
            self.pool.check()
            # All Rust workers have joined, so the actual reply replaces their
            # scratch inside the same grant while Python checks compact facts.
            if type(raw) is not bytes or 32 * len(raw) + sys.getsizeof(raw) > scratch:
                raise ResourceLimit('native Eval8 reply exceeds admitted scratch')
            facts = _json(raw)
            if type(facts) is not list or len(facts) != len(pairs):
                raise ContractError('incomplete native Eval8 pair facts')
            accepted = referenced = 0
            for group_id, (_, members), fact in zip(group_ids, pairs, facts, strict=True):
                row = closed(fact, {'group_id', 'accepted_decisions', 'candidate_names'})
                expected = sorted(name for name, _ in members if name.endswith('.columns'))
                if row['group_id'] != group_id or row['candidate_names'] != expected:
                    raise ContractError('native Eval8 pair or candidate evidence differs from staged originals')
                # The verified physical index guarantees globally unique member names.
                referenced += len(expected)
                accepted += integer(row['accepted_decisions'], 0)
            return accepted, referenced
        except BaseException as error:
            traceback.clear_frames(error.__traceback__)
            raise
        finally:
            raw = facts = row = fact = expected = None
            grant.close()

    def retire_decoded(self, *, retained_bytes: int = 0) -> None:
        """Refund retired graphs only, preserving all exported control metadata."""
        if self._failure is not None:
            raise self._failure
        integer(retained_bytes, 0)
        integer(self._control_object_charge, 0)
        integer(self._retained_metadata_bytes, 0)
        pinned = max(self._retained_metadata_bytes, retained_bytes)
        retained = max(65536 + 1024 * len(self.files) + sum(len(str(k)) * 32 for k in self.files),
            pinned+self._control_object_charge)
        if retained > self._charge_bytes:
            raise ContractError('remaining packed metadata exceeds SAME held graph charge')
        # A later borrower cannot retire metadata exported by an earlier Source.
        # Validate first; retain this floor even if the ensuing refund is uncertain.
        self._retained_metadata_bytes = pinned
        self._release_charge(self._charge_bytes-retained)

    def borrow_group(self, group_id: str) -> Any:
        assert self.artifacts is not None
        return self.artifacts.borrow_group(group_id)

    @property
    def storage(self) -> Json:
        self.check()
        assert self.artifacts is not None and self.locator is not None
        originals = self.artifacts._originals
        descriptor = originals.descriptor
        assert originals.descriptor_file is not None and originals.database_file is not None
        return {'format': 'sqlite-group-pack-v1', 'locator_sha256': self.locator.sha256,
            'descriptor_sha256': originals.descriptor_file.sha256,
            'database_sha256': originals.database_file.sha256,
            'seal_id': descriptor['seal_id'], 'logical_sha256': originals.validated['seal']['logical_sha256']}

    @property
    def custody(self) -> Json:
        self.check()
        assert self.artifacts is not None and self.locator is not None
        originals = self.artifacts._originals
        files: list[Json] = [{'role': role, 'path': str(file.path), 'sha256': file.sha256,
            'identity': list(_stat_key(file.identity))} for role, file in (
                ('locator', self.locator), ('descriptor', originals.descriptor_file),
                ('database', originals.database_file), ('predecessor', originals.predecessor_file)) if file is not None]
        directories: list[Json] = [{'path': str(path), 'device': value.st_dev, 'inode': value.st_ino}
            for path, value in ((self.root, self.directory_identity), (originals.directory, originals.directory_identity))]
        content = {'recipe': 'packed-original-custody-v2', 'files': sorted(files, key=lambda row: row['path']),
            'directories': sorted(directories, key=lambda row: row['path'])}
        return {**content, 'fingerprint': digest(content)}

    def require_custody(self, custody: Json) -> None:
        self.finalize()
        if not same_storage_custody(self.storage, custody, self.storage, self.custody):
            raise ContractError('persisted packed original custody changed')

    def finalize(self) -> None:
        self.check()
        if self._issued_pending is not None:
            context = self._issued_pending._context
            if context is None:
                raise ContractError('pending packed final issued context retired')
            self._issued_pending.require(context)
        if self.locator is not None:
            self.locator.recheck()
        current = _no_symlink_path(self.root).stat()
        if (current.st_dev, current.st_ino) != (self.directory_identity.st_dev, self.directory_identity.st_ino):
            raise ContractError('original packed envelope directory changed')
        seen = False
        with __import__('os').scandir(self.root) as entries:
            for entry in entries:
                self.check()
                if seen or entry.name != self._locator_name or not entry.is_file(follow_symlinks=False):
                    raise ContractError('original packed envelope namespace changed')
                seen = True
        if not seen:
            raise ContractError('original packed envelope locator missing')
        if self.artifacts is not None:
            self.artifacts.recheck()

    def close(self, *, _audit_hold: Any = None, _audit_owner: Any = None) -> None:
        if self._closed:
            return
        if _audit_hold is None and _audit_owner is None:
            self.pool.require_terminal_close()
        elif self._owns_pool:
            raise RuntimeError('only an actual borrowed verifier may exempt its outer hold')
        else:
            self.pool._require_borrowed_verifier_close(_audit_hold, _audit_owner)
        if self.artifacts is not None and self.artifacts._loans:
            raise RuntimeError('cannot close a Source with live group loans')
        close_resources(self, [self.artifacts, self.locator])
        if self._charge_uncertain:
            # Validate existing uncertainty before retiring the independent pool
            # base. The zero amount cannot refund any wrapper reservation.
            self._release_charge(0)
        if self._owns_pool:
            try:
                self.pool.close()
            except BaseException as error:
                # This enclosing owner still funds the wrapper metadata. Its
                # SAME pool retains every nested cleanup capability and base
                # refund effect receipt, including a release-before-error.
                self._failure = self._failure or error
                vars(error)['cleanup_owner'] = self
                raise
        getattr(self, '_entries', {}).clear()
        self.files.clear()
        self.inventories.clear()
        self._release_charge(self._charge_bytes)
        self._control_object_charge = 0
        self._retained_metadata_bytes = 0
        self._closed = True


class PackedBatchCustody:
    """SAME original batch retained through callback, projection and precommit."""
    def __init__(self, owner: PackedSourceOwner) -> None:
        if type(owner) is not PackedSourceOwner:
            raise TypeError('concrete original Source owner required')
        self.owner = owner
        self.scans: list[Any] = []
        self.retired = False
        self.frozen_proof: bytes | None = None

    def borrow(self, scan: Any) -> PackedSourceOwner:
        if self.retired:
            raise ContractError('packed batch custody already retired')
        if scan not in self.scans:
            self.scans.append(scan)
        if scan._packed_pool is not None and scan._packed_pool is not self.owner.pool:
            raise ContractError('scan cannot borrow a second packed session pool')
        scan._packed_pool = self.owner.pool
        scan._owns_packed_pool = False
        scan.admit_pool_controls()
        scan._packed_owners[self.owner.root] = self.owner
        scan._packed_borrows[self.owner.root] = self
        return self.owner

    def release(self, scan: Any) -> None:
        scan._packed_owners.pop(self.owner.root, None)
        scan._packed_borrows.pop(self.owner.root, None)
        if scan in self.scans:
            self.scans.remove(scan)

    def prepare(self, proof: Json) -> None:
        if self.retired:
            raise ContractError('packed custody cannot prepare twice')
        self.owner.pool.require_terminal_close()
        self.owner.finalize()
        if not same_storage_custody(proof['storage'], proof['custody'], self.owner.storage, self.owner.custody):
            raise ContractError('prepared proof differs from SAME original custody')
        frozen = canonical(proof).encode()
        # Close every historical original admitted by these SAME scans before
        # the batch's pool/FD retirement. Physical lineage graphs remain charged.
        for scan in tuple(self.scans):
            scan.close_packed_originals(exclude=self.owner.root)
        self.owner.close()
        for scan in tuple(self.scans):
            self.release(scan)
        self.frozen_proof = frozen
        self.retired = True

    def close(self) -> None:
        if self.retired:
            return
        self.owner.pool.require_terminal_close()
        primary: BaseException | None = None
        try:
            self.owner.finalize()
        except BaseException as error:  # noqa: BLE001 -- recheck cannot suppress actual FD retirement.
            primary = error
        cleanup_error: BaseException | None = None
        for scan in tuple(self.scans):
            try:
                scan.close_packed_originals(exclude=self.owner.root, recheck=False)
            except BaseException as cleanup:  # noqa: BLE001 -- attempt independent scans and the actual batch.
                cleanup_error = cleanup_error or cleanup
        try:
            self.owner.close()
        except BaseException as cleanup:  # noqa: BLE001 -- retain the SAME actual cleanup owner.
            cleanup_error = cleanup_error or cleanup
        if cleanup_error is not None:
            failure = primary or cleanup_error
            failure.__dict__['cleanup_owner'] = self
            if primary is not None:
                primary.add_note('packed original close: ' + str(cleanup_error))
                raise primary from cleanup_error
            raise failure
        for scan in tuple(self.scans):
            self.release(scan)
        self.retired = True
        if primary is not None:
            raise primary
