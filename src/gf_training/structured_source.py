"""Original collection3/4 + journal5 structural components, never Source authority.

No active Torch/runtime/hardware/producer validation happens here. Whole-parent
Generation2 authorization remains a separate required stage for owned ingestion.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import os
import re
import stat
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from gf_common.action_contract import require_qualified_contract
from gf_common.candidate_columns import validate_descriptor
from gf_common.domain import (
    CATALOG_META,
    END_PROJECTION_VERSION,
    POLICY_INPUT_VERSION,
    REVIEWED_SPEC_HASHES,
    SIMULATOR_REVISION,
    ContractError,
    Json,
    canonical,
    closed,
    digest,
    group_health_failures,
    integer,
)
from gf_common.preprocessing import PreparationConfig, preparation_config
from gf_common.structured import ActionConfigV2, action_config_v2
from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT
from gf_common.validation import projected_abort_kind, reconcile_replay, replay_closure
from gf_models.sharded_arrays import _pairs
from gf_models.structured_binding import (
    check_input_binding,
    input_binding,
    recorded_options_v2,
    recorded_policy_label,
)
from gf_models.structured_config import InferenceBindingV2, recorded_model_config_v2
from gf_training.candidate_storage import (
    _bounded_hash,
    _identity,
    _open_regular,
    candidate_basename,
)
from gf_training.preparation import ResourceLimit
from gf_training.structured_journal import STRUCTURED_FEATURE_VERSION, read_structured_journal
from gf_training.structured_rollout import EpisodeRecords, _owned_bytes


@dataclass(frozen=True)
class ComponentEpisode:
    episode_id: str
    viewer: int
    model_id: str
    model_version: str
    records: EpisodeRecords


@dataclass(frozen=True)
class ComponentCollection:
    directory: Path
    episodes: tuple[ComponentEpisode, ...]
    _manifest: bytes
    _proof: bytes

    @property
    def manifest(self) -> Json:
        return json.loads(self._manifest)

    @property
    def proof(self) -> Json:
        return json.loads(self._proof)


def _json(raw: bytes) -> Any:
    return json.loads(raw, object_pairs_hook=_pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ContractError('nonfinite source JSON')))


def _name(value: Any) -> str:
    if type(value) is not str or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,199}', value) is None or value in ('.', '..'):
        raise ContractError('unsafe original episode path')
    return value


class _SourceOwner:
    def __init__(self, directory: Path, settings: PreparationConfig, deadline: float, *, extra_owned_bytes: int = 0,
                 max_owned_bytes: int | None = None) -> None:
        self.root, self.settings, self.deadline = directory.absolute(), settings, deadline
        self.limit = settings.memory_budget_mib * 1024**2
        if max_owned_bytes is not None:
            integer(max_owned_bytes, 1, 12 * 1024**3)
            self.limit = min(self.limit, max_owned_bytes)
        integer(extra_owned_bytes, 0, self.limit)
        self.extra_owned_bytes = extra_owned_bytes
        self.used = extra_owned_bytes
        self.files: Json = {}
        self.inventories: list[tuple[str, tuple[str, ...]]] = []
        self._safe(self.root)

    def check(self) -> None:
        if time.monotonic() >= self.deadline:
            raise TimeoutError('structured source deadline')

    def charge(self, size: int) -> None:
        self.check()
        integer(size, 0)
        if self.used + size > self.limit:
            raise ResourceLimit('structured original-source reservation exhausted before decoding')
        self.used += size

    def _safe(self, path: Path) -> None:
        if not path.is_relative_to(self.root):
            raise ContractError('foreign source path')
        for parent in (path, *path.parents):
            value = parent.lstat()
            if stat.S_ISLNK(value.st_mode):
                raise ContractError('symlink in original source')
            if parent == self.root:
                break

    def read(self, path: Path) -> bytes:
        self.check()
        self._safe(path)
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or before.st_size > self.settings.max_source_file_mib * 1024**2:
            raise ContractError('bounded regular original source required')
        self.charge(32 * before.st_size + 65536)
        with _open_regular(path, before.st_size) as source:
            actual = source_stat = os.fstat(source.fileno())
            if _identity(actual) != _identity(before):
                raise ContractError('source replaced after admission')
            raw = source.read(before.st_size + 1)
            after = os.fstat(source.fileno())
            if _identity(actual) != _identity(after) or len(raw) != before.st_size:
                raise ContractError('source changed during read')
        self._safe(path)
        if _identity(path.lstat()) != _identity(source_stat):
            raise ContractError('source path changed during read')
        self.remember(path, _identity(source_stat), hashlib.sha256(raw).hexdigest())
        return raw

    def remember(self, path: Path, identity: tuple[int, ...], checksum: str) -> None:
        name = path.relative_to(self.root).as_posix()
        entry = {'sha256': checksum, 'bytes': identity[2], 'identity': list(identity)}
        if name in self.files and self.files[name] != entry:
            raise ContractError('original source identity changed')
        self.files[name] = entry

    def object(self, path: Path) -> Json:
        value = _json(self.read(path))
        if not isinstance(value, dict):
            raise ContractError('original source object required')
        return value

    def _temporary(self, amount: int) -> None:
        self.check()
        if self.used + amount > self.limit:
            raise ResourceLimit('structured inventory comparison reservation exhausted')

    def _inventory_names(self, pattern: str, *, retain: bool) -> tuple[str, ...]:
        self.check()
        if pattern == '**/*':
            all_names = []
            pending = [self.root]
            storage = 1024
            while pending:
                folder = pending.pop()
                self._safe(folder)
                with os.scandir(folder) as entries:
                    while True:
                        self.check()
                        self._temporary(storage + 1024)
                        try:
                            entry = next(entries)
                        except StopIteration:
                            break
                        path = Path(entry.path)
                        self._safe(path)
                        relative = path.relative_to(self.root).as_posix()
                        cost = 512 + 4 * len(relative)
                        if retain:
                            self.charge(cost)
                        else:
                            storage += cost
                            self._temporary(storage)
                        if entry.is_dir(follow_symlinks=False):
                            pending.append(path)
                        elif entry.is_file(follow_symlinks=False):
                            all_names.append(relative)
                        else:
                            raise ContractError('nonregular original collection inventory entry')
            self._temporary(storage + 512 * len(all_names))
            return tuple(sorted(all_names))
        if pattern not in ('*/player-*.jsonl', '*/player-*.partial.jsonl', '*/*.columns', '*/replay-player-*.json', '*/result.json'):
            raise ContractError('unsupported private source inventory pattern')
        storage = 1024
        self._temporary(storage)
        seen: set[str] = set()
        leaf = pattern.split('/')[1]
        with os.scandir(self.root) as directories:
            while True:
                self.check()
                self._temporary(storage + 1024)
                try:
                    directory = next(directories)
                except StopIteration:
                    break
                if directory.is_symlink():
                    raise ContractError('symlink in original source inventory')
                if not directory.is_dir(follow_symlinks=False):
                    continue
                self._temporary(storage + 1024 + 4 * len(directory.name))
                with os.scandir(directory.path) as entries:
                    while True:
                        self.check()
                        self._temporary(storage + 1024 + 4 * len(directory.name))
                        try:
                            entry = next(entries)
                        except StopIteration:
                            break
                        if not fnmatch.fnmatchcase(entry.name, leaf):
                            continue
                        if not entry.is_file(follow_symlinks=False):
                            raise ContractError('nonregular original inventory entry')
                        cost = 512 + 4 * (len(directory.name) + len(entry.name) + 1)
                        if retain:
                            self.charge(cost)
                        else:
                            storage += cost
                            self._temporary(storage)
                        name = directory.name + '/' + entry.name
                        if name in seen:
                            raise ContractError('duplicate original inventory entry')
                        seen.add(name)
        self._temporary(storage + 512 * len(seen))
        names = tuple(sorted(seen))
        self.check()
        return names

    def inventory(self, pattern: str) -> tuple[str, ...]:
        self.charge(512)
        names = self._inventory_names(pattern, retain=True)
        self.inventories.append((pattern, names))
        return names

    def finalize(self) -> None:
        for pattern, names in self.inventories:
            self.check()
            if self._inventory_names(pattern, retain=False) != names:
                raise ContractError('original source inventory changed')
        for name, entry in self.files.items():
            self.check()
            path = self.root / name
            self._safe(path)
            with _open_regular(path, entry['bytes']) as source:
                before = os.fstat(source.fileno())
                if list(_identity(before)) != entry['identity'] or _bounded_hash(source, entry['bytes']) != entry['sha256']:
                    raise ContractError('original source bytes/identity changed')
                after = os.fstat(source.fileno())
                if _identity(before) != _identity(after) or _identity(path.lstat()) != _identity(before):
                    raise ContractError('original source changed during final recheck')
        # A long hash sweep must not publish the earlier inventory/stat snapshot
        # as current evidence after a late addition or an earlier file mutation.
        for pattern, names in self.inventories:
            self.check()
            if self._inventory_names(pattern, retain=False) != names:
                raise ContractError('original source inventory changed after hash sweep')
        for name, entry in self.files.items():
            self.check()
            path = self.root / name
            self._safe(path)
            if list(_identity(path.lstat())) != entry['identity']:
                raise ContractError('original source identity changed after hash sweep')

    def close(self) -> None:
        """Directory originals retain no open descriptors across reads."""


def reject_engineering_source(manifest: Json) -> None:
    """Qualified paths inspect original Config first, never a claimed purpose."""
    config = manifest.get('effective_config', {})
    actions = config.get('actions', {}) if isinstance(config, dict) else {}
    if (manifest.get('journal_schema_version') == 5 or manifest.get('input_recipe') == STRUCTURED_FEATURE_VERSION
            or isinstance(actions, dict) and actions.get('version') == '2'):
        actual = action_config_v2(actions)
        require_qualified_contract(actual.action_contract)


def _manifest(manifest: Json, actions: ActionConfigV2, expected_split: str | None) -> tuple[Json, list[tuple[Json, Json]]]:
    check_input_binding({key: manifest.get(key) for key in ('action_contract', 'purpose', 'synthetic_capacity')},
                        action_contract=actions.action_contract, purpose='component', synthetic_capacity=False)
    if (type(manifest.get('schema_version')) is not int or manifest['schema_version'] not in (3, 4)
            or manifest.get('status') not in ('complete', 'incomplete', 'interrupted')):
        raise ContractError('finalized original collection3/4 required')
    for key, value in {'journal_schema_version': 5, 'feature_version': STRUCTURED_FEATURE_VERSION,
                       'input_recipe': STRUCTURED_FEATURE_VERSION, 'reward_policy_version': 'natural-terminal-v1',
                       'end_projection_version': END_PROJECTION_VERSION, 'policy_input_version': POLICY_INPUT_VERSION,
                       'catalog': CATALOG_META, 'simulator_contract_revision': SIMULATOR_REVISION,
                       'reviewed_simulator_spec_sha256': REVIEWED_SPEC_HASHES, 'observation_schema_version': '1',
                       'action_schema_version': 1}.items():
        if canonical(manifest.get(key)) != canonical(value):
            raise ContractError('original collection semantic declaration mismatch')
    config = manifest.get('effective_config', {})
    if not isinstance(config, dict):
        raise ContractError('original Config object required')
    if digest(config) != manifest.get('config_sha256') or canonical(config.get('actions')) != canonical(asdict(actions)):
        raise ContractError('original collection Config/actions mismatch')
    split = manifest.get('split')
    if split not in ('train', 'validation', 'test') or config.get('run', {}).get('split') != split or expected_split is not None and split != expected_split:
        raise ContractError('original source split mismatch')
    elapsed, limit = manifest.get('elapsed_seconds'), config.get('run', {}).get('wall_seconds')
    if elapsed is None or limit is None:
        raise ContractError('original collection timing provenance missing')
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in (elapsed, limit)) or not 0 <= elapsed <= limit:
        raise ContractError('original collection timing provenance invalid')
    specs = [(group, spec) for group in manifest.get('schedule', []) for spec in group.get('episodes', [])]
    names = [_name(spec.get('episode_id')) for _, spec in specs]
    for _, spec in specs:
        seeds = spec.get('sampling_seeds')
        if type(seeds) is not list or len(seeds) != 2:
            raise ContractError('original schedule requires two uint64 participant seeds')
        for seed in seeds:
            integer(seed, 0, 2**64 - 1)
    episodes = manifest.get('episodes')
    if not names or len(set(names)) != len(names) or not isinstance(episodes, list) or len(episodes) != len(names) or {item.get('episode_id') for item in episodes} != set(names):
        raise ContractError('entire original cohort required')
    game_ids = [item.get('game_id') for item in episodes]
    if any(type(game) is not str or not game for game in game_ids) or len(set(game_ids)) != len(game_ids):
        raise ContractError('duplicate or invalid original game/participant identity')
    if manifest['schema_version'] == 4:
        from gf_training.lineage import validate_collection_linkage
        validate_collection_linkage(manifest)  # Structural linkage only, never parent qualification.
        seats = {spec['episode_id']: integer(spec.get('learner_viewer'), 1, 2) for _, spec in specs}
        link = manifest.get('ppo', {})
        if manifest.get('collection_kind') not in ('ppo_batch', 'ppo_validation') or link.get('learner_seats') != seats:
            raise ContractError('original explicit learner role linkage mismatch')
    return {item['episode_id']: item for item in episodes}, specs


def _header_identity(header: Json, manifest: Json, episode: Json, spec: Json, actions: ActionConfigV2, viewer: int) -> None:
    name, policies = spec['episode_id'], spec['policies']
    if (header['run_id'] != manifest.get('run_id') or header['episode_id'] != name or header['viewer'] != viewer
            or header['game_id'] != episode.get('game_id') or header['policy'] != policies[viewer - 1]
            or header['action_config_hash'] != digest(asdict(actions))):
        raise ContractError('original journal/manifest actor identity mismatch')
    if header.get('sampling_seed') != spec['sampling_seeds'][viewer - 1] or type(header.get('sampling_seed')) is not int:
        raise ContractError('original journal sampling stream differs from scheduled participant')
    expected_caps = {'max_interval_events': 4096, 'max_episode_events': 262144, 'max_decisions': None,
                     'max_positions': actions.max_sequence_length, 'max_candidates': actions.max_candidates}
    binding = manifest.get('policy_bindings', {}).get(header['policy'], {})
    closed(binding, {'model_id', 'policy_options'})
    if binding.get('model_id') != header['model_id']:
        raise ContractError('original policy binding model mismatch')
    if header['model_version'] == '1':
        if binding.get('policy_options') is not None or header['policy'] != header['model_id'] + '-structured-v1':
            raise ContractError('original baseline execution identity mismatch')
    elif header['model_id'] == 'lightgbm':
        from gf_models.structured_tree_config import (
            TreeDescriptor,
            configured_tree_v2,
            policy_label,
        )
        from gf_models.structured_tree_encoder import safe_tree_options_v2
        from gf_models.structured_tree_pairing import TrainingBinding
        options = safe_tree_options_v2(binding.get('policy_options'), action_contract=actions.action_contract,
                                      purpose='component', synthetic_capacity=False)
        tree = configured_tree_v2({**options['model'], 'checkpoint': options['checkpoint'],
            'inference': options['inference'], 'resources': options['resources']})
        if (tree.encoder.max_positions < actions.max_sequence_length or tree.inference.max_candidates < actions.max_candidates
                or header['aggregate_window'] != tree.encoder.aggregate_window
                or header['policy'] != policy_label(tree, TreeDescriptor(**options['tree_descriptor']), options['expected_manifest_digest'],
                    None if 'training_binding' not in options else TrainingBinding(**options['training_binding']))):
            raise ContractError('original Tree2 CPU execution/capacity/window mismatch')
    else:
        options = recorded_options_v2(binding.get('policy_options'), action_contract=actions.action_contract,
                                  purpose='component', synthetic_capacity=False, token_signature=header['token_signature'])
        model = recorded_model_config_v2(options['model'], header['token_signature'])
        inference = InferenceBindingV2(**options['inference'])
        if model.max_positions < actions.max_sequence_length or inference.max_candidates < actions.max_candidates:
            raise ContractError('saved policy capacity does not cover original actions')
        expected_caps.update(max_interval_events=model.event.max_interval, max_episode_events=model.event.max_episode,
                             max_decisions=model.temporal.max_decisions)
        if (header['model_id'] != model.model_id or header['aggregate_window'] != model.event.aggregate_window
                or header['policy'] != recorded_policy_label(model, inference, options['expected_manifest_digest'],
                                                    cuda_visible_devices=options['cuda_visible_devices'])):
            raise ContractError('original neural execution identity/window mismatch')
    if canonical(header.get('caps')) != canonical(expected_caps):
        raise ContractError('original journal caps differ from declared actions/policy')


def _source_owner(directory: Path, settings: PreparationConfig, deadline: float, *, extra_owned_bytes: int = 0,
                  max_owned_bytes: int | None = None) -> _SourceOwner:
    settings = preparation_config(asdict(settings))
    if settings.backend != 'python' or settings.reader != 'structured-v1':
        raise ContractError('explicit Python structured source reader required; no native fallback')
    deadline = min(deadline, time.monotonic() + settings.wall_seconds - settings.cleanup_seconds)
    return (_SourceOwner(directory, settings, deadline, extra_owned_bytes=extra_owned_bytes, max_owned_bytes=max_owned_bytes)
            if extra_owned_bytes or max_owned_bytes is not None else _SourceOwner(directory, settings, deadline))


def inspect_component_collection(directory: Path, *, actions: ActionConfigV2, settings: PreparationConfig,
                                 expected_split: str | None = None, deadline: float = float('inf')) -> ComponentCollection:
    """Read structural components only; no Generation2/whole-parent qualification."""
    return _inspect_component_collection(_source_owner(directory, settings, deadline), actions, expected_split)


@dataclass
class _SourceSnapshot:
    collection: ComponentCollection
    _owner: _SourceOwner
    _retained_bytes: int
    _external_bytes: int = 0

    @property
    def resident_bytes(self) -> int:
        from gf_training.group_pack_game_source import PackedSourceOwner
        retained = self._retained_bytes + self._owner.extra_owned_bytes
        return max(retained, cast(PackedSourceOwner, self._owner).pool.budget.used) if type(self._owner) is PackedSourceOwner else retained

    @property
    def max_owned_bytes(self) -> int:
        return self._owner.limit

    def check(self) -> None:
        self._owner.check()
        # Final rechecks need one bounded hash buffer and a bounded inventory
        # comparison in addition to retained Source and caller-owned results.
        scratch = 1024**2 + 1024 * len(self._owner.files)
        from gf_training.group_pack_game_source import PackedSourceOwner
        external = 0 if type(self._owner) is PackedSourceOwner else self._external_bytes
        if self.resident_bytes + external + scratch > self.max_owned_bytes:
            raise ResourceLimit('joint Source/decode/publication reservation exceeded')

    def reserve(self, extra_owned_bytes: int) -> None:
        integer(extra_owned_bytes, 0)
        from gf_training.group_pack_game_source import PackedSourceOwner
        previous = self._external_bytes
        delta = max(0, extra_owned_bytes - previous)
        if type(self._owner) is PackedSourceOwner:
            self._owner.charge(delta)
        self._external_bytes = max(self._external_bytes, extra_owned_bytes)
        try:
            self.check()
        except BaseException:
            self._external_bytes = previous  # no ownership was acquired on failed admission.
            raise

    def extra_bytes_for(self, shared: Any) -> int:
        """Deduct only references to the exact same retained Python objects."""
        seen: set[int] = set()
        _owned_bytes(shared, seen)
        return (self._owner.extra_owned_bytes + _owned_bytes((self.collection.episodes, self.collection._manifest, self.collection._proof,
                             self._owner.files, self._owner.inventories), seen))

    def additional_bytes(self, value: Any) -> int:
        """External union minus actual retained Source identities."""
        seen: set[int] = set()
        _owned_bytes((self.collection.episodes, self.collection._manifest, self.collection._proof,
                      self._owner.files, self._owner.inventories), seen)
        return _owned_bytes(value, seen)

    def recheck(self) -> None:
        self.check()
        self._owner.finalize()
        self.check()


@contextmanager
def _component_source_snapshot(directory: Path, *, actions: ActionConfigV2, settings: PreparationConfig,
                               expected_split: str | None = None, deadline: float = float('inf'),
                               extra_owned_bytes: int = 0, max_owned_bytes: int | None = None) -> Iterator[_SourceSnapshot]:
    owner = _source_owner(directory, settings, deadline, extra_owned_bytes=extra_owned_bytes, max_owned_bytes=max_owned_bytes)
    collection = _inspect_component_collection(owner, actions, expected_split)
    retained = _owned_bytes((collection.episodes, collection._manifest, collection._proof, owner.files, owner.inventories))
    snapshot = _SourceSnapshot(collection, owner, retained)
    snapshot.check()
    try:
        yield snapshot
    except BaseException as error:
        try:
            snapshot.recheck()
        except BaseException as recheck_error:  # noqa: BLE001 - initiating cancellation/failure survives cleanup
            error.add_note('original Source recheck failed: ' + type(recheck_error).__name__ + ': ' + str(recheck_error))
        raise
    else:
        # Keep the ORIGINAL identities/inventories through the caller's work.
        snapshot.recheck()


def _inspect_component_collection(owner: _SourceOwner, actions: Any,
                                  expected_split: str | None, *, _game: bool = False,
                                  _game_role: Any = None, _game_pending: Any = None,
                                  _summary_only: bool = False,
                                  _native_audit_workers: int | None = None) -> ComponentCollection:
    from gf_training.group_pack_game_source import PackedSourceOwner
    packed = type(owner) is PackedSourceOwner
    if packed and not _game:
        raise ContractError('packed original owner requires corrected game Source')
    if _summary_only:
        from gf_common.card_instance_collection import HpoEvaluationRole

        if (not _game or not packed or not cast(PackedSourceOwner, owner)._owns_pool
                or type(_game_role) is not HpoEvaluationRole or expected_split != 'validation'
                or _game_pending is not None):
            raise ContractError('summary verification requires independent Eval6 or Eval8 originals')
    manifest_name = 'manifest.json'
    if _game_pending is not None:
        from gf_common.card_instance_collection import FINAL_VALIDATION
        from gf_training.card_instance_final_validation import _IssuedFinalValidationCollection
        if not _game or _game_role is not FINAL_VALIDATION or type(_game_pending) is not _IssuedFinalValidationCollection:
            raise ContractError('actual final-only pending collection token required')
        manifest_name = _game_pending.manifest_name()
    manifest = owner.object(owner.root / manifest_name)
    if _summary_only and manifest.get('schema_version') not in (6, 8):
        raise ContractError('summary verification requires independent Eval6 or Eval8 originals')
    if not _game and _game_role is not None:
        raise ContractError('corrected role cannot cross the engineering Source boundary')
    if _native_audit_workers is not None:
        from gf_training.card_instance_collection_source import inspect_native_eval8_manifest

        if not _game or _game_pending is not None or _summary_only:
            raise ContractError('native pair verification requires original packed Native Eval8')
        games, accepted_count = inspect_native_eval8_manifest(owner, manifest, actions, expected_split,
            role=_game_role, workers=_native_audit_workers)
        outputs: list[ComponentEpisode] = []
        closure_counts: Json = {'natural': games}
        missing_replays: list[str] = []
        owner.finalize()
    else:
        if _game:
            from gf_common.card_instance_collection import PPO_BATCH
            from gf_training.card_instance_collection_source import inspect_game_manifest
            episodes, specs = inspect_game_manifest(owner, manifest, actions, expected_split,
                role=PPO_BATCH if _game_role is None else _game_role, _pending=_game_pending)
        else:
            episodes, specs = _manifest(manifest, actions, expected_split)
        games = len(specs)
        outputs, accepted_count, closure_counts, missing_replays = _inspect_collection_content(
            owner, actions, manifest, episodes, specs, _game=_game, packed=packed, _summary_only=_summary_only)
    from gf_common.card_instance_rules import card_instance_rules
    from gf_models.structured_binding import input_binding_game_v3
    proof = {'schema_version': 1, 'kind': 'card-instance-original-source-proof' if _game else 'structured-component-source-proof',
             **(input_binding_game_v3(actions.action_contract, card_instance_rules()) if _game else input_binding(actions.action_contract, 'component', False)), 'qualified': False,
             'parent_qualification': 'not_performed', 'manifest_sha256': owner.files[manifest_name]['sha256'],
             'source_set_sha256': digest(owner.files), 'files': owner.files, 'games': games,
             'accepted_decisions': accepted_count, 'closure_counts': closure_counts, 'missing_replays': missing_replays}
    if packed:
        from gf_common.group_pack_game import PROOF_KIND
        proof.update(schema_version=2, kind=PROOF_KIND, storage=cast(PackedSourceOwner, owner).storage, custody=cast(PackedSourceOwner, owner).custody)
    return ComponentCollection(owner.root, tuple(outputs), canonical(manifest).encode(), canonical(proof).encode())


def _inspect_collection_content(owner: Any, actions: Any, manifest: Json,
                                episodes: Json, specs: Any, *, _game: bool,
                                packed: bool, _summary_only: bool = False) -> tuple[list[ComponentEpisode], int, Json, list[str]]:
    """Data-only Journal/candidate/Replay correspondence, no Source/proof issuance."""
    from gf_training.group_pack_game_source import PackedSourceOwner

    report = owner.object(owner.root / 'report.json')
    if (type(report.get('schema_version')) is not int or report['schema_version'] != 1
            or type(report.get('planned_games')) is not int or type(report.get('natural_denominator')) is not int
            or any(not isinstance(report.get(key), dict) for key in ('failures', 'health_failures', 'group_health_failures'))):
        raise ContractError('original report health/count ledger required')
    if owner.files['report.json']['sha256'] != manifest.get('report_sha256') or report.get('planned_games') != len(specs):
        raise ContractError('original linked report hash/cohort mismatch')
    natural = sum(item.get('end_kind') == 'natural' for item in episodes.values())
    if report.get('natural_denominator') != natural:
        raise ContractError('original report natural count mismatch')
    if (manifest['status'] == 'complete' or report.get('comparison_valid') is True) and natural != len(specs):
        raise ContractError('complete/successful original collection must be all natural')
    if (manifest['status'] == 'complete' or natural == len(specs)) and (report.get('comparison_valid') is not True or any(report.get(key) for key in ('failures', 'health_failures', 'group_health_failures'))):
        raise ContractError('complete/all-natural original collection requires successful report')
    expected_journals = {f'{name}/player-{viewer}.jsonl' for name in episodes for viewer in (1, 2)}
    if set(owner.inventory('*/player-*.jsonl')) != expected_journals or owner.inventory('*/player-*.partial.jsonl'):
        raise ContractError('missing/extra original participant journals')
    if set(owner.inventory('*/result.json')) != {f'{name}/result.json' for name in episodes}:
        raise ContractError('missing/extra original episode results')
    all_columns = set(owner.inventory('*/*.columns'))
    replays = set(owner.inventory('*/replay-player-*.json'))
    if not replays.issubset({f'{name}/replay-player-{viewer}.json' for name in episodes for viewer in (1, 2)}):
        raise ContractError('extra original participant Replay')
    referenced: set[str] = set()
    outputs = []
    closure_counts: Json = {}
    accepted_count = 0
    missing_replays = []
    del expected_journals, replays
    if _summary_only:
        # The archive owns the decoded index and already pins its manifest and
        # report exports. Count additional live containers and shared objects once.
        assert type(owner) is PackedSourceOwner and owner.artifacts is not None
        funded: set[int] = set()
        _owned_bytes(owner.artifacts._index, funded)
        pinned_base = owner.extra_owned_bytes + 65536 + sys.getsizeof(owner._entries)
        for name, control in (('manifest.json', manifest), ('report.json', report)):
            size = _owned_bytes(control, funded)
            if name not in owner.artifacts._controls:
                pinned_base += size
        pinned_base += sys.getsizeof(funded) + sum(map(sys.getsizeof, funded))
    for group, spec in specs:
        episode = episodes[spec['episode_id']]
        inspected, accepted, missing = _inspect_collection_episode(
            owner, actions, manifest, episode, group, spec, referenced,
            _game=_game, packed=packed, _summary_only=_summary_only,
        )
        outputs.extend(inspected)
        accepted_count += accepted
        missing_replays.extend(missing)
        closure_counts[episode['end_kind']] = closure_counts.get(episode['end_kind'], 0) + 1
        if _summary_only:
            # Only explicit facts escape the one-episode function boundary.
            # A failed episode never reaches this retirement.
            seen = funded.copy()
            remaining = pinned_base + _owned_bytes((episodes, specs, owner.files, owner.inventories,
                                                     closure_counts, missing_replays), seen)
            for names in (all_columns, referenced):
                remaining += sys.getsizeof(names) + sum(_owned_bytes(name, seen) for name in names)
            del seen
            owner.retire_decoded(retained_bytes=remaining)
    if referenced != all_columns:
        raise ContractError('missing/extra original candidate sidecars')
    owner.finalize()
    return outputs, accepted_count, closure_counts, missing_replays


def _inspect_collection_episode(owner: Any, actions: Any, manifest: Json, episode: Json,
                                group: Json, spec: Json, referenced: set[str], *, _game: bool,
                                packed: bool, _summary_only: bool) -> tuple[list[ComponentEpisode], int, list[str]]:
    """Verify both viewers, with no decoded episode aliases escaping summary mode."""
    if _game:
        from gf_common.candidate_columns import validate_descriptor_v2
        from gf_common.card_instance_rules import card_instance_rules
        from gf_common.card_instance_validation import reconcile_replay as game_reconcile
        from gf_common.card_instance_validation import replay_closure as game_closure
        from gf_training.card_instance_journal import read_card_instance_journal
        from gf_training.card_instance_source import _game_header
        from gf_training.structured_rollout import game_episode_records
    from gf_training.group_pack_game_source import PackedSourceOwner
    settings, deadline = owner.settings, owner.deadline
    outputs: list[ComponentEpisode] = []
    accepted_count = 0
    missing_replays: list[str] = []
    name, policies = spec['episode_id'], spec.get('policies')
    if (not isinstance(policies, list) or len(policies) != 2 or episode.get('policies') != policies
            or episode.get('seed') != group.get('seed') or episode.get('pair_id') != spec.get('pair_id')):
        raise ContractError('original schedule/result identity mismatch')
    if episode.get('end_kind') not in ('natural', 'truncated', 'aborted', 'cancelled', 'incomplete'):
        raise ContractError('unknown original episode closure')
    read_object = (lambda path: _SourceOwner.object(owner, path)) if _summary_only else owner.object
    result = read_object(owner.root / name / 'result.json')
    if any(canonical(result.get(key)) != canonical(value) for key, value in episode.items()):
        raise ContractError('original saved result differs from collection manifest')
    groups = ([manifest['groups'][next(index for index, item in enumerate(manifest['schedule']) if any(row['episode_id'] == name for row in item['episodes']))]] if _game else
              [item for item in manifest.get('groups', []) if name in item.get('episode_ids', [])])
    if len(groups) != 1:
        raise ContractError('original episode group health missing/duplicated')
    if episode['end_kind'] == 'natural' and (episode.get('failure') or any(episode.get('health', {}).values()) or group_health_failures(groups[0])):
        raise ContractError('natural original episode has failure evidence')
    closures = []
    for viewer in (1, 2):
        path = owner.root / name / f'player-{viewer}.jsonl'
        if packed:
            # One logical parser owns all journal JSON/table graph admission.
            # Validate its original header against this collection before
            # projecting any participant records.
            data = read_card_instance_journal(path, actions=actions, deadline=deadline,
                artifacts=cast(PackedSourceOwner, owner).reader, artifact_prefix=name,
                max_jsonl_bytes=settings.max_source_file_mib * 1024**2,
                max_record_bytes=settings.max_record_mib * 1024**2)
            _game_header(data.header, manifest, episode, spec, actions, viewer)
        else:
            raw = owner.read(path)
            lines = raw.splitlines()
            if any(len(line) > settings.max_record_mib * 1024**2 for line in lines):
                raise ResourceLimit('original journal record bound exceeded before parse')
            rows = [_json(line) for line in lines]
            if any(not isinstance(row, dict) for row in rows):
                raise ContractError('original journal objects required')
            if not rows or rows[0].get('kind') != 'header':
                raise ContractError('original journal header required')
            if _game:
                _game_header(rows[0], manifest, episode, spec, actions, viewer)
            else:
                _header_identity(rows[0], manifest, episode, spec, actions, viewer)
            for row in rows:
                if row.get('kind') == 'decision':
                    descriptor = row.get('table', {})
                    options: dict[str, Any] = {'expected_file': candidate_basename(viewer, row['decision']),
                        'expected_frame_hash': row.get('frame', {}).get('frame_hash'), 'action_contract': actions.action_contract,
                        'purpose': 'qualified_game' if _game else 'component', 'synthetic_capacity': False}
                    if _game:
                        _, size = validate_descriptor_v2(descriptor, layout=CORRECTED_CARD_INSTANCE_LAYOUT, **options)
                    else:
                        _, size = validate_descriptor(descriptor, **options)
                    owner.charge(32 * size + 4096 * descriptor['count'] + 128 * descriptor['elements'] + 65536)
            if _game:
                data = read_card_instance_journal(path, actions=actions, records=rows, deadline=deadline,
                    max_jsonl_bytes=settings.max_source_file_mib * 1024**2, max_record_bytes=settings.max_record_mib * 1024**2)
            else:
                data = read_structured_journal(path, records=rows, deadline=deadline,
                    max_jsonl_bytes=settings.max_source_file_mib * 1024**2, max_record_bytes=settings.max_record_mib * 1024**2,
                    action_contract=actions.action_contract, purpose='component', synthetic_capacity=False)
        if data.logical_sidecars and not packed:
            raise ContractError("filesystem Source rejects logical candidate byte evidence")
        if packed and data.sidecars:
            raise ContractError('packed Source rejects physical candidate evidence')
        for logical in data.logical_sidecars:
            relative = logical.name
            if relative in referenced:
                raise ContractError('candidate sidecar referenced more than once')
            referenced.add(relative)
            cast(PackedSourceOwner, owner).remember(owner.root / relative, cast(PackedSourceOwner, owner).member_identity(relative), logical.sha256)
        header = data.header
        if data.end['end_kind'] != episode['end_kind'] or data.end['outcome'] != episode.get('outcome') or data.end['simulator_abort_reason'] != episode.get('simulator_abort_reason'):
            raise ContractError('original closure/result mismatch')
        for item in data.sidecars:
            target = Path(item['path'])
            owner._safe(target)
            relative = target.relative_to(owner.root).as_posix()
            if relative in referenced:
                raise ContractError('candidate sidecar referenced more than once')
            referenced.add(relative)
            owner.remember(target, tuple(item['identity']), item['sha256'])
        decisions = [data.decisions[index] for index in data.accepted]
        replay_path = owner.root / name / f'replay-player-{viewer}.json'
        if (cast(PackedSourceOwner, owner).contains(replay_path) if packed else replay_path.exists() or replay_path.is_symlink()):
            replay = read_object(replay_path)
            accepted_actions = [item.command['action'] for item in decisions]
            if _game:
                game_reconcile(replay, viewer, accepted_actions, episode.get('outcome'),
                               action_contract=actions.action_contract)
                closure = game_closure(replay, header['game_id'], viewer, action_contract=actions.action_contract)
            else:
                reconcile_replay(replay, viewer, accepted_actions, episode.get('outcome'))
                closure = replay_closure(replay, header['game_id'], viewer)
            if closure is not None and closure['type'] == 'terminal' and episode.get('outcome') is None:
                raise ContractError('Replay cannot invent unknown natural outcome')
            closures.append((True, closure))
        elif episode['end_kind'] == 'natural' or not episode.get('health', {}).get('replay_or_finalization_failure'):
            raise ContractError('missing original participant Replay')
        else:
            closures.append((False, None))
            missing_replays.append(f'{name}/replay-player-{viewer}.json')
        reason = None if episode['end_kind'] == 'natural' else episode.get('simulator_abort_reason') or episode.get('failure') or episode['end_kind']
        parts = (data.bank, tuple(item.frame for item in decisions), tuple(item.generated.table for item in decisions),
            tuple(item.selection for item in decisions), episode['end_kind'], episode.get('outcome'), reason)
        records = (game_episode_records(*parts, actions=actions, rules=card_instance_rules()) if _game else
            EpisodeRecords(*parts, action_contract=actions.action_contract, purpose='component', synthetic_capacity=False))
        if not _summary_only:
            outputs.append(ComponentEpisode(name, viewer, header['model_id'], header['model_version'], records))
        accepted_count += len(decisions)
    present = [closure for exists, closure in closures if exists]
    if len(present) == 2 and present[0] != present[1]:
        raise ContractError('participant Replay closure conflict')
    surviving = present[0] if present else None
    if surviving is not None and surviving['type'] == 'aborted' and episode.get('simulator_abort_reason') is None:
        raise ContractError('original abort Replay lacks projected diagnostic cause')
    if episode.get('simulator_abort_reason') is not None and present and (surviving is None or surviving.get('reason') != episode['simulator_abort_reason'] or projected_abort_kind(surviving['reason']) != episode['end_kind']):
        raise ContractError('original abort cause/Replay projection conflict')
    return outputs, accepted_count, missing_replays


def component_episode_records(collection: ComponentCollection, *, learner_seats: dict[str, int]) -> tuple[EpisodeRecords, ...]:
    """Select explicit original learner roles; this supplies no parent authority."""
    manifest = collection.manifest
    if manifest['schema_version'] != 4 or learner_seats != manifest['ppo']['learner_seats']:
        raise ContractError('component PPO projection requires exact original learner roles')
    selected = tuple(item for item in collection.episodes if learner_seats[item.episode_id] == item.viewer)
    if len(selected) != len(learner_seats) or any(item.model_version != '2' or item.model_id not in ('mlp','gru','transformer') for item in selected):
        raise ContractError('component PPO learner must be a neural model2 role')
    if any(selection.logprob is None or selection.value is None for item in selected for selection in item.records.selections):
        raise ContractError('component PPO rows require finite saved logprob/value')
    return tuple(item.records for item in selected)
