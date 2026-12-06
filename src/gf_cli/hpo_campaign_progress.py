"""Read-only progress records for an original Native HPO6 campaign."""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Generator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from gf_cli.hpo_progress_records import (
    _READ_ERRORS,
    CommittedScalarHistory,
    ScalarUpdate,
    _read_collection_progress,
    _read_generation,
    _record_scan,
    _run_state,
)
from gf_common.card_instance_collection import hpo_evaluation_groups
from gf_common.domain import ContractError, Json, digest, integer
from gf_common.hpo_progress import finite_number
from gf_common.hpo_storage import safe_storage_path
from gf_common.rust_player import hex_identity, validate_campaign_awaiting, validate_campaign_cursor
from gf_common.schedule import serialize_schedule
from gf_common.validation import result as validate_outcome
from gf_models.structured_sealed import SealedScan, checksum

# Campaign receipt JSON includes only controls and terminal projections.
_RECORD_BYTES = 16 * 1024**2
# Discovery proceeds incrementally so opening a large retired campaign does
# not prevent the dashboard from reporting its waiting state between polls.
_DISCOVERY_ITEMS_PER_POLL = 128


def _control(root: Path, path: Path, *, expected: str | None = None) -> tuple[Json, str]:
    from gf_cli.hpo_storage import _read_campaign_record

    relative = path.relative_to(root)
    safe_storage_path(path)
    row, sha = _read_campaign_record(path, limit=_RECORD_BYTES, newline=relative.parts[0] != 'supervision')
    if expected is not None and checksum(expected) != sha:
        raise ContractError('campaign dashboard record hash differs')
    return row, sha


def _uuid(value: str) -> str:
    if type(value) is not str or str(uuid.UUID(value)) != value:
        raise ContractError('canonical campaign dashboard UUID required')
    return value


def _shape(row: Json, kind: str, schema: int = 1) -> None:
    if row.get('kind') != kind or type(row.get('schema_version')) is not int or row['schema_version'] != schema:
        raise ContractError('campaign dashboard record kind/version differs')


def read_native_campaign(root: Path) -> Json | None:
    """Recognize a campaign even before its first live progress or parent."""
    root = root.absolute()
    try:
        row, sha = _control(root, root / 'campaign.json')
        _shape(row, 'hpo-campaign')
        _uuid(row['campaign_id'])
        config, conditions = row['effective_config'], row['conditions']
        parent_root = Path(config['storage']['parent_root'])
        safe_storage_path(parent_root)
        if (config['schema_version'] != 6 or config['storage']['campaign_dir'] != str(root)
                or not root.is_relative_to(parent_root) or root == parent_root
                or digest({'campaign': config, 'base': checksum(config['base_config_sha256'])}) != row['loaded_config_sha256']
                or digest(conditions) != row['conditions_sha256']
                or any(conditions[key] != config[field] for key, field in
                       (('game_seeds', 'evaluation_game_seeds'), ('learning_seeds', 'learning_seeds'),
                        ('decision_budget', 'decision_budget')))):
            return None
        return {**row, 'manifest_file_sha256': sha}
    except _READ_ERRORS:
        return None


@dataclass(frozen=True)
class CampaignParent:
    proposal: int
    seed: int
    run_id: str
    config_sha: str
    runtime_sha: str
    proposal_sha: str
    settings_sha: str

    @property
    def label(self) -> str:
        return f'proposal-{self.proposal:06d}/seed-{self.seed}/{self.run_id}'


@dataclass(frozen=True)
class CampaignObservation:
    parent: CampaignParent | None
    step: int | None
    markdown: str
    rows: list[ScalarUpdate]


@dataclass
class _History:
    training: CommittedScalarHistory
    step: int | None = None
    used: int | None = None
    evaluations: dict[tuple[str, int], ScalarUpdate] = field(default_factory=dict)


class _CampaignBinding:
    def __init__(self, root: Path, campaign: Json) -> None:
        self.root, self.campaign = root.absolute(), campaign
        self.config = campaign['effective_config']
        self.parent_root = Path(self.config['storage']['parent_root'])
        self.target = integer(self.config['operating']['max_updates'], 1)
        self.budget = integer(self.config['decision_budget'], 1)

    def _proposal(self, number: int, seed: int) -> tuple[Path, str, str]:
        if integer(seed) not in self.config['learning_seeds']:
            raise ContractError('dashboard parent seed is outside its campaign')
        base = self.root / 'proposals' / f'{integer(number):06d}'
        intent, intent_sha = _control(self.root, base / 'intent.json')
        proposal, proposal_sha = _control(self.root, base / 'proposal.json')
        _shape(intent, 'hpo-proposal-intent')
        _shape(proposal, 'hpo-proposal')
        if (intent['campaign_id'] != self.campaign['campaign_id'] or intent['proposal_no'] != number
                or proposal['intent_sha256'] != intent_sha):
            raise ContractError('campaign dashboard proposal/intent differs')
        return base / 'seeds' / str(seed), proposal_sha, checksum(proposal['effective_settings_sha256'])

    def _parent(self, number: int, seed: int, row: Json) -> CampaignParent:
        run_id = _uuid(row['run_id'])
        if row['run_path'] != str(self.parent_root / run_id):
            raise ContractError('campaign dashboard parent is not its configured run')
        _, proposal_sha, settings_sha = self._proposal(number, seed)
        if 'proposal_sha256' in row and row['proposal_sha256'] != proposal_sha:
            raise ContractError('campaign dashboard receipt names another proposal')
        return CampaignParent(number, seed, run_id, checksum(row['config_sha256']),
                              checksum(row['runtime_binding_sha256']), proposal_sha, settings_sha)

    def _current(self) -> tuple[CampaignParent | None, str | None]:
        # Pin the original workspace across an atomically replaced supervision cursor.
        _control(self.root, self.root / 'campaign.json', expected=self.campaign['manifest_file_sha256'])
        try:
            cursor, cursor_sha = _control(self.root, self.root / 'supervision/current.json')
        except FileNotFoundError:
            return None, None
        validate_campaign_cursor(cursor)
        if cursor['campaign_id'] != self.campaign['campaign_id']:
            raise ContractError('dashboard cursor names a different campaign')
        if cursor['awaiting_path'] is not None:
            path = Path(cursor['awaiting_path'])
            session = self.root / 'supervision' / cursor['supervision_id']
            if path.parent != session / 'awaiting' or path.suffix != '.json':
                raise ContractError('dashboard awaiting record is outside its session')
            hex_identity(path.stem, 32)
            row, _ = _control(self.root, path, expected=cursor['awaiting_sha256'])
            validate_campaign_awaiting(row)
            if (any(row[name] != cursor[name] for name in ('campaign_id', 'supervision_id', 'session_clock_sha256'))
                    or row['operation_path'] != str(session / f'operation-{path.stem}.json')):
                raise ContractError('dashboard awaiting record differs from its original cursor')
            return self._parent(row['proposal_no'], row['learning_seed'], row), cursor_sha
        return None, cursor_sha

    def _bound_state(self, parent: CampaignParent, scan: SealedScan) -> Json:
        state = _run_state(self.parent_root / parent.run_id, scan)
        spec = state['effective_config']['hpo_spec']
        if (state['run_id'] != parent.run_id or state['seed'] != parent.seed
                or state['config_sha256'] != parent.config_sha or state['runtime_binding_sha256'] != parent.runtime_sha
                or state['model_id'] != self.config['model_id']
                or spec['campaign_config_sha256'] != self.campaign['loaded_config_sha256']
                or spec['effective_settings_sha256'] != parent.settings_sha
                or spec['decision_budget'] != self.budget
                or state['effective_config']['training']['max_updates'] != self.target):
            raise ContractError('Run5 differs from its original campaign, proposal or training record')
        return state


class CampaignCollectionProgress:
    """Recover one verified active-parent commit for an older campaign publisher."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._binding: _CampaignBinding | None = None
        self._commit: tuple[tuple[str, int, int, int, int], Json] | None = None

    def read(self, snapshot: Json) -> Json | None:
        run, proposal, seed = (snapshot.get(field) for field in ('run_id', 'proposal_no', 'seed'))
        number, used = snapshot.get('committed_updates'), snapshot.get('committed_used')
        if (type(run) is not str or type(proposal) is not int or seed is None
                or number is None or number <= 0 or used is None):
            return None
        key = run, proposal, seed, number, used
        if self._commit is not None and self._commit[0] == key:
            return self._commit[1]
        if snapshot.get('status') != 'running':
            return None
        try:
            if self._binding is None:
                campaign = read_native_campaign(self.root)
                if campaign is None:
                    return None
                self._binding = _CampaignBinding(self.root, campaign)
            parent, _ = self._binding._current()
            if parent is None or (parent.run_id, parent.proposal, parent.seed) != (run, proposal, seed):
                return None
            scan = _record_scan()
            state = self._binding._bound_state(parent, scan)
            facts = _read_collection_progress(self._binding.parent_root / parent.run_id, state, number, used, scan)
        except _READ_ERRORS:
            return None
        if facts is not None:
            self._commit = key, facts
        return facts


class CampaignScalarHistory(_CampaignBinding):
    """One dashboard's verified parents, update suffixes and complete evaluation receipts."""

    def __init__(self, root: Path, campaign: Json) -> None:
        super().__init__(root, campaign)
        self.games = tuple(self.config['evaluation_game_seeds'])
        schedule = self.config['operating'].get('checkpoint_evaluation') or {}
        self.steps = tuple(integer(step, 0, self.target) for step in schedule.get('updates', ())) if schedule.get('enabled') else ()
        curriculum = self.config.get('training_opponents') or {}
        self._live_interval = (integer(curriculum['generation_interval_updates'], 1)
                               if curriculum.get('version') == '2' else None)
        self._histories: dict[str, tuple[CampaignParent, _History]] = {}
        self._last_parent: CampaignParent | None = None
        self._idle_key: tuple[str | None, int, int, int] | None = None
        self._idle_scan: Generator[tuple[CampaignParent, Json] | None] | None = None
        self._idle_parent: CampaignParent | None = None
        self._idle_retry = 0.

    def _training(self, folder: Path) -> tuple[Json, str]:
        from gf_training.rust_player_evaluation import validate_seed_training

        row, sha = _control(self.root, folder / 'training.json')
        validate_seed_training(row)
        if row['used_decisions'] != self.budget:
            raise ContractError('dashboard final training did not reach its decision budget')
        return row, sha

    def _boundary(self, folder: Path, number: int) -> tuple[Json, str]:
        row, sha = _control(self.root, folder / 'checkpoint-evaluations' / str(number) / 'checkpoint.json')
        _shape(row, 'hpo-checkpoint-boundary')
        if (row['conditions_sha256'] != self.campaign['conditions_sha256'] or row['generation'] != number
                or row['decision_budget'] != self.budget):
            raise ContractError('dashboard checkpoint boundary differs from original conditions')
        return row, sha

    def _retired_candidates(self, directory: Path) -> Generator[tuple[CampaignParent, Json] | None]:
        numbers = []
        with os.scandir(directory) as entries:
            for entry in entries:
                name = entry.name
                if 6 <= len(name) <= 19 and name.isascii() and name.isdecimal() and entry.is_dir(follow_symlinks=False):
                    number = int(name)
                    if number <= 2**63 - 1 and name == f'{number:06d}':
                        numbers.append(number)
                yield None
        for number in sorted(numbers, reverse=True):
            for seed in reversed(self.config['learning_seeds']):
                yield None
                folder = directory / f'{number:06d}' / 'seeds' / str(seed)
                try:
                    row, _ = self._training(folder)
                    if row['training_seed'] == seed:
                        yield self._parent(number, seed, row), row
                except _READ_ERRORS:
                    pass
                if self._live_interval is not None:
                    yield from self._retired_live_candidates(folder, number, seed)
                else:
                    for generation in reversed(self.steps):
                        yield None
                        try:
                            row, _ = self._boundary(folder, generation)
                            if row['training_seed'] == seed:
                                yield self._parent(number, seed, row), row
                        except _READ_ERRORS:
                            continue

    def _retired_live_candidates(self, folder: Path, proposal: int, seed: int) -> Generator[tuple[CampaignParent, Json] | None]:
        path = folder / 'live-validations'
        steps = []
        try:
            safe_storage_path(path)
            with os.scandir(path) as entries:
                for entry in entries:
                    name = entry.name
                    if (len(name) <= 19 and name.isascii() and name.isdecimal()
                            and name == str(int(name)) and int(name) <= self.target
                            and entry.is_dir(follow_symlinks=False)):
                        steps.append(int(name))
                    yield None
        except _READ_ERRORS:
            return
        for step in sorted(steps, reverse=True):
            yield None
            try:
                boundary, panel = self._live_panel(folder, step)
                _panel_scalars(panel, step, 'checkpoint')
                run_id = _uuid(boundary['run_id'])
                state = _run_state(self.parent_root / run_id, _record_scan())
                if (boundary['training_seed'] != seed or boundary['train_config_sha256'] != state['config_sha256']
                        or not self._live_due(step, state)):
                    continue
                row = {**boundary, 'config_sha256': state['config_sha256'],
                       'runtime_binding_sha256': state['runtime_binding_sha256']}
                yield self._parent(proposal, seed, row), row
            except _READ_ERRORS:
                continue

    def _live_due(self, step: int, state: Json) -> bool:
        assert self._live_interval is not None
        return step <= state['updates'] and (step in self.steps or step % self._live_interval == 0
            or step == state['updates'] and state['status'] == 'incomplete')

    def _reset_idle(self) -> None:
        if self._idle_scan is not None:
            self._idle_scan.close()
        self._idle_key = self._idle_scan = self._idle_parent = None
        self._idle_retry = 0.

    def _retired(self, cursor_sha: str | None) -> tuple[CampaignParent, list[ScalarUpdate]] | None:
        directory = self.root / 'proposals'
        safe_storage_path(directory)
        info = directory.stat()
        key = cursor_sha, info.st_dev, info.st_ino, info.st_mtime_ns
        if self._idle_key != key:
            self._reset_idle()
            self._idle_key = key
        if self._idle_parent is not None:
            rows = self._read(self._idle_parent)
            if rows is not None:
                return self._idle_parent, rows
            return None
        if self._idle_scan is None:
            if time.monotonic() < self._idle_retry:
                return None
            self._idle_scan = self._retired_candidates(directory)
        for _ in range(_DISCOVERY_ITEMS_PER_POLL):
            try:
                candidate = next(self._idle_scan)
            except StopIteration:
                self._idle_scan = None
                # A receipt may appear beneath an already-created proposal directory.
                self._idle_retry = time.monotonic() + 1.
                break
            if candidate is None:
                continue
            parent, receipt = candidate
            try:
                rows = self._read(parent, retired=receipt)
            except _READ_ERRORS:
                continue
            if rows is not None:
                self._idle_parent = parent
                self._idle_scan.close()
                self._idle_scan = None
                return parent, rows
        return None

    def _read(self, parent: CampaignParent, *, retired: Json | None = None) -> list[ScalarUpdate] | None:
        directory = self.parent_root / parent.run_id
        scan = _record_scan()
        state = self._bound_state(parent, scan)
        known = self._histories.get(parent.run_id)
        if known is None:
            history = _History(CommittedScalarHistory(directory, evaluation_steps=self.steps,
                                                     evaluation_interval=self._live_interval))
        else:
            original, history = known
            if original != parent:
                raise ContractError('dashboard parent changed proposal, seed or original config')
        if retired is not None:
            number = integer(retired['generation'], 0, state['updates'])
            expected = (retired['generation_sha256'], retired['inference_sha256'], retired['used_decisions'])
            anchor = history.training.evaluation_anchors.get(number)
            if anchor is None:
                saved_generation = _read_generation(directory, state, number, expected[0], scan)
                anchor = (expected[0], saved_generation['inference_sha256'], saved_generation['used_decisions'])
            if anchor != expected:
                raise ContractError('retired dashboard receipt differs from the saved parent generation')
        rows = history.training.read(state, scan, finished=(state['status'] == 'complete'
            or self._live_interval is not None and state['status'] == 'incomplete'))
        if rows is None:
            return None
        self._histories[parent.run_id] = parent, history
        history.step = state['updates']
        if rows:
            history.used = int(rows[-1].values['progress/used_decisions'])
        elif history.step == 0:
            history.used = 0
        folder = self.root / 'proposals' / f'{parent.proposal:06d}' / 'seeds' / str(parent.seed)
        steps = (self.steps if self._live_interval is None else history.training.evaluation_anchors)
        for generation in sorted(steps):
            if generation > state['updates']:
                break
            if self._live_interval is not None and not self._live_due(generation, state):
                continue
            self._append_evaluation(rows, history, parent, folder, 'checkpoint', generation)
        if state['status'] == 'complete':
            self._append_evaluation(rows, history, parent, folder, 'final', state['updates'])
        return rows

    def _append_evaluation(self, rows: list[ScalarUpdate], history: _History, parent: CampaignParent,
                           folder: Path, kind: str, generation: int) -> None:
        key = kind, generation
        if key in history.evaluations:
            return
        try:
            if kind == 'checkpoint' and self._live_interval is not None:
                point = self._live_evaluation(history, parent, folder, generation)
            else:
                point = self._evaluation(history, parent, folder, kind, generation)
        except _READ_ERRORS:
            return
        history.evaluations[key] = point
        rows.append(point)

    def _live_panel(self, folder: Path, generation: int) -> tuple[Json, Json]:
        folder = folder / 'live-validations' / str(generation)
        checkpoint, checkpoint_sha = _control(self.root, folder / 'checkpoint.json')
        intent, _ = _control(self.root, folder / 'intent.json')
        panel, panel_sha = _control(self.root, folder / 'evaluation.json')
        _shape(checkpoint, 'hpo-live-checkpoint-v2', 2)
        _shape(intent, 'hpo-live-validation-intent-v2', 2)
        _shape(panel, 'hpo-live-validation-v2', 2)
        identifier = _uuid(checkpoint['evaluation_id'])
        session = self.root / 'supervision' / hex_identity(checkpoint['supervision_id'], 32)
        parked, parked_sha = _control(self.root, session / f'live-park-{identifier}.json',
                                     expected=intent['boundary_sha256'])
        retirement, retirement_sha = _control(self.root, session / f'live-evaluation-{identifier}.json',
                                             expected=panel['retirement_sha256'])
        resumed, _ = _control(self.root, session / f'live-resume-{identifier}.json')
        _shape(parked, 'rust-player-live-evaluation-boundary-v2', 2)
        _shape(retirement, 'rust-player-live-evaluation-retirement-v2', 2)
        result, exited = retirement['result'], retirement['evaluator_retirement']
        link = panel['linkage']
        bound = link['left_parent']
        if (resumed != {'schema_version': 2, 'kind': 'rust-player-live-evaluation-resume-v2',
                        'boundary_sha256': parked_sha, 'retirement_sha256': retirement_sha, 'panel_sha256': panel_sha}
                or retirement['boundary_sha256'] != parked_sha or result['request_sha256'] != parked['request_sha256']
                or result['manifest_sha256'] != panel['manifest_sha256'] or result['cleanup_confirmed'] is not True
                or result['error'] is not None or exited['descendants_reaped'] is not True or exited['wait']['exit_code'] != 0
                or panel['status'] != 'complete' or panel['checkpoint_sha256'] != checkpoint_sha
                or intent['checkpoint_sha256'] != checkpoint_sha or checkpoint['generation'] != generation
                or any(parked[key] != checkpoint[key] for key in ('run_id', 'invocation_id', 'generation',
                    'generation_sha256', 'inference_sha256', 'source_manifest_sha256', 'evaluation_id', 'panel_sha256'))
                or intent['linkage'] != link or intent['config_sha256'] != panel['config_sha256']
                or intent['directory'] != panel['directory'] or panel['directory'] != str(self.root / 'evaluations' / identifier)
                or link['evaluation_id'] != identifier or link['campaign_id'] != self.campaign['campaign_id']
                or link['conditions_sha256'] != self.campaign['conditions_sha256'] or link['purpose'] != 'checkpoint'
                or tuple(link['game_seeds']) != self.games or bound['checkpoint_receipt_sha256'] != checkpoint_sha
                or any(bound[key] != checkpoint[key] for key in ('run_id', 'run_path', 'training_seed', 'generation',
                    'generation_sha256', 'inference_sha256', 'policy_label'))):
            raise ContractError('dashboard live evaluation differs from the settled supervisor and campaign records')
        return checkpoint, panel

    def _live_evaluation(self, history: _History, parent: CampaignParent, folder: Path, generation: int) -> ScalarUpdate:
        checkpoint, receipt = self._live_panel(folder, generation)
        anchor = history.training.evaluation_anchors[generation]
        if (checkpoint['proposal_sha256'] != parent.proposal_sha or checkpoint['train_config_sha256'] != parent.config_sha
                or checkpoint['run_id'] != parent.run_id or checkpoint['run_path'] != str(history.training.root)
                or checkpoint['training_seed'] != parent.seed
                or (checkpoint['generation_sha256'], checkpoint['inference_sha256'], checkpoint['used_decisions']) != anchor):
            raise ContractError('dashboard live checkpoint differs from its committed generation')
        return _panel_scalars(receipt, generation, 'checkpoint')

    def _evaluation(self, history: _History, parent: CampaignParent, folder: Path,
                    kind: str, generation: int) -> ScalarUpdate:
        checkpoint = kind == 'checkpoint'
        if checkpoint:
            original, original_sha = self._boundary(folder, generation)
            folder = folder / 'checkpoint-evaluations' / str(generation)
            hash_field, link_field = 'checkpoint_receipt_sha256', 'checkpoint_receipt_sha256'
        else:
            original, original_sha = self._training(folder)
            hash_field, link_field = 'training_receipt_sha256', 'source_receipt_sha256'
        receipt, _ = _control(self.root, folder / 'evaluation.json')
        _shape(receipt, 'hpo-checkpoint-evaluation' if checkpoint else 'hpo-seed-evaluation',
               1 if checkpoint or 'execution_runtime_sha256' not in receipt else 2)
        link = receipt['linkage']
        bound = link['left_parent']
        anchor = history.training.evaluation_anchors[generation]
        if (original['proposal_sha256'] != parent.proposal_sha or original['config_sha256'] != parent.config_sha
                or original['runtime_binding_sha256'] != parent.runtime_sha
                or original['generation'] != generation or original['training_seed'] != parent.seed
                or original['run_id'] != parent.run_id or original['run_path'] != str(history.training.root)
                or (original['generation_sha256'], original['inference_sha256'], original['used_decisions']) != anchor
                or any(bound[key] != original[key] for key in ('run_id', 'run_path', 'training_seed', 'generation',
                                                               'generation_sha256', 'inference_sha256'))
                or bound[link_field] != (original_sha if checkpoint else original['source_receipt_sha256'])
                or receipt[hash_field] != original_sha or link['campaign_id'] != self.campaign['campaign_id']
                or receipt['conditions_sha256'] != self.campaign['conditions_sha256']
                or link['conditions_sha256'] != receipt['conditions_sha256'] or digest(link) != receipt['linkage_sha256']
                or link['purpose'] != ('checkpoint' if checkpoint else 'objective')
                or tuple(link['game_seeds']) != self.games):
            raise ContractError('dashboard evaluation differs from its original committed parent and conditions')
        intent, _ = _control(self.root, folder / 'evaluation.intent.json',
                             expected=receipt['evaluation_intent_sha256'] if checkpoint else None)
        termination, _ = _control(self.root, folder / 'evaluation-gpu-termination.json', expected=receipt['gpu_termination_sha256'])
        from gf_training.hpo_gpu_lease import parse_gpu_termination_receipt

        _shape(intent, 'hpo-evaluation-intent')
        evaluation_id = _uuid(link['evaluation_id'])
        gpu = parse_gpu_termination_receipt(termination)
        context = {'campaign_id': self.campaign['campaign_id'], 'operation_id': evaluation_id,
                   'kind': 'evaluation', 'run_id': parent.run_id, 'evaluation_id': evaluation_id}
        if (intent[hash_field] != original_sha or intent['evaluation_id'] != link['evaluation_id']
                or any(intent[field] != receipt[field] for field in ('directory', 'config_sha256'))
                or intent.get('evaluation_opponents') != link.get('baseline_opponents')
                or gpu.ticket != link['gpu_ticket'] or gpu.context_sha256 != digest(context)):
            raise ContractError('dashboard evaluation intent and termination differ')
        if checkpoint:
            if (receipt['status'] != 'complete' or receipt['train_config_sha256'] != parent.config_sha
                    or tuple(intent['game_seeds']) != self.games
                    or any(intent[key] != receipt[key] for key in
                        ('conditions_sha256', 'generation', 'inference_sha256', 'training_games', 'used_decisions'))
                    or any(receipt[key] != original[key] for key in ('run_id', 'generation', 'training_seed',
                        'generation_sha256', 'inference_sha256', 'used_decisions', 'decision_budget', 'training_games'))):
                raise ContractError('dashboard checkpoint receipt differs from its boundary')
            return _panel_scalars(receipt, generation, kind)
        else:
            projection = receipt['projection']
            if (any(projection[flag] is not True for flag in ('completed_normally', 'source_ok', 'save_ok', 'cleanup_ok'))
                    or projection['used_decisions'] != self.budget or projection['conditions_sha256'] != receipt['conditions_sha256']
                    or any(projection['run'][key] != original[field] for key, field in
                        (('training_seed', 'training_seed'), ('run_id', 'run_id'),
                         ('checkpoint_sha256', 'inference_sha256'), ('source_receipt_sha256', 'source_receipt_sha256')))
                    or [game['identity'] for game in projection['games']] != projection['run']['games']):
                raise ContractError('dashboard final evaluation projection differs from its original run')
            games = []
            for game in projection['games']:
                if game['end_kind'] != 'natural' or any(game[flag] is not True for flag in ('transport_ok', 'save_ok', 'cleanup_ok')):
                    raise ContractError('dashboard final evaluation includes an unfinished result')
                identity = game['identity']
                games.append((identity['game_seed'], {**identity, 'outcome': json.loads(game['result_json'])}))
            wins, draws, total = _results(games, link)
        return _evaluation_scalars(receipt, generation, kind, wins / total, (wins + .5 * draws) / total)

    def poll(self, observation: Json) -> CampaignObservation:
        live = observation.get('snapshot') or {}
        verified = False
        rows: list[ScalarUpdate] = []
        try:
            active, cursor_sha = self._current()
            selected = None
            if active is not None:
                self._reset_idle()
                checked = self._read(active)
                if checked is not None:
                    selected = active, checked
            else:
                selected = self._retired(cursor_sha)
            if selected is not None:
                self._last_parent, rows = selected
                verified = True
        except _READ_ERRORS:
            pass
        parent = self._last_parent
        history = self._histories[parent.run_id][1] if parent is not None else None
        step = None if history is None else history.step
        parts = ['## Campaign', f'**Campaign ID** {self.campaign["campaign_id"]}']
        if parent is not None and history is not None:
            parts.extend((f'**Parent** {parent.run_id} · **Proposal** {parent.proposal} · **Seed** {parent.seed}',
                          '## Committed progress',
                          f'**Updates** {step:,} / {self.target:,} · **Used learner decisions** {history.used:,} / {self.budget:,}'))
            if not verified:
                parts.append('Last verified records')
            if history.evaluations:
                parts.append('## Committed evaluation')
                latest = sorted(history.evaluations.items(), key=lambda item: (item[0][1], item[0][0]))[-8:]
                for (kind, generation), row in latest:
                    parts.append(f'**{kind} G{generation}** — Win rate {row.values[f"evaluation/{kind}/win_rate"]:.2%}'
                                 f' · Paired score {row.values[f"evaluation/{kind}/paired_score"]:.2%}')
        else:
            parts.append('Waiting for consistent committed records')
        parts.append('## Live observation')
        if observation['availability'] == 'stale':
            parts.append('Stale')
        if live.get('campaign') is True:
            try:
                updated = datetime.fromtimestamp(live['updated_unix'], UTC).isoformat(timespec='seconds')
                parts.append(f'**Last observed (UTC)** {updated}')
            except (ValueError, OverflowError, OSError):
                pass
            if parent is None or (live.get('run_id'), live.get('proposal_no'), live.get('seed')) != (
                    parent.run_id, parent.proposal, parent.seed):
                parts.append('Different parent or startup; live counters unavailable')
            else:
                parts.append(f'**Phase last observed** {live["phase"]} · **Status** {live["status"]}')
                live_generation, live_kind = live.get('evaluation_generation'), live.get('evaluation_kind')
                if live_generation is not None and live_kind is not None:
                    archived, planned = live.get('evaluation_games_archived'), live.get('evaluation_games_planned')
                    if type(archived) is int and type(planned) is int and 0 <= archived <= planned:
                        parts.append(f'**Evaluation last observed** {live_kind} G{live_generation} · **Archived** {archived} / {planned}')
        else:
            parts.append('Unavailable')
        return CampaignObservation(parent, step, '\n\n'.join(parts), rows)


def _panel_scalars(receipt: Json, generation: int, kind: str) -> ScalarUpdate:
    panel = receipt['panel']
    games = [(pair['game_seed'], item) for pair in panel['pairs'] for item in pair['games']]
    wins, draws, total = _results(games, receipt['linkage'])
    win_rate, score = wins / total, (wins + .5 * draws) / total
    if (panel['wins'], panel['draws'], panel['losses'], panel['games'], panel['win_rate'], panel['score']) != (
            wins, draws, total - wins - draws, total, win_rate, score):
        raise ContractError('dashboard checkpoint scores differ from its terminal projections')
    return _evaluation_scalars(receipt, generation, kind, win_rate, score)


def _evaluation_scalars(receipt: Json, generation: int, kind: str, win_rate: float, score: float) -> ScalarUpdate:
    values = {f'evaluation/{kind}/win_rate': win_rate, f'evaluation/{kind}/paired_score': score}
    elapsed = receipt.get('elapsed_seconds')
    if elapsed is not None and finite_number(elapsed) and elapsed >= 0:
        values[f'evaluation/{kind}/evaluation_seconds'] = elapsed
    return ScalarUpdate(generation, values)


def _results(games: list[tuple[str, Json]], link: Json) -> tuple[int, int, int]:
    groups = hpo_evaluation_groups(link)
    expected = {spec.episode_id: (group.seed, spec.learner_viewer)
                for group in groups for spec in group.episodes}
    if (link['schedule_digest'] != digest(serialize_schedule(groups, 4))
            or link['learner_seats'] != {episode: seat for episode, (_, seat) in expected.items()}):
        raise ContractError('dashboard evaluation schedule differs from the ordered paired panel')
    seen_games: set[str] = set()
    wins = draws = 0
    prefix = link['evaluation_id'] + '/'
    for seed, game in games:
        seat = integer(game['learner_seat'], 1, 2)
        episode, game_id = game['episode_id'], game['game_id']
        if (type(episode) is not str or not episode.startswith(prefix)
                or expected.pop(episode.removeprefix(prefix), None) != (seed, seat)
                or type(game_id) is not str or not game_id or game_id in seen_games):
            raise ContractError('dashboard evaluation game/seat is missing or duplicated')
        seen_games.add(game_id)
        outcome = game['outcome']
        validate_outcome(outcome)
        if outcome is None:
            raise ContractError('dashboard evaluation requires a terminal outcome')
        if outcome == 'draw':
            draws += 1
        elif outcome['win']['winner'] == seat:
            wins += 1
    if expected:
        raise ContractError('dashboard evaluation does not have its complete paired panel')
    return wins, draws, len(games)
