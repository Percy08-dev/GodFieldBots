"""Strict schema6 closed-seed constructors/readers at the actual CLI owner edge."""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from gf_common.domain import ContractError, Json, RuntimePolicyBinding, canonical, digest, integer
from gf_common.hpo_checkpoint_evaluation import (
    NATIVE_BATCHED_EVALUATION,
    checkpoint_evaluation_concurrency,
    checkpoint_evaluation_opponent,
    checkpoint_native_evaluation,
    scheduled_evaluation_opponent_bindings,
)
from gf_common.rust_player import hex_identity
from gf_training.rust_player_evaluation import (
    _COMPLETED_AUDIT_ISSUER,
    RustCompletedParentAudit,
    validate_parent_binding,
    validate_parent_metadata,
    validate_seed_binding,
    validate_seed_training,
)

if TYPE_CHECKING:
    from gf_cli.hpo_campaign import Proposal
    from gf_cli.hpo_config import LoadedHPOConfig
    from gf_cli.hpo_evaluation import _CheckpointRequest
    from gf_cli.hpo_storage import CampaignStore
    from gf_training.rust_player_completion import (
        ColdFinalizedRustInvocation,
        ColdFinalizedRustParent,
    )
    from gf_training.rust_player_supervision import HostControl


def historical_record_root(bootstrap: Json, physical: Json) -> Path:
    """Pure path DATA; caller supplies the actual current authenticated bootstrap."""
    if (type(physical.get('schema_version')) is not int or physical['schema_version'] != 3
            or physical.get('kind') != 'rust-player-gpu-termination-v1'):
        raise ContractError('explicit Rust physical termination3 data required')
    hex_identity(physical['ticket'], 32)
    supervision = hex_identity(physical['exit_record']['supervision_id'], 32)
    return Path(bootstrap['campaign_directory']) / 'supervision' / supervision


def _current_context(store: Any, loaded: Any, campaign: Json, proposal: Any, seed: int, control: Any,
                     audit: RustCompletedParentAudit | None = None) -> Json:
    from gf_cli.hpo_campaign import CampaignStudy, Proposal
    from gf_cli.hpo_config import LoadedHPOConfig
    from gf_cli.hpo_storage import CampaignStore
    from gf_training.rust_player_supervision import HostControl
    if (type(store) is not CampaignStore or type(loaded) is not LoadedHPOConfig
            or type(proposal) is not Proposal or type(control) is not HostControl):
        raise ContractError('actual current campaign store/config/proposal/control required')
    store._require()
    control._require()
    if store._control is not control or loaded.config.schema_version != 6:
        raise ContractError('actual SAME authenticated campaign store and explicit schema6 required')
    bootstrap = control.campaign_bootstrap
    integer(seed, 0)
    integer(proposal.number, 0)
    if seed not in loaded.config.learning_seeds or Path(bootstrap['campaign_directory']) != store.directory:
        raise ContractError('closed Rust seed lies outside actual campaign/seed namespace')
    study = CampaignStudy(store, loaded, campaign)
    intent, _ = study._intent(proposal.number)
    if study._proposal(proposal.number, intent) != proposal:
        raise ContractError('actual durable proposal differs from current campaign settings/history')
    if audit is None:
        recorded, _ = store.get('campaign.json')
        saved, saved_sha = store.get(f'proposals/{proposal.number:06}/proposal.json')
    else:
        recorded = audit.read_data(store._path('campaign.json'), protocol=False)
        proposal_path = store._path(f'proposals/{proposal.number:06}/proposal.json')
        saved = audit.read_data(proposal_path, protocol=False)
        saved_sha = audit._header_shas[proposal_path]
    if (canonical(recorded) != canonical(campaign) or campaign['loaded_config_sha256'] != loaded.sha256
            or canonical(campaign['effective_config']) != canonical(loaded.effective)
            or saved_sha != proposal.sha256 or saved['effective_settings_sha256'] != proposal.settings.identity
            or canonical(saved['effective_model']) != canonical(asdict(proposal.settings.model))
            or canonical(saved['effective_training']) != canonical(asdict(proposal.settings.training))):
        raise ContractError('closed Rust seed differs from actual campaign/proposal materialization')
    return bootstrap


def _materialized(loaded: Any, campaign: Json, proposal: Any, seed: int, state: Json,
                  metadata: Json, directory: Path) -> Any:
    from gf_cli.hpo_config import materialize_hpo_run
    from gf_cli.hpo_evaluation import ParentInspection, _parent_conditions
    actual = materialize_hpo_run(loaded, proposal.settings, learning_seed=seed, run_id=state['run_id'])
    validate_parent_binding(metadata, state, run_path=str(directory))
    if (directory != Path(loaded.config.storage.parent_root) / state['run_id']
            or state['seed'] != seed or state['config_sha256'] != actual.sha256
            or canonical(state['effective_config']) != canonical(actual.effective)
            or state['effective_config']['hpo_spec']['effective_settings_sha256'] != proposal.settings.identity):
        raise ContractError('Rust parent differs from exact campaign/settings/seed/final-D materialization')
    _parent_conditions(ParentInspection(state, (), metadata), campaign)
    return actual


def _awaiting(audit: RustCompletedParentAudit, campaign: Json, proposal: Any, seed: int,
              operation: Json, operation_path: Path, operation_sha: str, clock_sha: str) -> Json:
    from gf_common.rust_player import safe_component, validate_campaign_awaiting
    path = audit.record_root / 'awaiting' / (safe_component(operation['operation_id']) + '.json')
    value = validate_campaign_awaiting(audit.read_data(path))
    if (value['campaign_id'] != campaign['campaign_id'] or value['proposal_no'] != proposal.number
            or value['learning_seed'] != seed or value['supervision_id'] != audit.record_root.name
            or value['operation_path'] != str(operation_path) or value['operation_sha256'] != operation_sha
            or value['session_clock_sha256'] != clock_sha
            or any(value[key] != operation[key] for key in ('run_id', 'config_path', 'config_sha256', 'runtime_binding_sha256'))
            or value['run_path'] != operation['parent_directory']):
        raise ContractError('closed seed differs from its actual original awaiting operation')
    return value


def persist_rust_training_receipt(store: Any, loaded: Any, campaign: Json, proposal: Any, *,
                                  training_seed: int, run_id: str, directory: Path, termination: Any,
                                  deadline: float, completion: Any) -> Json:
    from gf_training.group_pack_resources import remaining
    from gf_training.rust_player_completion import ColdFinalizedRustParent
    from gf_training.rust_player_supervision import RustPhysicalTermination, read_control_record
    if type(completion) is not ColdFinalizedRustParent or type(termination) is not RustPhysicalTermination:
        raise ContractError('actual qualified Rust Parent and typed physical3 required')
    completion.require()
    control = completion._invocation.cold._control
    _current_context(store, loaded, campaign, proposal, training_seed, control)
    if termination._cold is not completion._invocation.cold:
        raise ContractError('actual SAME Parent/physical original pair required')
    remaining(min(deadline, completion._invocation.pool.deadline))
    state, metadata = completion.state, validate_parent_metadata(completion.metadata)
    if state['run_id'] != run_id or directory != completion._invocation._parent_directory:
        raise ContractError('actual Rust Parent run/path differs')
    _materialized(loaded, campaign, proposal, training_seed, state, metadata, directory)
    physical = termination.global_observation()
    admission, prepared, exit_record = completion._invocation.cold.require_pair()
    if (physical['exit_record'] != exit_record or physical['context_sha256'] != digest(admission['context'])
            or admission['context']['campaign_id'] != campaign['campaign_id']
            or metadata['completion_receipt_sha256'] != completion._invocation.completion_sha256
            or metadata['prepared_sha256'] != digest(prepared) or metadata['exit_sha256'] != digest(exit_record)):
        raise ContractError('actual Parent/physical/campaign completion chain differs')
    from gf_common.rust_player import (
        safe_component,
        validate_campaign_awaiting,
        validate_campaign_clock,
    )
    clock, clock_sha = read_control_record(control.root / 'session-clock.json', control.root)
    validate_campaign_clock(clock)
    operation, operation_sha = read_control_record(control.operation_path, control.root)
    awaiting, _ = read_control_record(control.root / 'awaiting' / (safe_component(operation['operation_id']) + '.json'), control.root)
    validate_campaign_awaiting(awaiting)
    if (awaiting['campaign_id'] != campaign['campaign_id'] or awaiting['proposal_no'] != proposal.number
            or awaiting['learning_seed'] != training_seed or awaiting['run_id'] != run_id
            or awaiting['operation_path'] != str(control.operation_path) or awaiting['operation_sha256'] != operation_sha
            or awaiting['session_clock_sha256'] != clock_sha or awaiting['supervision_id'] != control.root.name
            or awaiting['run_path'] != str(directory) or awaiting['config_sha256'] != state['config_sha256']
            or awaiting['runtime_binding_sha256'] != state['runtime_binding_sha256']):
        raise ContractError('actual Parent does not match the durable proposal/seed awaiting record')
    folder = f'proposals/{proposal.number:06}/seeds/{training_seed}'
    termination_sha = store.put(folder + '/training-gpu-termination.json', physical)
    source_sha = store.put(folder + '/source-validation.json', metadata)
    receipt = {'schema_version': 2, 'kind': 'hpo-rust-seed-training', 'proposal_sha256': proposal.sha256,
        **{key: metadata[key] for key in ('training_seed', 'run_path', 'run_id', 'config_sha256', 'state_sha256',
            'generation', 'generation_sha256', 'inference_sha256', 'used_decisions', 'runtime_binding_sha256',
            'completion_receipt_sha256', 'prepared_sha256', 'exit_sha256')},
        'source_receipt_sha256': source_sha, 'gpu_termination_sha256': termination_sha}
    validate_seed_binding(receipt, metadata, source_sha256=source_sha, termination_sha256=termination_sha)
    seed_sha = store.put(folder + '/training.json', receipt)
    for name, expected, checksum in (('training-gpu-termination.json', physical, termination_sha),
            ('source-validation.json', metadata, source_sha), ('training.json', receipt, seed_sha)):
        value, actual_sha = store.get(folder + '/' + name)
        if value != expected or actual_sha != checksum:
            raise ContractError('actual closed Rust seed/metadata/physical readback differs')
    remaining(min(deadline, completion._invocation.pool.deadline))
    return receipt


def open_closed_rust_parent(store: Any, loaded: Any, campaign: Json, proposal: Any, seed: int, *,
                            control: Any, ownership: Any, pool: Any, parent_budget: Any,
                            deadline: float) -> RustCompletedParentAudit:
    """Full DATA revalidation under current actual custody, never an old Parent."""
    from gf_cli.hpo_campaign import Proposal
    from gf_cli.hpo_config import LoadedHPOConfig
    from gf_cli.hpo_storage import CampaignStore
    from gf_common.artifacts import ArtifactPhaseAdmission
    from gf_common.rust_player import (
        validate_campaign_bootstrap,
        validate_campaign_clock,
        validate_exit,
        validate_global_admission,
        validate_global_termination,
        validate_loaded_campaign,
        validate_local_admission,
        validate_operation,
        validate_prepared,
        validate_seed_settings,
    )
    from gf_training.group_pack_pool import PackedArtifactPool
    from gf_training.hpo_gpu_lease import _GLOBAL_ROOT
    from gf_training.lineage import require_hpo_run_owner
    from gf_training.rust_player_lineage import validate_completion, validate_run
    from gf_training.rust_player_retention import _validate_historical_audit
    from gf_training.rust_player_supervision import HostControl, runtime_producer
    if (type(store) is not CampaignStore or type(loaded) is not LoadedHPOConfig or type(proposal) is not Proposal
            or type(control) is not HostControl or type(pool) is not PackedArtifactPool
            or type(parent_budget) is not ArtifactPhaseAdmission or parent_budget.source is not pool.budget):
        raise ContractError('actual current campaign/RunOwnership/evaluation account required')
    store._require()
    control._require()
    require_hpo_run_owner(ownership.directory, ownership)
    if store._control is not control:
        raise ContractError('actual SAME current authenticated campaign store/control required')
    # Initially current campaign DATA custody only. No historical arm is opened
    # until the genuine current bootstrap and strict OLD supervision ID bind it.
    audit = RustCompletedParentAudit(_COMPLETED_AUDIT_ISSUER, control, ownership, loaded=loaded,
        pool=pool, parent_budget=parent_budget, deadline=deadline, record_root=control.root)
    try:
        bootstrap = _current_context(store, loaded, campaign, proposal, seed, control, audit)
        folder = f'proposals/{proposal.number:06}/seeds/{seed}'
        seed_path = store._path(folder + '/training.json')
        receipt = validate_seed_training(audit.read_data(seed_path, protocol=False))
        metadata_path = store._path(folder + '/source-validation.json')
        metadata = validate_parent_metadata(audit.read_data(metadata_path, receipt['source_receipt_sha256'], protocol=False))
        physical = audit.read_data(store._path(folder + '/training-gpu-termination.json'), receipt['gpu_termination_sha256'], protocol=False)
        validate_seed_binding(receipt, metadata, source_sha256=audit._header_shas[metadata_path],
            termination_sha256=receipt['gpu_termination_sha256'])
        if receipt['proposal_sha256'] != proposal.sha256 or receipt['training_seed'] != seed:
            raise ContractError('closed Rust seed differs from actual proposal/seed')
        root = historical_record_root(bootstrap, physical)
        audit.record_root = root
        old_bootstrap = validate_campaign_bootstrap(audit.read_data(root / 'bootstrap.json'))
        clock = validate_campaign_clock(audit.read_data(root / 'session-clock.json', old_bootstrap['session_clock_sha256']))
        if (Path(old_bootstrap['campaign_directory']) != store.directory
                or old_bootstrap['supervision_id'] != root.name or clock['supervision_id'] != root.name):
            raise ContractError('historical campaign/supervision namespace differs')
        historical_campaign = validate_loaded_campaign(audit.read_data(Path(old_bootstrap['loaded_campaign_path']), old_bootstrap['loaded_campaign_sha256']))
        validate_seed_settings(audit.read_data(Path(old_bootstrap['seed_settings_path']), old_bootstrap['seed_settings_sha256']))
        if historical_campaign['campaign_sha256'] != loaded.sha256 or historical_campaign['base_sha256'] != loaded.base.sha256:
            raise ContractError('historical campaign CONFIG differs; no implicit migration')
        ticket = physical['ticket']
        global_admission = validate_global_admission(audit.read_data(_GLOBAL_ROOT / 'jobs' / ticket / 'admission.json', physical['admission_sha256']), ticket)
        validate_global_termination(physical, global_admission)
        original_physical = audit.read_data(_GLOBAL_ROOT / 'jobs' / ticket / 'termination.json', digest(physical))
        if original_physical != physical:
            raise ContractError('closed seed physical3 differs from original namespace DATA')
        admission = validate_local_admission(global_admission['host_admission'])
        invocation = admission['invocation_id']
        if admission['supervision_id'] != root.name:
            raise ContractError('closed physical receipt belongs to another supervision')
        state = validate_run(audit.read_data(ownership.directory / f'state-{invocation}.json', metadata['state_sha256'], protocol=False), hpo=True)
        audit.read_data(ownership.directory / 'run.json', metadata['state_sha256'], protocol=False)
        actual_loaded = _materialized(loaded, campaign, proposal, seed, state, metadata, ownership.directory)
        audit.loaded = actual_loaded
        entry = state['invocations'][invocation]
        operation_path = Path(entry['operation_path'])
        operation = validate_operation(audit.read_data(operation_path, entry['operation_sha256']), session_finish=clock['hard_session_finish_bits'])
        original_admission = audit.read_data(Path(entry['admission_path']), entry['admission_sha256'])
        if original_admission != admission:
            raise ContractError('global/local original admission DATA differs')
        _awaiting(audit, campaign, proposal, seed, operation, operation_path, entry['operation_sha256'], old_bootstrap['session_clock_sha256'])
        if (operation['schema_version'] != 2 or operation['operation_type'] != 'hpo-train'
                or operation['parent_directory'] != str(ownership.directory)
                or operation['run_id'] != state['run_id'] or operation['config_sha256'] != actual_loaded.sha256
                or operation['runtime_binding_sha256'] != state['runtime_binding_sha256']
                or operation['expected_context'] != admission['context'] or operation['deadlines'] != admission['deadlines']
                or operation['execution_request'] != entry['execution_request']
                or admission['context']['campaign_id'] != campaign['campaign_id']
                or admission['producer'] != state['identity']['player_runtime']['producer']):
            raise ContractError('completed source original operation/config/runtime/campaign differs')
        audit.read_data(Path(operation['config_path']), actual_loaded.sha256)
        from gf_models.torch_runtime import runtime_metadata
        runtime = runtime_metadata()
        sampler = digest({'format': 'cpu-torch-generator-v1', 'runtime': runtime,
            'module_cuda': '13.2' if runtime['torch'].endswith('+cu132') else None})
        current_producer = runtime_producer(SimpleNamespace(manifest={'executable_sha256':
            hashlib.sha256(Path(f'/proc/{control._parent_pid}/exe').read_bytes()).hexdigest()}), sampling_runtime_sha256=sampler)
        if current_producer != admission['producer']:
            raise ContractError('completed source producer differs; cross-build import is not implicit')
        prepared = audit.read_data(root / f'prepared-{invocation}.json', metadata['prepared_sha256'])
        exit_record = audit.read_data(root / f'exit-{invocation}.json', metadata['exit_sha256'])
        validate_prepared(prepared, admission)
        validate_exit(exit_record, admission)
        completion = validate_completion(audit.read_data(root / f'completion-{invocation}.json', metadata['completion_receipt_sha256']))
        if (exit_record != physical['exit_record'] or not exit_record['cooperative']
                or exit_record['prepared_sha256'] != metadata['prepared_sha256']
                or completion['prepared_sha256'] != metadata['prepared_sha256']
                or completion['exit_sha256'] != metadata['exit_sha256']
                or completion['source_manifest_sha256'] != prepared['source_manifest_sha256']
                or completion['state_sha256'] != metadata['state_sha256']
                or completion['generation_sha256'] != metadata['generation_sha256']
                or completion['state'] != 'complete' or completion['eligible'] is not True
                or completion['committed_update'] != state['updates']
                or prepared['committed_update'] != state['updates'] or prepared['generation'] != state['updates']
                or prepared['state_sha256'] != metadata['state_sha256'] or prepared['state'] != 'complete'
                or completion['operation_sha256'] != entry['operation_sha256']
                or any(completion[key] != admission[key] for key in ('run_id', 'supervision_id', 'invocation_id',
                    'operation_id', 'config_sha256', 'runtime_binding_sha256'))
                or completion['audit_path'] != str(root / f'cold-audit-{invocation}.json')
                or completion['audit_sha256'] != metadata['source_validation_sha256']):
            raise ContractError('closed completion/physical/Prepared/metadata DATA chain differs')
        source_audit = audit.read_data(Path(completion['audit_path']), metadata['source_validation_sha256'])
        _validate_historical_audit(source_audit, state=state, prepared=prepared, completion=completion)
        original_metadata = validate_parent_metadata(audit.read_data(root / f'parent-metadata-{invocation}.json', digest(metadata)))
        if original_metadata != metadata:
            raise ContractError('campaign metadata3 differs from actual original Parent-issued metadata')
        audit.campaign_id = campaign['campaign_id']
        audit.audit_payload(state, metadata, prepared, session_finish=clock['hard_session_finish_bits'])
        return audit
    except BaseException as error:
        from gf_training.rust_player_completion import _capture_failure_graph
        audit._failed = True
        _capture_failure_graph(audit, error)
        raise


def _project_fresh_config(loaded: Any, settings: Any, training: Json, *, output: Path,
                           evaluation_id: str, started: float, hard_finish: float) -> Any:
    import math
    from dataclasses import replace

    from gf_cli.config import LoadedConfig
    from gf_cli.hpo_config import materialize_hpo_run
    from gf_common.domain import clone
    from gf_common.hpo_checkpoint_evaluation import checkpoint_evaluation_concurrency
    if (type(started) not in (int, float) or not math.isfinite(started)
            or type(hard_finish) not in (int, float) or not math.isfinite(hard_finish)):
        raise ContractError('finite original evaluation/session deadline required')
    base = materialize_hpo_run(loaded, settings, learning_seed=training['training_seed'], run_id=training['run_id'])
    run = replace(base.config.run, split='validation', name=evaluation_id, output_dir=str(output.parent),
        seeds=loaded.config.evaluation_game_seeds, sampling_seeds=(loaded.config.sampler_seed,), pairs_per_seed=1,
        concurrency=checkpoint_evaluation_concurrency(loaded.config.checkpoint_evaluation, base.config.run.concurrency))
    if started + run.wall_seconds > hard_finish:
        raise TimeoutError('original hard session finish cannot fit the full evaluation wall')
    config = replace(base.config, run=run)
    raw = clone(asdict(config))
    return LoadedConfig(config, raw, digest(raw), base.inputs)


def _fresh_evaluation_plan(loaded: Any, campaign: Json, parent: Json, binding: Any, projected: Any, *,
                           output: Path, evaluation_id: str, ticket: str, started: float,
                           opponents: dict[str, RuntimePolicyBinding] | None = None) -> Any:
    from gf_cli.hpo_evaluation import HpoEvaluationPlan
    from gf_common.card_instance_collection import (
        hpo_evaluation_baseline_fields,
        hpo_evaluation_groups,
    )
    from gf_common.domain import clone
    from gf_common.schedule import serialize_schedule
    actions = loaded.base.config.actions
    opponent = checkpoint_evaluation_opponent(loaded.config.checkpoint_evaluation)
    if opponents is None:
        opponents = scheduled_evaluation_opponent_bindings(actions, opponent, len(loaded.config.evaluation_game_seeds))
    bindings = {parent['policy_label']: binding, **opponents}
    checkpoint = 'checkpoint_receipt_sha256' in parent
    link = {**hpo_evaluation_baseline_fields(actions, opponent, checkpoint=checkpoint),
        'kind': 'hpo-evaluation-linkage', 'campaign_id': campaign['campaign_id'],
        'evaluation_id': evaluation_id, 'gpu_ticket': ticket, 'purpose': 'checkpoint' if checkpoint else 'objective',
        'conditions_sha256': campaign['conditions_sha256'], 'left_parent': parent, 'right_parent': None,
        'game_seeds': list(loaded.config.evaluation_game_seeds), 'learner_seats': {}, 'schedule_digest': '0' * 64,
        'policy_registry_digest': digest({key: asdict(value) for key, value in bindings.items()})}
    groups = hpo_evaluation_groups(link)
    schedule = clone(serialize_schedule(groups, 4))
    link['learner_seats'] = {spec['episode_id']: spec['learner_viewer'] for group in schedule for spec in group['episodes']}
    link['schedule_digest'] = digest(schedule)
    run = projected.config.run
    wall = started + run.wall_seconds
    return HpoEvaluationPlan.create(groups, bindings, output, link, started_monotonic=started,
        admission_deadline=started + run.admission_seconds, execution_deadline=started + run.execution_seconds,
        work_deadline=wall - run.report_reserve_seconds, wall_deadline=wall)


def _fresh_evaluation_request(loaded: Any, settings: Any, campaign: Json, training: Json,
                              parent: Json, binding: Any, *, output: Path, evaluation_id: str,
                              ticket: str, started: float, hard_finish: float) -> tuple[Any, Any]:
    """Pure existing Fresh recipe; native training is never an evaluation selector."""
    projected = _project_fresh_config(loaded, settings, training, output=output,
        evaluation_id=evaluation_id, started=started, hard_finish=hard_finish)
    plan = _fresh_evaluation_plan(loaded, campaign, parent, binding, projected, output=output,
        evaluation_id=evaluation_id, ticket=ticket, started=started)
    return projected, plan


class _RustHistoryAudit:
    """One actual historical parent lock/account; failure keeps both reachable."""
    def __init__(self) -> None:
        from contextlib import ExitStack
        self.parent_scope = ExitStack()
        self.pool: Any = None
        self._cleanup_children: list[Any] = []
        self.closed = False

    def close(self) -> None:
        from gf_training.group_pack_resources import close_resources
        from gf_training.rust_player_completion import _clear_failure_frames, _discard_failure_graph
        if self.closed:
            return
        _clear_failure_frames(self)
        close_resources(self, [])
        if self.pool is not None:
            self.pool.close()
        self.parent_scope.close()
        self.closed = True
        _discard_failure_graph(self)


def _read_rust_history(scope: _RustHistoryAudit, store: Any, loaded: Any, campaign: Json, proposal: Any,
                       seed: int, control: Any, deadline: float, *, evaluation: bool) -> tuple[Any, BaseException | None]:
    """Return the original error so all funded producer frames stop before close."""
    from gf_cli.hpo_evaluation import verify_seed_evaluation, verify_training_receipt
    from gf_common.artifacts import ArtifactPhaseAdmission
    from gf_training.group_pack_pool import PackedArtifactPool
    from gf_training.lineage import run_lock
    from gf_training.rust_player_completion import _capture_failure_graph
    try:
        training, _ = store.get(f'proposals/{proposal.number:06}/seeds/{seed}/training.json')
        validate_seed_training(training)
        directory = Path(loaded.config.storage.parent_root) / training['run_id']
        from gf_common.rust_player import safe_component
        safe_component(training['run_id'])
        if (Path(training['run_path']) != directory or training['training_seed'] != seed
                or training['proposal_sha256'] != proposal.sha256):
            raise ContractError('historical seed differs from current exact parent/proposal namespace')
        ownership = scope.parent_scope.enter_context(run_lock(directory))
        scope.pool = PackedArtifactPool(max_owned_bytes=min(loaded.config.operating.source_budget_bytes,
            loaded.base.config.preprocessing.memory_budget_mib * 1024**2), deadline=deadline)
        phase = ArtifactPhaseAdmission(scope.pool.budget, loaded.config.operating.parent_budget_bytes,
            name='parent', phase='rust-hpo-history')
        options = {'control': control, 'ownership': ownership, 'pool': scope.pool, 'parent_budget': phase}
        value: Any
        if evaluation:
            value = verify_seed_evaluation(store, loaded, campaign, proposal, seed, deadline=deadline, **options)
        else:
            value = verify_training_receipt(store, loaded, campaign, proposal, seed, deadline=deadline, **options)
        return value, None
    except BaseException as error:  # noqa: BLE001 -- preserve cancellation/error until funded producer frames stop.
        _capture_failure_graph(scope, error)
        return None, error


def _verified_rust_history(store: Any, loaded: Any, campaign: Json, proposal: Any, seed: int, *,
                           control: Any, deadline: float, evaluation: bool) -> Any:
    from gf_training.rust_player_completion import _capture_failure_graph
    _current_context(store, loaded, campaign, proposal, seed, control)
    import math

    from gf_common.rust_player import deadline_seconds
    from gf_training.group_pack_resources import remaining
    hard_finish = deadline_seconds(_actual_campaign_clock(control)['hard_session_finish_bits'])
    if (type(deadline) not in (float, int) or not math.isfinite(deadline)
            or deadline > min(hard_finish, time.monotonic() + loaded.config.run_wall_seconds)):
        raise ContractError('historical audit cannot extend current configured operation/session wall')
    remaining(deadline)
    scope = _RustHistoryAudit()
    value, error = _read_rust_history(scope, store, loaded, campaign, proposal, seed, control, deadline, evaluation=evaluation)
    try:
        scope.close()
    except BaseException as cleanup:
        _capture_failure_graph(scope, cleanup)
        if error is None:
            raise
        error.add_note('actual historical audit cleanup remains owned: ' + type(cleanup).__name__)
    if error is not None:
        vars(error)['cleanup_owner'] = scope
        raise error
    return value


def verify_rust_training_history(store: CampaignStore, loaded: LoadedHPOConfig, campaign: Json, proposal: Proposal, seed: int, *,
                                  control: HostControl, deadline: float) -> Json:
    return _verified_rust_history(store, loaded, campaign, proposal, seed,
        control=control, deadline=deadline, evaluation=False)


def verify_rust_evaluation_history(store: CampaignStore, loaded: LoadedHPOConfig, campaign: Json, proposal: Proposal, seed: int, *,
                                    control: HostControl, deadline: float) -> tuple[object, str, str]:
    return _verified_rust_history(store, loaded, campaign, proposal, seed,
        control=control, deadline=deadline, evaluation=True)


class _RustEvaluationAttempt:
    """Actual one-attempt owners; never a job, Source or retirement capability."""
    def __init__(self) -> None:
        from contextlib import ExitStack
        self.parent_scope = ExitStack()
        self.pool: Any = None
        self.parent_budget: Any = None
        self.job: Any = None
        self.data: Any = None
        self.audit: Any = None
        self.ownership: Any = None
        self.parent: Any = None
        self.checkpoint_invocation: Any = None
        self.control: Any = None
        self.observation: Any = None
        self.native: Any = None
        self.native_result: Json | None = None
        self.metadata_charge: Any = None
        self.binding_charge: Any = None
        self.acquired: Any = None
        self.released: Any = None
        self.termination: Any = None
        self.admission_requested = self.collector_requested = False
        self.inputs_pending = False
        self.parent_released = False
        self._cleanup_children: list[Any] = []

    def reserve_config_metadata(self, projected: Any) -> None:
        # This distinct config is already live when the closed-parent audit starts.
        self.metadata_charge = self.parent_budget.reserve(
            32 * len(canonical(projected.effective).encode()) + 131072)

    def reserve_binding_metadata(self, binding: Any, *opponents: RuntimePolicyBinding) -> None:
        # Increment the SAME account with only the newly known binding portion.
        # Phase coupons cannot grow; a separate reserve(delta) is nonwaiting.
        if not opponents:
            opponents = (RuntimePolicyBinding('heuristic'),)
        self.binding_charge = self.parent_budget.reserve(32 * sum(
            len(canonical(asdict(value)).encode()) for value in (binding, *opponents)))

    def check_native_publication(self, manifest: Json, proof: Json) -> None:
        if self.native_result is None:
            return
        if (self.native_result["manifest_sha256"] != proof["manifest_sha256"]
                or self.native_result["descriptor_sha256"] != proof["storage"]["descriptor_sha256"]
                or manifest["execution_runtime"]["pid"] != self.native_result["pid"]):
            raise ContractError("native original archive differs from the reaped child result")

    def retire_inputs(self, error: BaseException) -> Any:
        from gf_cli.hpo_evaluation import _confirmed_evaluation_cleanup
        from gf_training.group_pack_resources import close_resources
        from gf_training.rust_player_completion import _clear_failure_frames, _discard_failure_graph
        _clear_failure_frames(self)
        if self.job is None:
            if self.admission_requested:
                raise ContractError('actual job admission effects remain uncertain')
        elif self.native is not None:
            self.native.require_retired()
        elif self.collector_requested:
            if self.observation is None:
                raise ContractError('actual started collector retirement observation required')
            self.observation.require_core_retired(error=error)
        else:
            if (self.inputs_pending or self.observation is not None and self.observation._core_phase != 'unentered'
                    or self.job.ledger._history):
                raise ContractError('actual collector/resource creation was attempted')
        if self.job is not None:
            self.termination = (self.job.confirm_termination() if self.job._receipt is None else
                self.job.require_confirmed_termination(self.job._receipt))
        if self.observation is not None:
            self.observation.release_artifacts()
        if self.data is not None:
            self.acquired = self.data.reference
            self.data.close(**({} if self.ownership is None else {'ownership': self.ownership}))
            self.released = self.data.release_reference
        close_resources(self, [])  # includes actual partially constructed inputs
        if self.audit is not None:
            self.audit.close()
            self.audit = None
        self.parent_scope.close()
        self.ownership = None
        if self.parent is not None and not self.parent_released:
            self.parent.close()
            self.control.release_parent()
            self.parent_released = True
        if self.checkpoint_invocation is not None and not self.parent_released:
            self.release_checkpoint_invocation()
        if self.observation is not None:
            # A started collector needs its original outer proof. An unentered
            # one instead has the actual empty-stage/ledger/job proof above.
            if self.collector_requested:
                _confirmed_evaluation_cleanup(error, self.observation, self.job,
                    [(self.data.directory, self.acquired)], {id(self.acquired): self.released})
            self.observation = None
        if self.binding_charge is not None:
            self.binding_charge.close()
            self.binding_charge = None
        if self.metadata_charge is not None:
            self.metadata_charge.close()
            self.metadata_charge = None
        if self.pool is not None:
            self.pool.close()
        _discard_failure_graph(self)
        return self.termination

    def release_checkpoint_invocation(self) -> None:
        self.checkpoint_invocation.close()
        self.ownership = None
        self.control.release_parent()
        self.parent_released = True


def _actual_campaign_clock(control: HostControl) -> Json:
    from gf_common.rust_player import validate_campaign_clock
    from gf_training.rust_player_supervision import read_control_record
    bootstrap = control.campaign_bootstrap
    clock, checksum = read_control_record(Path(bootstrap['session_clock_path']), control.root)
    validate_campaign_clock(clock)
    if checksum != bootstrap['session_clock_sha256']:
        raise ContractError('actual current campaign clock differs from authenticated bootstrap')
    return clock


def _closed_rust_checkpoint(store: CampaignStore, loaded: LoadedHPOConfig, campaign: Json, proposal: Proposal, *,
                            directory: Path, generation: int, invocation: ColdFinalizedRustInvocation,
                            control: HostControl, deadline: float) -> tuple[Any, ...]:

    from gf_cli.hpo_evaluation import _checkpoint_state_facts
    from gf_common.rust_player import deadline_seconds, safe_component, validate_campaign_awaiting
    from gf_training.hpo_gpu_lease import _GLOBAL_ROOT, require_resolved_namespace
    from gf_training.rust_player_evaluation import _policy_binding, rust_checkpoint_facts
    from gf_training.rust_player_supervision import read_control_record

    state, facts, admission = rust_checkpoint_facts(invocation)
    bootstrap = _current_context(store, loaded, campaign, proposal, facts['training_seed'], control)
    if (invocation.cold._control is not control or invocation._parent_directory != directory
            or admission['context']['campaign_id'] != campaign['campaign_id']):
        raise ContractError('checkpoint requires the SAME closed Rust invocation and campaign control')
    awaiting, awaiting_sha = read_control_record(
        control.root / 'awaiting' / (safe_component(admission['operation_id']) + '.json'), control.root)
    validate_campaign_awaiting(awaiting)
    if (awaiting['proposal_no'] != proposal.number or awaiting['learning_seed'] != facts['training_seed']
            or awaiting['run_id'] != facts['run_id'] or awaiting['run_path'] != str(directory)
            or awaiting['campaign_id'] != campaign['campaign_id'] or awaiting['supervision_id'] != control.root.name
            or awaiting['session_clock_sha256'] != bootstrap['session_clock_sha256']
            or awaiting['config_sha256'] != facts['config_sha256']
            or awaiting['runtime_binding_sha256'] != facts['runtime_binding_sha256']
            or awaiting['operation_sha256'] != control.operation_sha256
            or awaiting['operation_path'] != str(control.operation_path)):
        raise ContractError('actual checkpoint differs from its original proposal/seed awaiting operation')
    facts['awaiting_sha256'] = awaiting_sha
    clock = _actual_campaign_clock(control)
    if (time.monotonic() >= deadline_seconds(clock['soft_dispatch_finish_bits'])
            or deadline > min(deadline_seconds(clock['hard_session_finish_bits']),
                deadline_seconds(admission['deadlines']['finish_bits']))):
        raise TimeoutError('original Rust checkpoint/session window cannot fit the evaluation budget')
    base = _checkpoint_state_facts(state, loaded, campaign, proposal, directory=directory, generation=generation)
    # The actual local/supervised receipt pair survives handoff as compact DATA.
    physical = invocation.cold.physical_termination.global_observation()
    require_resolved_namespace()
    saved, _ = read_control_record(_GLOBAL_ROOT / 'jobs' / admission['global_ticket'] / 'termination.json', _GLOBAL_ROOT)
    if canonical(physical) != canonical(saved):
        raise ContractError('checkpoint physical termination differs from original global record')
    label, binding = _policy_binding(state, facts)
    return facts, physical, base, label, binding


def _expected_fresh_linkage(loaded: LoadedHPOConfig, facts: tuple[Any, ...], *, checkpoint: bool = False) -> Json:
    """Only bounded scalar identities survive the retired plan/config graphs."""
    from gf_common.card_instance_collection import (
        hpo_evaluation_baseline_fields,
        hpo_evaluation_groups,
    )
    from gf_common.domain import clone
    from gf_common.schedule import serialize_schedule
    (campaign_id, evaluation_id, ticket, conditions_sha, parent_fields, registry_sha, schedule_sha) = facts
    names = ('run_id', 'run_path', 'training_seed', 'generation', 'generation_sha256',
        'inference_sha256', 'checkpoint_receipt_sha256' if checkpoint else 'source_receipt_sha256', 'policy_label')
    opponent = checkpoint_evaluation_opponent(loaded.config.checkpoint_evaluation)
    link = {**hpo_evaluation_baseline_fields(loaded.base.config.actions, opponent, checkpoint=checkpoint),
        'kind': 'hpo-evaluation-linkage', 'campaign_id': campaign_id,
        'evaluation_id': evaluation_id, 'gpu_ticket': ticket, 'purpose': 'checkpoint' if checkpoint else 'objective',
        'conditions_sha256': conditions_sha, 'left_parent': dict(zip(names, parent_fields, strict=True)),
        'right_parent': None, 'game_seeds': list(loaded.config.evaluation_game_seeds),
        'learner_seats': {}, 'schedule_digest': schedule_sha, 'policy_registry_digest': registry_sha}
    schedule = clone(serialize_schedule(hpo_evaluation_groups(link), 4))
    if digest(schedule) != schedule_sha:
        raise ContractError('retired request differs from original deterministic Fresh schedule')
    link['learner_seats'] = {spec['episode_id']: spec['learner_viewer'] for group in schedule for spec in group['episodes']}
    return link


def final_evaluation_fits(*, started: float, wall_seconds: float, soft_finish: float, hard_finish: float) -> bool:
    return started < soft_finish and started + wall_seconds <= hard_finish


class _FinalEvaluationDeferred(TimeoutError):
    """The current session ended before any final evaluation intent or admission."""


async def _run_rust_evaluation(scope: _RustEvaluationAttempt, store: Any, loaded: Any, campaign: Json,
                               proposal: Any, training: Json, *, output: Path, soft_finish: float,
                               hard_finish: float, progress: Any,
                               checkpoint: _CheckpointRequest | None = None) -> tuple[Any, BaseException | None]:
    import uuid

    from gf_cli.hpo_evaluation import (
        _check_live_evaluation_storage,
        _checkpoint_intent_fields,
        _HpoEvaluationCleanupObservation,
    )
    from gf_common.artifacts import ArtifactPhaseAdmission
    from gf_common.card_instance_collection import (
        checked_hpo_evaluation_parent,
        hpo_evaluation_baseline_fields,
    )
    from gf_common.hpo_progress import observe
    from gf_training.group_pack_pool import PackedArtifactPool
    from gf_training.hpo_gpu_lease import JobContext, admit_gpu_job
    from gf_training.lineage import run_lock
    from gf_training.rust_player_completion import _capture_failure_graph
    from gf_training.rust_player_evaluation import RustEvaluationData, final_policy_binding
    try:
        seed = training['training_seed']
        folder = f'proposals/{proposal.number:06}/seeds/{seed}' if checkpoint is None else checkpoint.folder
        v2_final = checkpoint is None and getattr(loaded, 'effective', {}).get('training_opponents', {}).get('version') == '2'
        cutoff = _FinalEvaluationDeferred if v2_final else TimeoutError
        if store.exists(folder + '/evaluation.intent.json'):
            raise ContractError('interrupted evaluation cannot be restarted or requalified')
        if checkpoint is None:
            started = time.monotonic()
            if not final_evaluation_fits(started=started, wall_seconds=loaded.config.run_wall_seconds,
                    soft_finish=soft_finish, hard_finish=hard_finish):
                raise cutoff('original session cannot dispatch this full Fresh evaluation')
            evaluation_id = str(uuid.uuid4())
            # Materialize ONCE; the same graph backs the original intent and plan.
            projected = _project_fresh_config(loaded, proposal.settings, training, output=output,
                evaluation_id=evaluation_id, started=started, hard_finish=hard_finish)
            intent_fields = {'training_receipt_sha256': store.get(folder + '/training.json')[1]}
        else:
            started, evaluation_id = checkpoint.started, checkpoint.evaluation_id
            projected = checkpoint.take_projected()
            intent_fields = _checkpoint_intent_fields(checkpoint)
        opponent = checkpoint_evaluation_opponent(loaded.config.checkpoint_evaluation)
        actions = loaded.base.config.actions
        if isinstance(opponent, dict):
            baselines = hpo_evaluation_baseline_fields(actions, opponent, checkpoint=checkpoint is not None)
            intent_fields['evaluation_opponents'] = baselines['baseline_opponents']
        run, config_sha = projected.config.run, projected.sha256
        _check_live_evaluation_storage(output, projected)
        if time.monotonic() >= soft_finish:
            raise cutoff('original soft dispatch finish before evaluation intent')
        store.put(folder + '/evaluation.intent.json', {'schema_version': 1, 'kind': 'hpo-evaluation-intent',
            'evaluation_id': evaluation_id, 'directory': str(output), 'config_sha256': config_sha,
            'started_unix': time.time(), 'started_monotonic': started, **intent_fields})
        if time.monotonic() >= soft_finish:
            raise TimeoutError('original soft dispatch finish before evaluation admission')
        scope.admission_requested = True
        scope.job = admit_gpu_job(JobContext(campaign['campaign_id'], evaluation_id, 'evaluation', training['run_id'], evaluation_id),
            global_cuda_bytes=loaded.config.operating.managed_cuda_bytes,
            max_workers=loaded.config.operating.max_participant_workers)
        scope.inputs_pending = True  # notification/ref/FD construction is not known-empty
        store.put(folder + '/evaluation.admission.json', {'schema_version': 1, 'kind': 'hpo-evaluation-admission',
            'gpu_ticket': scope.job.ticket, 'evaluation_id': evaluation_id})
        scope.pool = PackedArtifactPool(max_owned_bytes=loaded.config.operating.source_budget_bytes,
            deadline=started + run.wall_seconds - run.report_reserve_seconds)
        scope.parent_budget = ArtifactPhaseAdmission(scope.pool.budget, loaded.config.operating.parent_budget_bytes,
            name='parent', phase='rust-hpo-evaluation')
        scope.reserve_config_metadata(projected)
        if checkpoint is not None:
            scope.ownership = scope.checkpoint_invocation._ownership
            label, binding = checkpoint.policy_label, checkpoint.binding
            parent = checkpoint.parent
        elif scope.parent is not None:
            scope.parent.require()
            if scope.parent._invocation.cold._control is not scope.control:
                raise ContractError('live Parent differs from SAME current campaign control')
            state, metadata = scope.parent.state, scope.parent.metadata
            _materialized(loaded, campaign, proposal, seed, state, metadata, Path(training['run_path']))
            validate_seed_binding(training, metadata, source_sha256=training['source_receipt_sha256'],
                termination_sha256=training['gpu_termination_sha256'])
            scope.ownership = scope.parent._invocation._ownership
        else:
            scope.ownership = scope.parent_scope.enter_context(run_lock(Path(training['run_path'])))
            scope.audit = open_closed_rust_parent(store, loaded, campaign, proposal, seed, control=scope.control,
                ownership=scope.ownership, pool=scope.pool, parent_budget=scope.parent_budget,
                deadline=started + run.execution_seconds)
            state, metadata = scope.audit.state, scope.audit.metadata
        if checkpoint is None:
            label, binding = final_policy_binding(state, metadata)
            parent = checked_hpo_evaluation_parent({**{name: training[name] for name in
                ('run_id', 'run_path', 'training_seed', 'generation', 'generation_sha256', 'inference_sha256', 'source_receipt_sha256')},
                'policy_label': label})
            del state, metadata
        opponents = scheduled_evaluation_opponent_bindings(actions, opponent, len(loaded.config.evaluation_game_seeds))
        scope.reserve_binding_metadata(binding, *opponents.values())
        plan = _fresh_evaluation_plan(loaded, campaign, parent, binding, projected,
            output=output, evaluation_id=evaluation_id, ticket=scope.job.ticket, started=started, opponents=opponents)
        if checkpoint is not None:
            scope.data = RustEvaluationData.from_checkpoint(scope.checkpoint_invocation, binding, label,
                checkpoint_sha256=checkpoint.receipt_sha256, checkpoint=checkpoint.facts,
                evaluation_job=scope.job, pool=scope.pool, parent_budget=scope.parent_budget, pin=scope.job.ticket)
            scope.release_checkpoint_invocation()
        elif scope.parent is not None:
            scope.data = RustEvaluationData.from_parent(scope.parent, binding, label,
                evaluation_job=scope.job, pool=scope.pool, parent_budget=scope.parent_budget, pin=scope.job.ticket)
            scope.parent.close()
            scope.ownership = None
            scope.control.release_parent()
            scope.parent_released = True
        else:
            scope.data = RustEvaluationData.from_completed(scope.audit, binding, label,
                evaluation_job=scope.job, pool=scope.pool, parent_budget=scope.parent_budget, pin=scope.job.ticket)
            scope.audit.close()
            scope.audit = None
            scope.parent_scope.close()
        scope.ownership = None
        native = checkpoint_native_evaluation(loaded.config.checkpoint_evaluation)
        if not native:
            scope.observation = _HpoEvaluationCleanupObservation(plan, scope.job, scope.data.provider)
        scope.inputs_pending = False
        link = plan.linkage
        names = ('run_id', 'run_path', 'training_seed', 'generation', 'generation_sha256',
            'inference_sha256', 'source_receipt_sha256' if checkpoint is None else 'checkpoint_receipt_sha256', 'policy_label')
        facts = (link['campaign_id'], link['evaluation_id'], link['gpu_ticket'], link['conditions_sha256'],
            tuple(link['left_parent'][name] for name in names), link['policy_registry_digest'], link['schedule_digest'])
        scope.collector_requested = True
        if native:
            from gf_cli.rust_player_native_evaluation import NativeEvaluationProcess

            scope.native = NativeEvaluationProcess(scope.job, publication_deadline=plan.work_deadline,
                retirement_deadline=plan.wall_deadline)
            scope.native_result = await scope.native.collect(projected, plan, scope.data,
                native_identity=campaign["conditions"]["evaluation_native_identity"], progress=progress)
            observe(progress, {"phase": "cleanup"})
            return (facts, str(plan.output), config_sha), None
        from gf_cli.card_instance import collect_hpo_evaluation
        result = await collect_hpo_evaluation(projected, plan, gpu_job=scope.job, artifact_inputs=scope.data.provider,
            _cleanup_observation=scope.observation, _rust_evaluation_data=scope.data, progress=progress)
        if result.report.get('healthy') is not True:
            raise ContractError('primary evaluation did not finish/save/clean up normally')
        observe(progress, {'phase': 'cleanup'})
        return (facts, str(result.directory), config_sha), None
    except BaseException as error:  # noqa: BLE001 -- preserve cancellation/error until funded producer frames stop.
        _capture_failure_graph(scope, error)
        return None, error


async def evaluate_rust_seed(store: CampaignStore, loaded: LoadedHPOConfig, campaign: Json, proposal: Proposal,
                              training: Json, *, control: HostControl, output: Path, soft_finish: float,
                              hard_finish: float, completion: ColdFinalizedRustParent | None = None,
                              progress: Any = None) -> Json:
    """One true Fresh evaluation; actual callers persist exact seed2 beforehand."""
    from gf_cli.hpo_evaluation import (
        _copy_failed_evaluation_receipt,
        _projection,
        campaign_evaluation_runtime,
        check_evaluation_receipt_runtime,
        evaluation_receipt_runtime_fields,
        require_native_evaluation_process,
        verify_saved_evaluation,
    )
    from gf_common.domain import clone
    from gf_common.hpo_progress import finite_number, observe
    from gf_common.rust_player import deadline_seconds
    from gf_training.rust_player_completion import ColdFinalizedRustParent, _capture_failure_graph
    from gf_training.structured_rollout import _owned_bytes
    seed = integer(training.get('training_seed') if type(training) is dict else None, 0)
    _current_context(store, loaded, campaign, proposal, seed, control)
    validate_seed_training(training)
    clock = _actual_campaign_clock(control)
    if (type(soft_finish) not in (float, int) or type(hard_finish) not in (float, int)
            or soft_finish != deadline_seconds(clock['soft_dispatch_finish_bits'])
            or hard_finish != deadline_seconds(clock['hard_session_finish_bits'])):
        raise ContractError('evaluation requires the SAME original authenticated session cutoffs')
    folder = f"proposals/{proposal.number:06}/seeds/{training['training_seed']}"
    durable, training_sha = store.get(folder + '/training.json')
    source, source_sha = store.get(folder + '/source-validation.json')
    physical, physical_sha = store.get(folder + '/training-gpu-termination.json')
    validate_seed_binding(training, source, source_sha256=source_sha, termination_sha256=physical_sha)
    if durable != training or training['proposal_sha256'] != proposal.sha256:
        raise ContractError('evaluation requires the already durable exact seed2 training receipt')
    if completion is not None:
        if type(completion) is not ColdFinalizedRustParent:
            raise ContractError('actual qualified live Rust Parent required')
        completion.require()
        if (completion._invocation.cold._control is not control or completion.metadata != source
                or completion._invocation.cold.physical_termination.global_observation() != physical):
            raise ContractError('actual live Parent differs from durable Source/physical receipt pair')
    # The caller's immutable validated inputs remain borrowed; newly materialized
    # plan/config graphs live only in the inner attempt's receiving account.
    del durable, source, physical
    scope = _RustEvaluationAttempt()
    scope.parent, scope.control = completion, control
    outcome, original = await _run_rust_evaluation(scope, store, loaded, campaign, proposal, training,
        output=output, soft_finish=soft_finish, hard_finish=hard_finish, progress=progress)
    marker = original if original is not None else ContractError('actual Fresh core retirement')
    try:
        scope.retire_inputs(marker)
    except BaseException as cleanup:
        _capture_failure_graph(scope, cleanup)
        if original is None or isinstance(original, _FinalEvaluationDeferred):
            raise
        original.add_note('actual Rust evaluation cleanup remains owned: ' + type(cleanup).__name__)
        vars(original)['cleanup_owner'] = scope
        raise original
    if isinstance(original, _FinalEvaluationDeferred):
        if (scope.admission_requested or scope.job is not None or store.exists(folder + '/evaluation.intent.json')
                or completion is not None and not scope.parent_released):
            raise ContractError('evaluation deferral requires positive retirement before durable intent') from original
        if vars(original).get('cleanup_owner') is scope:
            vars(original).pop('cleanup_owner')
        raise original
    if original is not None:
        if scope.termination is not None:
            _copy_failed_evaluation_receipt(original, store, folder + '/evaluation-failed-gpu-termination.json',
                scope.job._admission['context']['evaluation_id'], scope.termination)
            try:
                scope.job.close()
            except BaseException as cleanup:  # noqa: BLE001 -- original collector error and uncertain close both remain owned.
                _capture_failure_graph(scope, cleanup)
                original.add_note('actual confirmed job close remains uncertain: ' + type(cleanup).__name__)
        vars(original)['cleanup_owner'] = scope
        raise original
    facts, directory_text, config_sha = outcome
    link = _expected_fresh_linkage(loaded, facts)
    try:
        observe(progress, {'phase': 'source'})
        # Independent legacy audit allowance is sequential: receiving pool is
        # positively closed and no original plan/provider/core graph survives.
        manifest, proof = verify_saved_evaluation(Path(directory_text), loaded, link, deadline=scope.pool.deadline,
            extra_owned_bytes=_owned_bytes(link), evaluation_runtime=campaign_evaluation_runtime(loaded))
        scope.check_native_publication(manifest, proof)
        intent, _ = store.get(folder + '/evaluation.intent.json')
        if (manifest['config_hash'] != config_sha or intent['config_sha256'] != config_sha
                or intent['training_receipt_sha256'] != training_sha
                or intent.get('evaluation_opponents') != link.get('baseline_opponents')
                or intent['evaluation_id'] != link['evaluation_id'] or intent['directory'] != directory_text):
            raise ContractError('saved evaluation differs from original intent/config/training bytes')
        termination = scope.job.require_confirmed_termination(scope.termination)
        physical = clone(asdict(termination))
        require_native_evaluation_process(manifest, physical, conditions=campaign.get("conditions", {}))
        gpu_sha = store.put(folder + '/evaluation-gpu-termination.json', physical)
        receipt = {'schema_version': 1, 'kind': 'hpo-seed-evaluation', 'training_receipt_sha256': training_sha,
            'linkage_sha256': digest(link), 'manifest_sha256': proof['manifest_sha256'],
            'originals_digest': proof['source_set_sha256'],
            'projection': _projection(manifest, training, training['source_receipt_sha256'], campaign['conditions_sha256']),
            'conditions_sha256': campaign['conditions_sha256'], 'pin_acquire_sha256': scope.acquired.receipt_sha256,
            'pin_release_sha256': scope.released.receipt_sha256, 'gpu_termination_sha256': gpu_sha,
            'directory': directory_text, 'linkage': link, 'config_sha256': config_sha}
        receipt.update(evaluation_receipt_runtime_fields(manifest))
        check_evaluation_receipt_runtime(receipt, manifest)
        scope.job.require_confirmed_termination(termination)
        scope.job.close()
        started = intent.get('started_monotonic')
        if started is not None and finite_number(started) and (elapsed := time.monotonic() - started) >= 0.:
            receipt['elapsed_seconds'] = elapsed
        store.put(folder + '/evaluation.json', receipt)
        return receipt
    except BaseException as error:
        _capture_failure_graph(scope, error)
        # The job remains owned with its original receipt and all actual failed
        # verifier owners remain attached. No failed audit produces an objective.
        raise


async def _evaluate_rust_checkpoint(store: CampaignStore, loaded: LoadedHPOConfig, campaign: Json, proposal: Proposal,
                                    request: _CheckpointRequest, *, output: Path, control: HostControl,
                                    invocation: ColdFinalizedRustInvocation, progress: Any) -> Json:
    from gf_cli.hpo_evaluation import (
        _checkpoint_panel_receipt,
        _copy_failed_evaluation_receipt,
        campaign_evaluation_runtime,
        require_native_evaluation_process,
        verify_saved_evaluation,
    )
    from gf_common.hpo_progress import observe
    from gf_common.rust_player import deadline_seconds
    from gf_training.rust_player_completion import _capture_failure_graph
    from gf_training.structured_rollout import _owned_bytes

    clock = _actual_campaign_clock(control)
    scope = _RustEvaluationAttempt()
    scope.checkpoint_invocation, scope.control = invocation, control
    outcome, original = await _run_rust_evaluation(scope, store, loaded, campaign, proposal, request.facts,
        output=output, soft_finish=deadline_seconds(clock['soft_dispatch_finish_bits']),
        hard_finish=request.wall_deadline, progress=progress, checkpoint=request)
    marker = original if original is not None else ContractError('actual Fresh checkpoint retirement')
    try:
        scope.retire_inputs(marker)
    except BaseException as cleanup:
        _capture_failure_graph(scope, cleanup)
        if original is None:
            raise
        original.add_note('actual Rust checkpoint cleanup remains owned: ' + type(cleanup).__name__)
        vars(original)['cleanup_owner'] = scope
        raise original
    if original is not None:
        if scope.termination is not None:
            try:
                scope.job.close()
            except BaseException as cleanup:  # noqa: BLE001 -- keep the exact original job cleanup failure.
                _capture_failure_graph(scope, cleanup)
                original.add_note('actual confirmed job close remains uncertain: ' + type(cleanup).__name__)
            else:
                _copy_failed_evaluation_receipt(original, store, request.folder + '/evaluation-failed-gpu-termination.json',
                    request.evaluation_id, scope.termination)
                if vars(original).get('cleanup_owner') is scope:
                    vars(original).pop('cleanup_owner')
        elif vars(original).get('cleanup_owner') is scope:
            # The checkpoint borrower and all empty-stage owners retired.
            vars(original).pop('cleanup_owner')
        raise original
    facts, directory_text, _config_sha = outcome
    link = _expected_fresh_linkage(loaded, facts, checkpoint=True)
    try:
        observe(progress, {'phase': 'source'})
        manifest, proof = verify_saved_evaluation(Path(directory_text), loaded, link,
            deadline=scope.pool.deadline, extra_owned_bytes=_owned_bytes(link),
            evaluation_runtime=campaign_evaluation_runtime(loaded))
        scope.check_native_publication(manifest, proof)
        termination = scope.job.require_confirmed_termination(scope.termination)
        from gf_common.domain import clone
        require_native_evaluation_process(manifest, clone(asdict(termination)), conditions=campaign.get("conditions", {}))
        receipt = _checkpoint_panel_receipt(store, request, manifest, proof, link=link,
            directory=directory_text, acquired=scope.acquired, released=scope.released, termination=termination)
        scope.job.close()
        store.put(request.folder + '/evaluation.json', receipt)
        return receipt
    except BaseException as error:
        _capture_failure_graph(scope, error)
        if 'hpo_verifier_cleanup_owner' not in vars(error):
            try:
                scope.job.close()
            except BaseException as cleanup:  # noqa: BLE001 -- keep the exact original job cleanup failure.
                _capture_failure_graph(scope, cleanup)
                error.add_note('actual confirmed job close remains uncertain: ' + type(cleanup).__name__)
            else:
                _copy_failed_evaluation_receipt(error, store, request.folder + '/evaluation-failed-gpu-termination.json',
                    request.evaluation_id, scope.termination)
                if vars(error).get('cleanup_owner') is scope:
                    vars(error).pop('cleanup_owner')
        raise


class _LiveValidationPrestart(ContractError):
    """A bounded panel was denied before any park request or subprocess effect."""


def _park_tensor(value: Any) -> Json:
    import torch

    # One tensor transfer at a time, only at opted-in verification boundaries.
    data = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    storage = value.untyped_storage()
    return {"content": hashlib.sha256(data).hexdigest(), "dtype": str(value.dtype),
        "shape": list(value.shape), "stride": list(value.stride()), "offset": value.storage_offset(),
        "storage": [str(value.device), storage.data_ptr(), storage.nbytes()]}


def _parked_trainer_state(ops: Any) -> Json:
    """Observe the original quiescent trainer without retaining tensor storage."""
    import os

    import numpy as np
    import torch

    from gf_models.rust_player import serialized_torch

    registry, runtime = ops.registry, ops.collector.runtime
    learner, service = registry.local.learner, registry.service
    admission = ops.admission.observation
    if (os.getpid() != admission["host"]["pid"] or runtime.dispatcher.checkpoint_references()
            or runtime._active_routes or runtime._holds or any(service.references.values())):
        raise ContractError("continuation verification requires the original retired participant scopes")

    def network(module: Any) -> Json:
        return {"owner": id(module), "modes": {name: child.training for name, child in module.named_modules()},
            "parameters": {name: _park_tensor(value) for name, value in module.named_parameters()},
            "buffers": {name: _park_tensor(value) for name, value in module.named_buffers()}}

    def graph(value: Any) -> Json:
        return {"owner": id(value), "graph": id(value.graph), "stream": id(value.stream),
            "pool": value.pool, "checkpoint": value.checkpoint,
            "root_storage": {str(dtype): tensor.untyped_storage().data_ptr()
                for dtype, tensor in value.roots.items()}}

    with serialized_torch():
        rng_name, rng_keys, rng_pos, rng_gauss, rng_cached = np.random.get_state()
        adam = learner.optimizer
        return {"host": dict(admission["host"]), "service": registry.service_id, "optimizer_owner": id(adam),
            "network": network(learner.network),
            "adam_groups": adam.state_dict()["param_groups"], "optimizer_steps": learner.steps,
            "adam": {name: {key: _park_tensor(value) for key, value in adam.state.get(parameter, {}).items()}
                for name, parameter in learner.network.named_parameters()},
            "torch_cpu_rng": torch.get_rng_state().tolist(),
            "torch_cuda_rng": [state.tolist() for state in torch.cuda.get_rng_state_all()]
                if torch.cuda.is_initialized() else [],
            "numpy_global_rng": [rng_name, rng_keys.tolist(), rng_pos, rng_gauss, rng_cached],
            "shuffle_rng": learner.shuffle.bit_generator.state,
            "parent_controls": json.loads(canonical(registry.records[registry.state["updates"]]["parent_controls"])),
            "counters": {key: registry.state[key] for key in ("updates", "used_decisions", "collected_decisions",
                "accepted_decisions", "optimizer_steps")},
            "resident": {key: network(module) for key, module in service.registry.networks.items()},
            "vacant": {key: network(module) for key, module in service._vacant.items()},
            "inference_banks": {str(key): [[stat.st_dev, stat.st_ino, stat.st_size]
                for stat in (os.fstat(bank.fileno()) for bank in policy.inference.banks)]
                for key, policy in registry.policies.items()},
            "slot_graphs": {str(id(module)): graph(value) for module, (value, _) in service._slot_graphs.items()},
            "collection_graph": None if service._collection_graph is None else graph(service._collection_graph),
            "graph_counters": [service._slot_captures, service._slot_rebindings, service._graph_replays],
            "source_settlement": getattr(ops, "last_consumer_settlement_sha256", None),
            "live_participant_references": 0}


class LiveRustValidation:
    """Evaluate committed v2 generations while the original trainer stays parked."""

    def __init__(self, store: CampaignStore, loaded: LoadedHPOConfig, campaign: Json,
                 proposal: Proposal, *, progress: Any = None) -> None:
        self.store, self.loaded, self.campaign, self.proposal = store, loaded, campaign, proposal
        self.progress = progress
        self._last: tuple[int, str] | None = None
        self._skipped: tuple[int, str] | None = None

    def due(self, ops: Any, state: Json, *, terminal: bool = False) -> bool:
        from gf_cli.hpo_evaluation import live_checkpoint_due

        if state["used_decisions"] == ops.config.hpo_spec["decision_budget"]:
            return False
        schedule = self.loaded.config.checkpoint_evaluation
        return live_checkpoint_due(ops.config.hpo_spec["training_opponents"],
            () if schedule is None else schedule.updates, state["updates"], terminal=terminal)

    async def __call__(self, ops: Any, state: Json, *, terminal: bool) -> None:
        if not self.due(ops, state, terminal=terminal):
            return
        generation = state["updates"]
        if self._last == (generation, state["generation_sha256"]):
            return  # One successful panel for the coincident schedule triggers.
        if self._skipped is not None and self._skipped[0] == generation:
            if terminal:
                raise _LiveValidationPrestart(self._skipped[1])
            return
        folder = _live_evaluation_folder(self.proposal, state["seed"], generation)
        try:
            await self._evaluate(ops, state)
        except _LiveValidationPrestart as error:
            reason = str(error)
            self.store.put(folder + "/status.json", {"schema_version": 2,
                "kind": "hpo-live-validation-status-v2", "generation": generation, "run_id": state["run_id"],
                "status": "skipped", "reason": reason, "attempted": False})
            self._skipped = generation, reason
            if terminal:
                raise
            return
        except Exception as error:
            self.store.put(folder + "/status.json", {"schema_version": 2,
                "kind": "hpo-live-validation-status-v2", "generation": generation, "run_id": state["run_id"],
                "status": "failed", "reason": type(error).__name__,
                "attempted": self.store.exists(folder + "/intent.json")})
            raise
        self._last = generation, state["generation_sha256"]

    async def _evaluate(self, ops: Any, state: Json) -> None:
        import fcntl
        import os
        import tempfile

        import torch

        from gf_cli.hpo_evaluation import (
            _check_live_evaluation_storage,
            _checkpoint_projection_config,
            campaign_evaluation_runtime,
            checkpoint_panel_projection,
            verify_saved_evaluation,
        )
        from gf_common.card_instance_collection import checked_hpo_checkpoint_parent
        from gf_common.hpo_progress import observe
        from gf_common.rust_player import (
            LINUX_F_ADD_SEALS,
            LINUX_REQUIRED_LAUNCH_SEALS,
            deadline_bits,
        )
        from gf_models.card_instance_artifacts import EXTERNAL_INPUT_CONTRACT
        from gf_models.rust_player import serialized_torch
        from gf_training.hpo_gpu_lease import _GLOBAL_ROOT
        from gf_training.rust_player_supervision import read_control_record

        invocation = ops.admission.observation
        ops.registry.require()
        registry, policy = ops.registry, ops.registry.current
        policy.require()
        runtime = ops.collector.runtime
        account = ops.device_account
        if (state is not registry.state or state["generation_sha256"] != policy.generation_sha256
                or registry.pending is not None or any(registry.service.references.values())
                or runtime.dispatcher.checkpoint_references() or runtime._active_routes or runtime._holds
                or account._active is not None or account._poisoned):
            raise ContractError("live panel requires the actual committed, quiescent training owners")
        # Done once per admitting boundary. The allocator's reservation includes
        # its live tensors, so charge the larger envelope plus the external context.
        with serialized_torch():
            torch.cuda.synchronize(0)
            allocated = torch.cuda.memory_allocated(0)
            reserved = torch.cuda.memory_reserved(0)
            free, total = torch.cuda.mem_get_info(0)
        retained = account.context_bytes + max(reserved,
            account.workspace_bytes + account.learner_tensor_bytes + account.retained_serving_bytes)
        available = min(free, invocation["budget"]["managed_cuda_bytes"] - retained)
        if available <= 0:
            raise _LiveValidationPrestart("resident trainer leaves no co-resident CUDA grant")

        started = time.monotonic()
        training_deadlines = ops.deadlines()
        schedule = self.loaded.config.checkpoint_evaluation
        max_wall = ops.config.run.wall_seconds if schedule is None else schedule.wall_seconds
        window = min(max_wall, training_deadlines["execution_bits"] - started)
        identifier = str(uuid.uuid4())
        output = self.store.directory / "evaluations" / identifier
        try:
            projected = _checkpoint_projection_config(ops.loaded, self.loaded,
                output=output, evaluation_id=identifier, wall_seconds=window)
        except TimeoutError as error:
            raise _LiveValidationPrestart("original execution cannot fit the panel finalization reserve") from error
        _check_live_evaluation_storage(output, projected)
        label, binding = policy.policy_binding()
        runtime_name = NATIVE_BATCHED_EVALUATION if checkpoint_native_evaluation(schedule) else "fresh"
        parent = {"run_id": state["run_id"], "run_path": str(registry.directory), "training_seed": state["seed"],
            "generation": state["updates"], "generation_sha256": policy.generation_sha256,
            "inference_sha256": policy.files["inference.json"], "policy_label": label}
        panel_sha = _live_panel_sha(self.loaded, self.campaign, parent["inference_sha256"])
        boundary_facts = {"schema_version": 2, "kind": "hpo-live-checkpoint-v2", **parent,
            "proposal_sha256": self.proposal.sha256, "train_config_sha256": state["config_sha256"],
            "used_decisions": state["used_decisions"], "source_manifest_sha256": getattr(ops, "last_source_manifest_sha256", None),
            "panel_sha256": panel_sha, "invocation_id": invocation["invocation_id"],
            "supervision_id": invocation["supervision_id"], "evaluation_id": identifier}
        folder = _live_evaluation_folder(self.proposal, state["seed"], state["updates"])
        if runtime_name == "fresh":
            assert binding.policy_options is not None
            binding = RuntimePolicyBinding(binding.model_id, {**binding.policy_options,
                "checkpoint": str(output.parent / f".{identifier}.inference")})
        opponent = checkpoint_evaluation_opponent(schedule)
        opponents = scheduled_evaluation_opponent_bindings(projected.config.actions, opponent,
            len(self.loaded.config.evaluation_game_seeds))
        try:
            charge = _fit_live_evaluator(projected, binding, opponents,
                pair_count=len(self.loaded.config.evaluation_game_seeds), available=available, runtime=runtime_name)
        except ContractError as error:
            raise _LiveValidationPrestart("configured panel width exceeds the co-resident CUDA grant") from error
        boundary_sha = self.store.put(folder + "/checkpoint.json", boundary_facts)
        link_parent = checked_hpo_checkpoint_parent({**parent, "checkpoint_receipt_sha256": boundary_sha})
        ticket = invocation["global_ticket"]
        plan = _fresh_evaluation_plan(self.loaded, self.campaign, link_parent, binding, projected,
            output=output, evaluation_id=identifier, ticket=ticket, started=started, opponents=opponents)
        if time.monotonic() >= plan.admission_deadline:
            raise _LiveValidationPrestart("panel admission expired before park")
        global_admission, global_sha = read_control_record(
            _GLOBAL_ROOT / "jobs" / ticket / "admission.json", _GLOBAL_ROOT)
        if global_admission["host_admission"] != invocation:
            raise ContractError("co-resident grant must come from the original training ticket")
        originals = {name: {"size": original.identity.st_size, "sha256": original.sha256}
            for name, original in policy._held.items()}
        descriptor_fds = tuple(policy._held[name].fd for name in ("inference.json", "weights.pt"))
        body = {"schema_version": 2, "runtime": runtime_name, "config": projected.effective,
            "config_sha256": projected.sha256, "base_config": ops.loaded.effective, "inputs": list(projected.inputs),
            "output": str(output), "linkage": plan.linkage, "bindings": {key: asdict(value) for key, value in plan.bindings.items()},
            "neural_inputs": {"input_contract": EXTERNAL_INPUT_CONTRACT,
                "policies": {label: policy.journal_metadata()}}, "originals": originals,
            "evaluation_native_identity": self.campaign["conditions"].get("evaluation_native_identity"),
            "managed_cuda_bytes": charge, "live_admission_sha256": global_sha, "panel_sha256": panel_sha,
            "started_bits": deadline_bits(started), "execution_deadline": plan.execution_deadline,
            "publication_deadline": plan.work_deadline, "cleanup_deadline": plan.wall_deadline,
            "live_deadlines": {f"{key}_bits": deadline_bits(getattr(plan, f"{key}_deadline"))
                for key in ("admission", "execution", "work", "wall")}}
        sealed = canonical(body).encode()
        boundary = {"schema_version": 2, "kind": "rust-player-live-evaluation-boundary-v2",
            "operation_sha256": ops.control.operation_sha256, "admission_sha256": digest(invocation),
            **{key: boundary_facts[key] for key in ("run_id", "invocation_id", "generation", "generation_sha256",
                "inference_sha256", "source_manifest_sha256", "panel_sha256", "evaluation_id")},
            "request_sha256": hashlib.sha256(sealed).hexdigest(),
            "retained_cuda_bytes": retained, "evaluator_peak_cuda_bytes": charge}
        self.store.put(folder + "/intent.json", {"schema_version": 2, "kind": "hpo-live-validation-intent-v2",
            "checkpoint_sha256": boundary_sha, "boundary_sha256": digest(boundary), "linkage": plan.linkage,
            "config_sha256": projected.sha256, "directory": str(output), "deadlines": body["live_deadlines"],
            "planned_trainer_bytes": retained, "planned_evaluator_bytes": charge,
            "trainer_allocated_bytes": allocated, "trainer_reserved_bytes": reserved,
            "device_free_bytes_at_park": free, "device_total_bytes": total})
        observe(self.progress, {"phase": "evaluate", "evaluation_generation": state["updates"], "evaluation_kind": "checkpoint"})
        before = _parked_trainer_state(ops) if os.environ.get("GF_BOTS_VERIFY_HPO_CONTINUATION") == "1" else None
        fd = os.memfd_create("gf-hpo-live-evaluation", os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
        with os.fdopen(fd, "w+b") as request, tempfile.TemporaryFile() as reply:
            request.write(sealed)
            request.flush()
            fcntl.fcntl(fd, LINUX_F_ADD_SEALS, LINUX_REQUIRED_LAUNCH_SEALS)
            request.seek(0)
            retirement = ops.control.evaluate_parked(ops.admission, boundary, request=fd,
                originals=(descriptor_fds[0], descriptor_fds[1]), reply=reply.fileno())
            reply.seek(0)
            if hashlib.file_digest(reply, "sha256").hexdigest() != retirement["reply_sha256"]:
                raise ContractError("original live evaluator output changed after its positive OS retirement")
        policy.require()
        observe(self.progress, {"phase": "source"})
        manifest, proof = verify_saved_evaluation(output, self.loaded, plan.linkage,
            deadline=training_deadlines["execution_bits"],
            extra_owned_bytes=ops.pool.budget.used, evaluation_runtime=campaign_evaluation_runtime(self.loaded))
        _require_live_archive(manifest, proof, retirement, self.campaign)
        panel_path = folder + "/evaluation.json"
        panel_sha = self.store.put(panel_path, {"schema_version": 2, "kind": "hpo-live-validation-v2",
            "status": "complete", "checkpoint_sha256": boundary_sha, "retirement_sha256": digest(retirement),
            "manifest_sha256": proof["manifest_sha256"], "originals_digest": proof["source_set_sha256"],
            "linkage": plan.linkage, "directory": str(output), "config_sha256": projected.sha256,
            "panel": checkpoint_panel_projection(manifest), "elapsed_seconds": time.monotonic() - started})
        ops.control.resume_parked_evaluation(ops.admission, boundary, retirement,
            panel_path=self.store.directory / panel_path, panel_sha256=panel_sha)
        if before is not None:
            after = _parked_trainer_state(ops)
            # Keep the observed data separate from the supervised panel authority.
            self.store.put(folder + "/continuation-state.json", {"schema_version": 1,
                "kind": "hpo-live-trainer-observation-v1", "boundary_sha256": digest(boundary),
                "panel_sha256": panel_sha, "before": before, "after": after})


def _live_evaluation_folder(proposal: Any, seed: int, generation: int) -> str:
    return f"proposals/{proposal.number:06}/seeds/{seed}/live-validations/{generation}"


def _live_panel_sha(loaded: LoadedHPOConfig, campaign: Json, inference_sha: str) -> str:
    from gf_cli.hpo_evaluation import live_panel_identity
    from gf_common.hpo_checkpoint_evaluation import evaluation_opponent_pair_ids

    data = loaded.config
    pairs = zip(data.evaluation_game_seeds, evaluation_opponent_pair_ids(
        checkpoint_evaluation_opponent(data.checkpoint_evaluation), len(data.evaluation_game_seeds)), strict=True)
    runtime = NATIVE_BATCHED_EVALUATION if checkpoint_native_evaluation(data.checkpoint_evaluation) else "fresh"
    return live_panel_identity(campaign["conditions_sha256"], inference_sha, runtime, data.sampler_seed, pairs)


def _fit_live_evaluator(projected: Any, binding: Any, opponents: dict[str, RuntimePolicyBinding], *,
                        pair_count: int, available: int, runtime: str) -> int:
    from gf_common.card_instance_rules import card_instance_rules
    from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT
    from gf_models.rust_player_device import CudaCheckpointProfile, admit_native_evaluation_cuda
    from gf_models.structured_runtime import admit_hpo_game_workers

    config = projected.config
    if runtime == NATIVE_BATCHED_EVALUATION:
        return admit_native_evaluation_cuda(CudaCheckpointProfile(
            config.model.architecture(layout=CORRECTED_CARD_INSTANCE_LAYOUT), config.model.inference,
            layout=CORRECTED_CARD_INSTANCE_LAYOUT), game_concurrency=min(config.run.concurrency, pair_count),
            max_batch_size=config.hpo_spec["runtime"]["max_batch_size"], global_bytes=available)["peak_cuda_bytes"]
    return max(admit_hpo_game_workers(config.actions, (binding, comparator), rules=card_instance_rules(),
        game_concurrency=config.run.concurrency, global_cuda_bytes=available, max_workers=config.run.max_participant_workers,
        learner_cuda_bytes=0)["peak_cuda_bytes"] for comparator in opponents.values())


def _require_live_archive(manifest: Json, proof: Json, retirement: Json, campaign: Json) -> None:
    original = retirement["result"]
    reaped = retirement["evaluator_retirement"]
    if (reaped["descendants_reaped"] is not True or reaped["signals"] or reaped["wait"]["exit_code"] != 0
            or original["cleanup_confirmed"] is not True or original["error"] is not None
            or original["pid"] != reaped["origin"]["pid"] or original["manifest_sha256"] != proof["manifest_sha256"]
            or original["descriptor_sha256"] != proof["storage"]["descriptor_sha256"]):
        raise ContractError("live audit requires the exact positively retired archive producer")
    if manifest["schema_version"] == 8:
        runtime = manifest["execution_runtime"]
        native = campaign["conditions"]["evaluation_native_identity"]
        if (runtime["pid"] != original["pid"] or runtime["extension_sha256"] != native["extension_sha256"]
                or any(native["build"].get(key) != value for key, value in runtime["build"].items())):
            raise ContractError("live Eval8 archive differs from the original supervised scorer")


def _read_live_validation(store: Any, loaded: LoadedHPOConfig, campaign: Json, proposal: Proposal,
                          seed: int, generation: int, *, deadline: float,
                          training: Json | None = None, audit: Any = None,
                          full_archive: bool = True) -> tuple[Json, Json, str, Json]:
    """Independently bind the saved scorer output to the original parked invocation."""
    from gf_cli.hpo_evaluation import (
        _read_checkpoint_panel,
        campaign_evaluation_runtime,
        checkpoint_panel_projection,
        verify_saved_evaluation,
    )
    from gf_common.domain import closed
    from gf_common.rust_player import validate_global_admission
    from gf_models.structured_sealed import SealedScan
    from gf_training.group_pack_source import OriginalFile
    from gf_training.hpo_gpu_lease import _GLOBAL_ROOT
    from gf_training.hpo_update_storage import read_hpo_update
    from gf_training.rust_player_lineage import validate_completion, validate_record_shape
    from gf_training.rust_player_supervision import read_control_record

    folder = _live_evaluation_folder(proposal, seed, generation)
    checkpoint, checksum = store.get(folder + "/checkpoint.json")
    intent, _ = store.get(folder + "/intent.json")
    panel, panel_sha = store.get(folder + "/evaluation.json")
    closed(checkpoint, {"schema_version", "kind", "run_id", "run_path", "training_seed", "generation",
        "generation_sha256", "inference_sha256", "policy_label", "proposal_sha256", "train_config_sha256",
        "used_decisions", "source_manifest_sha256", "panel_sha256", "invocation_id", "supervision_id", "evaluation_id"})
    closed(panel, {"schema_version", "kind", "status", "checkpoint_sha256", "retirement_sha256",
        "manifest_sha256", "originals_digest", "linkage", "directory", "config_sha256", "panel", "elapsed_seconds"})
    link = panel["linkage"]
    identifier = str(uuid.UUID(checkpoint["evaluation_id"]))
    root = store.directory / "supervision" / hex_identity(checkpoint["supervision_id"], 32)
    saved, parked_sha = read_control_record(root / f"live-park-{identifier}.json", root)
    retirement, retirement_sha = read_control_record(root / f"live-evaluation-{identifier}.json", root)
    resumed, _ = read_control_record(root / f"live-resume-{identifier}.json", root)
    ticket = hex_identity(link["gpu_ticket"], 32)
    global_record, global_sha = read_control_record(_GLOBAL_ROOT / "jobs" / ticket / "admission.json", _GLOBAL_ROOT)
    validate_global_admission(global_record, ticket)
    local = global_record["host_admission"]
    if (checkpoint["schema_version"] != 2 or checkpoint["kind"] != "hpo-live-checkpoint-v2"
            or panel["schema_version"] != 2 or panel["kind"] != "hpo-live-validation-v2" or panel["status"] != "complete"
            or checkpoint["training_seed"] != seed or checkpoint["generation"] != generation
            or checkpoint["proposal_sha256"] != proposal.sha256 or identifier != checkpoint["evaluation_id"]
            or checkpoint["panel_sha256"] != _live_panel_sha(loaded, campaign, checkpoint["inference_sha256"])
            or checkpoint["train_config_sha256"] != local["config_sha256"]
            or checkpoint["run_path"] != str(Path(loaded.config.storage.parent_root) / local["run_id"])
            or checkpoint["supervision_id"] != local["supervision_id"] or checkpoint["invocation_id"] != local["invocation_id"]
            or intent["checkpoint_sha256"] != checksum or panel["checkpoint_sha256"] != checksum
            or panel["retirement_sha256"] != retirement_sha or intent["boundary_sha256"] != parked_sha
            or retirement["boundary_sha256"] != parked_sha or retirement["global_admission_sha256"] != global_sha
            or resumed != {"schema_version": 2, "kind": "rust-player-live-evaluation-resume-v2",
                "boundary_sha256": parked_sha, "retirement_sha256": retirement_sha, "panel_sha256": panel_sha}
            or retirement["result"]["request_sha256"] != saved["request_sha256"]
            or saved["admission_sha256"] != digest(local) or saved["run_id"] != local["run_id"]
            or any(saved[key] != checkpoint[key] for key in ("run_id", "invocation_id", "generation", "generation_sha256",
                "inference_sha256", "source_manifest_sha256", "evaluation_id", "panel_sha256"))
            or intent["linkage"] != link or intent["directory"] != panel["directory"]
            or intent["config_sha256"] != panel["config_sha256"] or link["evaluation_id"] != identifier
            or panel["directory"] != str(store.directory / "evaluations" / identifier)
            or link["conditions_sha256"] != campaign["conditions_sha256"] or link["campaign_id"] != campaign["campaign_id"]
            or link["purpose"] != "checkpoint" or tuple(link["game_seeds"]) != loaded.config.evaluation_game_seeds
            or link["left_parent"]["checkpoint_receipt_sha256"] != checksum
            or any(link["left_parent"][key] != checkpoint[key] for key in ("run_id", "run_path", "training_seed",
                "generation", "generation_sha256", "inference_sha256", "policy_label"))):
        raise ContractError("saved live panel differs from its original parked training boundary")
    parent = Path(checkpoint["run_path"])
    original = OriginalFile(parent / "generations" / f"{generation:06}.json", deadline,
        expected_sha256=checkpoint["generation_sha256"])
    try:
        generation_record = validate_record_shape(json.loads(original.read(1024**2)), "generation", hpo=True)
    finally:
        original.close()
    if any(generation_record[key] != checkpoint[key] for key in ("run_id", "generation", "inference_sha256", "used_decisions")):
        raise ContractError("live checkpoint differs from its original committed generation")
    if generation:
        scanner = SealedScan(max_owned_bytes=loaded.config.operating.parent_budget_bytes, deadline=deadline)
        update = read_hpo_update(parent, generation, {"effective_config": {"hpo_spec": {
            "storage": asdict(loaded.config.storage)}}}, generation_record["update_sha256"], scan=scanner)
        if (update["collection_manifest_sha256"] != checkpoint["source_manifest_sha256"]
                or update["run_id"] != checkpoint["run_id"] or update["generation"] != generation):
            raise ContractError("live checkpoint differs from its original committed Source")
        scanner.finalize()
    elif checkpoint["source_manifest_sha256"] is not None:
        raise ContractError("initial live checkpoint cannot name a training Source")
    if training is not None:
        physical, physical_sha = store.get(f"proposals/{proposal.number:06}/seeds/{seed}/training-gpu-termination.json")
        completion, _ = read_control_record(root / f"completion-{local['invocation_id']}.json", root)
        validate_completion(completion)
        if (training["used_decisions"] != loaded.config.decision_budget or not completion["eligible"]
                or physical_sha != training["gpu_termination_sha256"] or physical["ticket"] != ticket
                or physical["admission_sha256"] != global_sha or physical["exit_sha256"] != completion["exit_sha256"]
                or completion["operation_sha256"] != saved["operation_sha256"]
                or completion["source_manifest_sha256"] != checkpoint["source_manifest_sha256"]
                or completion["generation_sha256"] != checkpoint["generation_sha256"]
                or any(training[key] != checkpoint[key] for key in ("run_id", "run_path", "training_seed",
                    "generation", "generation_sha256", "inference_sha256", "used_decisions"))):
            raise ContractError("live panel cannot qualify without exact final-D cold completion")
    if not full_archive:
        score, _report = _read_checkpoint_panel(loaded, panel, deadline=deadline)
        if score != panel["panel"] or panel["manifest_sha256"] != retirement["result"]["manifest_sha256"]:
            raise ContractError("live checkpoint index differs from the original archived scorer output")
        return checkpoint, panel, panel_sha, {}
    manifest, proof = verify_saved_evaluation(Path(panel["directory"]), loaded, link, deadline=deadline,
        evaluation_runtime=campaign_evaluation_runtime(loaded),
        **({} if audit is None else {"_pool": audit.pool, "_audit_owner": audit}))
    _require_live_archive(manifest, proof, retirement, campaign)
    original_run_config = manifest["config"]["run"]
    if (manifest["config_hash"] != panel["config_sha256"] or proof["manifest_sha256"] != panel["manifest_sha256"]
            or proof["source_set_sha256"] != panel["originals_digest"]
            or original_run_config["concurrency"] != checkpoint_evaluation_concurrency(
                loaded.config.checkpoint_evaluation, loaded.config.operating.game_concurrency)
            or original_run_config["sampling_seeds"] != [loaded.config.sampler_seed]
            or checkpoint_panel_projection(manifest) != panel["panel"]):
        raise ContractError("live panel differs from its independently reopened original archive")
    return checkpoint, panel, panel_sha, manifest


def _live_objective(store: Any, loaded: LoadedHPOConfig, campaign: Json, proposal: Proposal,
                    training: Json, training_sha: str, *, deadline: float, audit: Any = None) -> Json:
    from gf_cli.hpo_evaluation import _projection
    from gf_training.group_pack_source import OriginalFile
    from gf_training.rust_player_evaluation import _policy_binding

    _checkpoint, panel, panel_sha, manifest = _read_live_validation(store, loaded, campaign, proposal,
        training["training_seed"], training["generation"], training=training, deadline=deadline, audit=audit)
    if audit is None:
        state_file = OriginalFile(Path(training["run_path"]) / "run.json", deadline,
            expected_sha256=training["state_sha256"], max_bytes=loaded.config.operating.parent_budget_bytes)
        try:
            state = json.loads(state_file.read(loaded.config.operating.parent_budget_bytes))
        finally:
            state_file.close()
    else:
        audit.require()
        state = audit.state
    label, binding = _policy_binding(state, training)
    expected = asdict(binding)
    if not checkpoint_native_evaluation(loaded.config.checkpoint_evaluation):
        path = Path(panel["directory"])
        expected["policy_options"]["checkpoint"] = str(path.parent / f".{path.name}.inference")
    if (_checkpoint["policy_label"] != label
            or canonical(manifest["policy_bindings"].get(label)) != canonical(expected)):
        raise ContractError("original live evaluation policy differs from the cold-qualified final-D policy")
    _live_checkpoint_history(store, loaded, campaign, proposal, training["training_seed"],
        training["generation"], deadline=deadline, qualified_terminal=True, expected_run_id=training["run_id"])
    return {"schema_version": 3, "kind": "hpo-seed-evaluation", "training_receipt_sha256": training_sha,
        "live_panel_sha256": panel_sha, "linkage": panel["linkage"],
        "projection": _projection(manifest, training, training["source_receipt_sha256"], campaign["conditions_sha256"])}


def persist_live_checkpoint_index(store: Any, loaded: LoadedHPOConfig, campaign: Json, proposal: Proposal,
                                  seed: int, generation: int, *, deadline: float,
                                  final_training: Json | None = None, final_evaluation: Json | None = None) -> Json:
    """Rank earlier resident panels and the single original cold objective."""
    from gf_cli.hpo_evaluation import (
        _best_checkpoint,
        _final_checkpoint_receipt,
        _rankable_panel,
        _read_checkpoint_panel,
    )

    folder = f"proposals/{proposal.number:06}/seeds/{seed}"
    if (final_training is None) != (final_evaluation is None):
        raise ContractError("final-D checkpoint reference requires both original receipts")
    cold_terminal = final_evaluation is not None and final_evaluation.get("schema_version") != 3
    rows, run_id = _live_checkpoint_history(store, loaded, campaign, proposal, seed, generation,
        deadline=deadline, qualified_terminal=not cold_terminal and store.exists(folder + "/evaluation.json"),
        cold_terminal=cold_terminal, expected_run_id=None if final_training is None else final_training["run_id"])
    if cold_terminal:
        assert final_training is not None and final_evaluation is not None
        path, checksum = _final_checkpoint_receipt(store, loaded, campaign, proposal, seed, generation,
            final_training, final_evaluation)
        panel, _ = _read_checkpoint_panel(loaded, final_evaluation, deadline=deadline)
        rows.append(_rankable_panel({**final_training, "panel": panel}, checksum, path))
    index = {"schema_version": 1, "kind": "hpo-best-checkpoint", "training_seed": seed,
        "proposal_sha256": proposal.sha256, "run_id": run_id, "terminal_generation": generation,
        "conditions_sha256": campaign["conditions_sha256"], "evaluated": rows, "best": _best_checkpoint(tuple(rows))}
    store.put(folder + "/best-checkpoint.json", index)
    return index


def _live_checkpoint_history(store: Any, loaded: LoadedHPOConfig, campaign: Json, proposal: Proposal,
                             seed: int, generation: int, *, deadline: float,
                             qualified_terminal: bool, cold_terminal: bool = False,
                             expected_run_id: str | None = None) -> tuple[list[Json], str | None]:
    from gf_cli.hpo_evaluation import _rankable_panel, live_checkpoint_due
    from gf_common.domain import closed

    schedule = loaded.config.checkpoint_evaluation
    descriptor = loaded.effective["training_opponents"]
    rows = []
    run_id = expected_run_id
    for version in range(generation + 1):
        folder = _live_evaluation_folder(proposal, seed, version)
        path, status_path = folder + "/evaluation.json", folder + "/status.json"
        terminal = version == generation and qualified_terminal
        due = not (cold_terminal and version == generation) and live_checkpoint_due(
            descriptor, () if schedule is None else schedule.updates, version, terminal=terminal)
        found, has_status = store.exists(path), store.exists(status_path)
        if not due:
            if found or has_status or store.exists(folder + "/intent.json") or store.exists(folder + "/checkpoint.json"):
                raise ContractError("live validation history includes an undeclared boundary")
            continue
        if not found:
            if terminal or not has_status or store.exists(folder + "/intent.json"):
                raise ContractError("due live validation has no qualified panel or proven prestart skip")
            status, _ = store.get(status_path)
            closed(status, {"schema_version", "kind", "generation", "run_id", "status", "reason", "attempted"})
            if (status["schema_version"] != 2 or status["kind"] != "hpo-live-validation-status-v2"
                    or status["generation"] != version or status["status"] != "skipped"
                    or status["attempted"] is not False or run_id not in (None, status["run_id"])):
                raise ContractError("due live validation has no proven prestart skip")
            run_id = status["run_id"]
            continue
        if has_status:
            raise ContractError("due live validation has conflicting success and failure records")
        checkpoint, panel, checksum, _manifest = _read_live_validation(store, loaded, campaign,
            proposal, seed, version, deadline=deadline, full_archive=False)
        if run_id not in (None, checkpoint["run_id"]):
            raise ContractError("live progress index cannot combine different training parents")
        run_id = checkpoint["run_id"]
        rows.append(_rankable_panel({**checkpoint, "panel": panel["panel"]}, checksum, path))
    return rows, run_id
