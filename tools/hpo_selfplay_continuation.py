"""Compare original HPO6 v2 parents through one actual update after a boundary."""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

from gf_common.domain import ContractError, Json, canonical, digest, integer
from tools.hpo_selfplay_audit import _cold_receipt, loss_evidence, update_population

_COUNTERS = ('optimizer_steps', 'used_decisions', 'collected_decisions', 'accepted_decisions')


def require_equal(left: Any, right: Any, path: str, *, approximate: bool = False) -> None:
    """Keep seeds, selections, integer counters and byte RNG states exact."""
    import torch

    if type(left) is not type(right):
        raise ContractError(f'{path} types differ')
    if isinstance(left, torch.Tensor):
        if left.dtype != right.dtype or left.shape != right.shape:
            raise ContractError(f'{path} tensor shapes or dtypes differ')
        if approximate and left.is_floating_point() and not path.endswith('.step'):
            rtol, atol = {torch.float64: (1e-9, 1e-12), torch.float32: (1e-5, 1e-6),
                torch.float16: (1e-3, 1e-4), torch.bfloat16: (1e-2, 1e-3)}[left.dtype]
            equal = bool(torch.isfinite(left).all() and torch.isfinite(right).all()
                and torch.allclose(left, right, rtol=rtol, atol=atol))
        else:
            equal = torch.equal(left, right)
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise ContractError(f'{path} keys differ')
        for key, value in left.items():
            require_equal(value, right[key], f'{path}.{key}', approximate=approximate)
        return
    elif isinstance(left, (list, tuple)):
        if len(left) != len(right):
            raise ContractError(f'{path} lengths differ')
        for index, (first, second) in enumerate(zip(left, right, strict=True)):
            require_equal(first, second, f'{path}[{index}]', approximate=approximate)
        return
    elif approximate and type(left) is float:
        equal = math.isfinite(left) and math.isfinite(right) and math.isclose(left, right, rel_tol=1e-5, abs_tol=1e-6)
    else:
        equal = left == right
    if not equal:
        raise ContractError(f'{path} differs')


def checkpoint_state(directory: Path, generation: Json, *, deadline: float = math.inf) -> Json:
    """Reopen the verified PT state without constructing or changing a learner."""
    from gf_models.pt import read_pt
    from gf_models.sharded_arrays import read_json
    from gf_training.group_pack_resources import remaining

    files = generation['artifact_files']
    inference = read_json(directory / 'inference.json', expected_digest=files['inference.json'],
        check=lambda: remaining(deadline))
    resume = read_json(directory / 'resume.json', expected_digest=files['resume.json'],
        check=lambda: remaining(deadline))
    if (files['inference.json'] != generation['inference_sha256'] or files['resume.json'] != generation['resume_sha256']
            or resume['inference_digest'] != files['inference.json'] or resume['optimizer_steps'] != generation['optimizer_steps']
            or inference['weights']['sha256'] != files[inference['weights']['file']]
            or resume['state']['sha256'] != files[resume['state']['file']]):
        raise ContractError('checkpoint manifests differ from the original committed generation')
    weights = read_pt(directory, 'weights', inference['weights'], verify_hashes=True, deadline=deadline)
    state = read_pt(directory, 'resume', resume['state'], verify_hashes=True, deadline=deadline)
    if state['optimizer_steps'] != resume['optimizer_steps'] or len(state['torch_cuda_rng']) != resume['cuda_rng_count']:
        raise ContractError('checkpoint counters or device RNG scope differ')
    return {'weights': weights, 'resume': state, 'optimizer_recipe': resume['optimizer_recipe']}


def compare_checkpoints(left: Json, right: Json, label: str) -> None:
    require_equal(left['weights'], right['weights'], f'{label}.weights', approximate=True)
    require_equal(left['optimizer_recipe'], right['optimizer_recipe'], f'{label}.optimizer_recipe')
    a, b = left['resume'], right['resume']
    for key in ('parameter_names', 'optimizer_steps', 'torch_cpu_rng', 'torch_cuda_rng', 'shuffle_rng'):
        require_equal(a[key], b[key], f'{label}.{key}')
    require_equal(a['optimizer']['param_groups'], b['optimizer']['param_groups'], f'{label}.adam_groups')
    require_equal(a['optimizer']['state'], b['optimizer']['state'], f'{label}.adam', approximate=True)


def update_result(update: Json) -> Json:
    return {'accepted_decisions': update['accepted_decisions'],
        'metrics': {key: value for key, value in update['metrics'].items() if key != 'update_seconds'}}


def project_source(manifest: Json, numeric: Json, update: Json) -> Json:
    counts, endpoints = update_population(manifest, numeric, update)
    results = {row['episode_id']: row for row in manifest['episodes']}
    schedule: Json = {}
    for group in manifest['schedule']:
        for row in group['episodes']:
            name = row['episode_id']
            outcome = results[name]
            if name in schedule or outcome['end_kind'] != 'natural':
                raise ContractError(f'one natural Source game is required for logical match {name}')
            schedule[name] = {key: row[key] for key in ('opponent_role', 'pair_id', 'learner_viewers', 'sampling_seeds')}
            schedule[name]['game_seed'] = group['seed']
    if schedule.keys() != results.keys():
        raise ContractError('actual Source results and scheduled logical matches differ')
    return {'matches': schedule, 'seat_counts': counts, 'selected': endpoints,
        'selection': update['source_proof']['selection']}


def _training_config(state: Json) -> Json:
    cfg = state['effective_config']
    spec = cfg['hpo_spec']
    return {'algorithm': state['algorithm'], 'seed': state['seed'], 'execution': state['execution'],
        'device': state['device'], 'hardware': state['hardware'], 'runtime': state['identity']['player_runtime'],
        'numerics': state['identity']['numerics'], 'integration': state['identity']['integration'],
        'source_identity': {key: state['identity'][key] for key in ('code', 'module_sha256')},
        'actions': cfg['actions'], 'model': cfg['model'],
        'spec': {key: spec[key] for key in ('origin', 'encoder', 'schema_version', 'runtime', 'training_opponents',
            'selection_version', 'training_recipe', 'decision_budget', 'effective_settings_sha256')},
        'max_updates': spec['operating']['max_updates']}


def _compare_journals(left: Any, right: Any, match: str, viewer: int, seed: int) -> int:
    key = f'Source.{match}.{viewer}'
    for journal in (left, right):
        if (journal.header['episode_id'] != match or journal.header['viewer'] != viewer
                or journal.header['sampling_seed'] != seed or journal.end['end_kind'] != 'natural'):
            raise ContractError(f'{key} differs from the committed natural game or sampling stream')
    decision_count = len(left.accepted)
    for field in ('model_id', 'baseline_options'):
        require_equal(left.header.get(field), right.header.get(field), f'{key}.{field}')
    require_equal(left.accepted, right.accepted, f'{key}.acknowledgements')
    for field in ('outcome', 'terminal_reward'):
        require_equal(left.end[field], right.end[field], f'{key}.{field}')
    require_equal([r for r in left.records if r['kind'] == 'transition'],
        [r for r in right.records if r['kind'] == 'transition'], f'{key}.transitions')
    columns = ('kinds', 'targets', 'numerics', 'presence', 'offsets', 'slots')
    for ordinal, index in enumerate(left.accepted):
        a, b = left.decisions[index], right.decisions[index]
        coordinate = f'{key}.{ordinal}'
        require_equal(a.frame.revision, b.frame.revision, f'{coordinate}.revision')
        require_equal(a.selection.index, b.selection.index, f'{coordinate}.selection')
        # Frame/table hashes include provenance. Join the numeric columns by seat ordinal.
        for field in columns:
            if getattr(a.generated.table, field) != getattr(b.generated.table, field):
                raise ContractError(f'{coordinate}.candidate_columns.{field} differs')
        for field in ('rng_before', 'rng_after'):
            if getattr(a.generated.report, field) != getattr(b.generated.report, field):
                raise ContractError(f'{coordinate}.search_{field} differs')
        for field in ('logprob', 'value'):
            require_equal(getattr(a.selection, field), getattr(b.selection, field), f'{coordinate}.{field}',
                approximate=True)
    return decision_count


def _compare_sampler_tape(left: Any, right: Any, policies: tuple[Any, Any], *, seed: int, label: str) -> int:
    """Run fresh, isolated CPU samplers over the exact acknowledged own-seat prefixes."""
    if policies[0] is policies[1]:
        raise ContractError('sampler replay needs independent participant policy instances')
    for policy in policies:
        policy.reset(seed)
    for ordinal, (i, j) in enumerate(zip(left.accepted, right.accepted, strict=True)):
        picks = []
        for journal, index, policy in ((left, i, policies[0]), (right, j, policies[1])):
            row = journal.decisions[index]
            picks.append(policy.select_frame(row.frame, journal.bank.prefix(row.frame.boundary), row.generated))
        require_equal(picks[0].index, picks[1].index, f'{label}.{ordinal}.replay_sample')
        require_equal(policies[0].rng.get_state(), policies[1].rng.get_state(), f'{label}.{ordinal}.replay_torch_rng')
    return len(left.accepted)


def _tape_policy(parent: Path, loaded: Any, record: Json) -> Any:
    from dataclasses import asdict, replace

    from gf_common.card_instance_rules import card_instance_rules
    from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT
    from gf_models.structured_policy import GameStructuredPolicyV4

    config = loaded.config
    directory = parent / 'artifacts' / f'{record["generation"]:06}'
    binding = replace(config.model.inference, device='cpu')
    return GameStructuredPolicyV4.from_artifact(directory, record['inference_sha256'],
        config.model.architecture(layout=CORRECTED_CARD_INSTANCE_LAYOUT), binding, digest(asdict(config.actions)),
        action_contract=config.actions.action_contract, rules=card_instance_rules())


@contextmanager
def _open_source(ownership: Any, loaded: Any, state: Json, records: list[Json], update: Json, *,
                 limit: int, deadline: float) -> Iterator[tuple[Any, Json]]:
    from gf_models.sharded_arrays import rollout_manifest_path
    from gf_training.group_pack_pool import PackedArtifactPool
    from gf_training.rust_player_completion import _read
    from gf_training.rust_ppo_diagnostics import RustDiagnosticOriginals, audit_source_update

    parent = ownership.directory
    generation = update['generation']
    previous, current = records[generation - 1:generation + 1]
    inference_files = {n: records[n]['inference_sha256']
        for n in (generation - 1, *previous['parent_controls']['snapshot_pool'])}
    audit_source_update(ownership, loaded, state, previous, current, update, full=True,
        max_owned_bytes=limit, deadline=deadline, inference_files=inference_files)
    storage = update['source_proof']['storage']
    pool = PackedArtifactPool(max_owned_bytes=limit, deadline=deadline)
    loans: list[Any] = []
    try:
        originals = RustDiagnosticOriginals(ownership, Path(storage['descriptor_path']), storage['descriptor_sha256'],
            pool=pool, settings=loaded.config.preprocessing, deadline=deadline)
        try:
            manifest = originals.object(originals.root / 'manifest.json')
            if originals.files['manifest.json']['sha256'] != update['collection_manifest_sha256']:
                raise ContractError('next Source manifest differs from the audited collection')
            numeric_path = rollout_manifest_path(parent / update['numeric'], update['numeric_files'])
            numeric, _ = _read(numeric_path, pool.budget, deadline, update['numeric_sha256'], loans=loans)
            yield originals, project_source(manifest, numeric, update)
            originals.finalize()
        finally:
            originals.close()
    finally:
        for loan in loans:
            loan.close()
        pool.close()


def _run_data(parent: Path, scan: Any, boundary: int) -> tuple[Json, Any, list[Json], Json]:
    from gf_cli.config import load_rust_player_effective
    from gf_training.hpo_update_storage import read_hpo_update
    from gf_training.rust_player_lineage import (
        validate_generation_pool,
        validate_record_shape,
        validate_run,
    )

    state = validate_run(scan.object(parent / 'run.json'), hpo=True)
    if (state['effective_config']['hpo_spec']['training_opponents']['version'] != '2'
            or state['status'] not in ('complete', 'incomplete') or state['updates'] < boundary + 1):
        raise ContractError('official closed v2 training parent with a real next update required')
    operation, _, _ = _cold_receipt(scan, parent, state, scan.verified_digest(parent / 'run.json'), archive=False)
    loaded = load_rust_player_effective(Path(operation['config_path']), expected_sha256=state['config_sha256'])
    if canonical(loaded.effective) != canonical(state['effective_config']):
        raise ContractError('original supervised training configuration differs from the closed parent')
    records = []
    sha = None
    for generation in range(state['updates'] + 1):
        path = parent / 'generations' / f'{generation:06}.json'
        row = validate_record_shape(scan.object(path), 'generation', hpo=True)
        if row['generation'] != generation or row['run_id'] != state['run_id'] or row['parent_sha256'] != sha:
            raise ContractError('closed original generation chain differs')
        validate_generation_pool(row, state)
        records.append(row)
        sha = scan.verified_digest(path)
    if sha != state['generation_sha256']:
        raise ContractError('original terminal generation differs')
    update = read_hpo_update(parent, boundary + 1, state, records[boundary + 1]['update_sha256'], scan=scan)
    return state, loaded, records, validate_record_shape(update, 'update', hpo=True)


def _physical_invocations(parent: Path, state: Json, scan: Any) -> dict[str, tuple[Json, Json]]:
    from gf_common.rust_player import (
        validate_exit,
        validate_local_admission,
        validate_operation,
        validate_prepared,
    )

    invocations = {}
    for invocation, row in state['invocations'].items():
        root = Path(row['admission_path']).parent
        operation = validate_operation(scan.object(Path(row['operation_path']), row['operation_sha256']))
        admission = validate_local_admission(scan.object(Path(row['admission_path']), row['admission_sha256']))
        prepared_path = root / f'prepared-{invocation}.json'
        prepared = validate_prepared(scan.object(prepared_path), admission, operation=operation)
        exit_row = validate_exit(scan.object(root / f'exit-{invocation}.json'), admission)
        archived = scan.object(parent / f'state-{invocation}.json', prepared['state_sha256'])
        if (row['execution_request'] != operation['execution_request'] or operation['run_id'] != state['run_id']
                or admission['invocation_id'] != invocation or admission['config_sha256'] != state['config_sha256']
                or exit_row['prepared_sha256'] != scan.verified_digest(prepared_path)
                or not exit_row['cooperative'] or not exit_row['descendants_reaped']
                or exit_row['signals'] or exit_row['wait']['exit_code'] != 0
                or archived['status'] != prepared['state'] or archived['updates'] != prepared['committed_update']
                or row['mode'] in invocations):
            raise ContractError('official physical invocation chain differs from the committed parent')
        invocations[row['mode']] = admission, prepared
    return invocations


def _cold_evidence(parent: Path, state: Json, records: list[Json], next_update: Json,
                   scan: Any, boundary: int) -> Json:
    from gf_training.hpo_update_storage import read_hpo_update

    invocations = _physical_invocations(parent, state, scan)
    if invocations.keys() != {'fresh', 'resume'}:
        raise ContractError('actual fresh pause plus one official resume required')
    (old, paused), (new, _) = invocations['fresh'], invocations['resume']
    generation_path = parent / 'generations' / f'{boundary:06}.json'
    before = read_hpo_update(parent, boundary, state, records[boundary]['update_sha256'], scan=scan)['service_usage']
    after = next_update['service_usage']
    if (paused['state'] != 'paused' or paused['committed_update'] != boundary
            or paused['generation_sha256'] != scan.verified_digest(generation_path)
            or before['invocation_id'] != old['invocation_id'] or after['invocation_id'] != new['invocation_id']
            or before['service_id'] == after['service_id']
            or old['host'] == new['host'] or old['invocation_id'] == new['invocation_id']):
        raise ContractError('official pause boundary or recreated trainer differs')
    row = scan.object(parent / 'retirement' / f'restore-{new["invocation_id"]}.json')
    original = records[boundary]
    flags = ('named_weights_equal', 'named_adam_equal', 'cpu_rng_equal', 'cuda_rng_equal', 'pcg64_equal')
    if (row['kind'] != 'rust-player-restored-state-comparison-v1' or row['schema_version'] != 1
            or row['optimizer_steps'] != original['optimizer_steps'] or not all(row[key] is True for key in flags)
            or row['original_lineage_identity'] != original['snapshot_identity']
            or not row['current_inference_backings'] or row['current_bank_identity'] != digest({
                'kind': 'rust-player-restored-backing-v1', 'original_lineage_identity': original['snapshot_identity'],
                'inference_backings': row['current_inference_backings']})):
        raise ContractError('actual cold restore receipt differs from the exact paused checkpoint')
    return {'recreated_host_and_service': True, 'restored_state_equal': True, 'recreated_inference_banks': True}


def _live_evidence(parent: Path, state: Json, next_update: Json, scans: Any, folder: Path,
                   boundary: int, *, require_graph: bool) -> Json:
    from gf_common.rust_player import safe_component

    invocations = _physical_invocations(parent, state, scans)
    if invocations.keys() != {'fresh'}:
        raise ContractError('live comparison requires one resident training invocation')
    admission, _ = invocations['fresh']
    root = Path(state['invocations'][admission['invocation_id']]['admission_path']).parent
    checkpoint = scans.object(folder / 'checkpoint.json')
    panel = scans.object(folder / 'evaluation.json')
    panel_sha = scans.verified_digest(folder / 'evaluation.json')
    identifier = checkpoint['evaluation_id']
    safe_component(identifier)
    parked_path = root / f'live-park-{identifier}.json'
    resume_path = root / f'live-resume-{identifier}.json'
    parked = scans.object(parked_path)
    resumed = scans.object(resume_path)
    parked_sha = scans.verified_digest(parked_path)
    retirement = scans.object(root / f'live-evaluation-{identifier}.json', panel['retirement_sha256'])
    reaped = retirement['evaluator_retirement']
    observed = scans.object(folder / 'continuation-state.json')
    if (checkpoint['run_id'] != state['run_id'] or checkpoint['invocation_id'] != admission['invocation_id']
            or checkpoint['generation'] != boundary or parked['generation'] != boundary
            or parked['run_id'] != state['run_id'] or parked['invocation_id'] != admission['invocation_id']
            or panel['kind'] != 'hpo-live-validation-v2' or panel['status'] != 'complete'
            or panel['checkpoint_sha256'] != scans.verified_digest(folder / 'checkpoint.json')
            or retirement['kind'] != 'rust-player-live-evaluation-retirement-v2'
            or retirement['boundary_sha256'] != parked_sha or retirement['result']['error'] is not None
            or reaped['descendants_reaped'] is not True or reaped['signals'] or reaped['wait']['exit_code'] != 0
            or retirement['result']['cleanup_confirmed'] is not True
            or retirement['result']['pid'] != reaped['origin']['pid']
            or retirement['result']['manifest_sha256'] != panel['manifest_sha256']
            or resumed != {'schema_version': 2, 'kind': 'rust-player-live-evaluation-resume-v2',
                'boundary_sha256': parked_sha, 'retirement_sha256': panel['retirement_sha256'], 'panel_sha256': panel_sha}
            or observed['kind'] != 'hpo-live-trainer-observation-v1' or observed['schema_version'] != 1
            or observed['boundary_sha256'] != parked_sha or observed['panel_sha256'] != panel_sha
            or observed['before']['host'] != admission['host'] or observed['before']['counters']['updates'] != boundary
            or observed['before']['service'] != next_update['service_usage']['service_id']
            or observed['before']['live_participant_references'] != 0):
        raise ContractError('state observation differs from the exact supervised live boundary')
    # Compare pointers and identities in this trainer only. Entirely different
    # processes can have identical virtual addresses.
    if canonical(observed['before']) != canonical(observed['after']):
        require_equal(observed['before'], observed['after'], 'live trainer')
        raise ContractError('live trainer representation differs')
    graphs = len(observed['before']['slot_graphs']) + int(observed['before']['collection_graph'] is not None)
    if require_graph and not graphs:
        raise ContractError('no retained CUDA Graph was observed at this live boundary')
    return {'same_host_and_storage': True, 'retained_graphs': graphs, 'parked_state_equal': True}


def compare_parents(control: Path, candidate: Path, *, boundary: int, live_panel: Path | None,
                    require_graph: bool, replay_sampler: bool, timeout: float, max_owned_bytes: int) -> Json:
    from gf_common.hpo import selected_locations
    from gf_common.training_opponents import opponent_generation_update
    from gf_models.structured_sealed import SealedScan
    from gf_training.card_instance_journal import read_card_instance_journal
    from gf_training.lineage import run_lock

    control, candidate = control.resolve(), candidate.resolve()
    integer(boundary, 1)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ContractError('positive finite comparison timeout required')
    if control == candidate:
        raise ContractError('continuation comparison requires independently executed parents')
    deadline = time.monotonic() + timeout
    with ExitStack() as stack:
        left_owner, right_owner = (stack.enter_context(run_lock(path)) for path in (control, candidate))
        left_scan, right_scan = (SealedScan(max_owned_bytes=max_owned_bytes, deadline=deadline) for _ in range(2))
        a, left, left_records, left_update = _run_data(control, left_scan, boundary)
        b, right, right_records, right_update = _run_data(candidate, right_scan, boundary)
        require_equal(_training_config(a), _training_config(b), 'training config')
        control_invocations = _physical_invocations(control, a, left_scan)
        if control_invocations.keys() != {'fresh'}:
            raise ContractError('continuous no-evaluation control requires one official fresh invocation')
        control_root = Path(next(iter(a['invocations'].values()))['admission_path']).parent
        if any(control_root.glob('live-park-*.json')):
            raise ContractError('continuous control has a recorded live evaluation')
        if live_panel is None:
            evidence = _cold_evidence(candidate, b, right_records, right_update, right_scan, boundary)
        else:
            evidence = _live_evidence(candidate, b, right_update, right_scan, live_panel, boundary,
                require_graph=require_graph)
        for generation in (boundary, boundary + 1):
            first, second = left_records[generation], right_records[generation]
            for field in (*_COUNTERS, 'parent_controls'):
                require_equal(first[field], second[field], f'generation {generation}.{field}')
            one = checkpoint_state(control / 'artifacts' / f'{generation:06}', first, deadline=deadline)
            two = checkpoint_state(candidate / 'artifacts' / f'{generation:06}', second, deadline=deadline)
            compare_checkpoints(one, two, f'generation {generation}.checkpoint')
            del one, two
        require_equal(update_result(left_update), update_result(right_update), 'next PPO update', approximate=True)
        lo, first_source = stack.enter_context(_open_source(left_owner, left, a, left_records, left_update,
            limit=max_owned_bytes, deadline=deadline))
        ro, second_source = stack.enter_context(_open_source(right_owner, right, b, right_records, right_update,
            limit=max_owned_bytes, deadline=deadline))
        require_equal(first_source, second_source, 'next Source')
        visits = loss_evidence(left_update['metrics'], selected_locations(first_source['selection']),
            epochs=left.config.hpo_spec['training_recipe']['epochs'], required=False)
        decisions = sampled = 0
        replays: dict[int, tuple[Any, Any]] = {}
        interval = left.config.hpo_spec['training_opponents']['generation_interval_updates']
        for match, game in first_source['matches'].items():
            for viewer, seed in enumerate(game['sampling_seeds'], 1):
                name = f'player-{viewer}.jsonl'
                x, y = [read_card_instance_journal(source.root / match / name, actions=loaded.config.actions,
                    deadline=deadline, artifacts=source.reader, artifact_prefix=match,
                    max_jsonl_bytes=source.settings.max_source_file_mib * 1024**2,
                    max_record_bytes=source.settings.max_record_mib * 1024**2)
                    for source, loaded in ((lo, left), (ro, right))]
                decisions += _compare_journals(x, y, match, viewer, seed)
                if replay_sampler and x.header['model_id'] in ('mlp', 'gru', 'transformer'):
                    role = game['opponent_role']
                    source_generation = boundary if viewer in game['learner_viewers'] else opponent_generation_update(
                        role, completed_updates=boundary, generation_interval_updates=interval)
                    if source_generation is None:
                        raise ContractError('neural sampler tape has no original frozen generation')
                    if source_generation not in replays:
                        replays[source_generation] = (_tape_policy(control, left, left_records[source_generation]),
                            _tape_policy(candidate, right, right_records[source_generation]))
                    sampled += _compare_sampler_tape(x, y, replays[source_generation], seed=seed, label=f'{match}.{viewer}')
                del x, y
        if replay_sampler and not sampled:
            raise ContractError('requested fixed tape has no accepted neural participant sample')
        left_scan.finalize()
        right_scan.finalize()
    return {'comparison': 'live-validation' if live_panel is not None else 'pause-resume',
        'boundary': boundary, 'next_generation': boundary + 1, 'games': len(first_source['matches']),
        'terminal': {lane: {'status': row['status'], 'reason': row['stop_reason']}
            for lane, row in (('control', a), ('candidate', b))},
        'accepted_participant_decisions': decisions, 'selected_endpoints': len(first_source['selected']),
        'loss_endpoint_coverage': visits,
        'parent_controls_and_checkpoint_state_equal': True, 'short_ppo_update_equal': True,
        'participant_search_rng_and_sampling_seeds_equal': True, 'archived_torch_sampler_bytes': 'unavailable',
        'fixed_cpu_tape_draws_with_equal_sampler_bytes': sampled if replay_sampler else None, **evidence}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--boundary', required=True, type=int)
    parser.add_argument('--live-panel', type=Path, help='Campaign checkpoint folder for the chosen generation')
    parser.add_argument('--require-graph', action='store_true')
    parser.add_argument('--replay-sampler', action='store_true',
        help='Compare exact Torch RNG bytes and samples on the paired original own-seat tapes using CPU inference')
    parser.add_argument('--timeout', type=float, default=600)
    parser.add_argument('--max-owned-mib', type=int, default=4096)
    args = parser.parse_args()
    if args.boundary < 1 or args.timeout <= 0 or args.max_owned_mib < 1 or args.require_graph and args.live_panel is None:
        parser.error('positive boundary, timeout and memory required; --require-graph needs --live-panel')
    from gf_common.artifact_hash_policy import hash_verification

    with hash_verification(True):
        report = compare_parents(args.control, args.candidate, boundary=args.boundary, live_panel=args.live_panel,
            require_graph=args.require_graph, replay_sampler=args.replay_sampler, timeout=args.timeout,
            max_owned_bytes=args.max_owned_mib * 1024**2)
    print(canonical(report))


if __name__ == '__main__':
    main()
