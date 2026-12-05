"""Audit a saved HPO6 v2 smoke parent without starting a trainer or Simulator."""

from __future__ import annotations

import argparse
import hashlib
import math
import time
from pathlib import Path
from typing import Any, cast

from gf_common.domain import ContractError, Json, canonical, digest, integer
from tools.hpo_selfplay_smoke import SMOKES


def update_population(manifest: Json, numeric: Json, update: Json) -> tuple[dict[tuple[str, int], int], tuple[tuple[str, int, int], ...]]:
    """Tie the verified selected ordinals to the original game and viewer order."""
    from gf_common.schedule import episode_seats
    from gf_training.hpo_collection import replay_selection

    proof = update['source_proof']
    versions = {'canonical-python': 9, 'canonical-rust': 10}
    if manifest['schedule_schema_version'] != 5 or versions.get(proof['encoder']) != proof['schema_version']:
        raise ContractError('v2 schedule and Source proof versions differ')
    seats = {row['episode_id']: cast(list[int], episode_seats(row, schema=5))
        for group in manifest['schedule'] for row in group['episodes']}
    expected = [(episode, viewer) for episode, viewers in seats.items() for viewer in viewers]
    observed = [(row['episode'], row['actor']) for row in numeric['episodes']]
    if seats != update['learner_seats'] or observed != expected or len(set(observed)) != len(observed):
        raise ContractError('numeric endpoints differ from the original ordered learning seats')
    counts = tuple(len(row['frames']) for row in numeric['episodes'])
    chosen = replay_selection(proof['selection'], counts)
    if len(chosen) != update['accepted_decisions']:
        raise ContractError('selected original endpoint count differs from the committed update')
    return dict(zip(observed, counts, strict=True)), tuple((*observed[episode], pos) for episode, pos in chosen)


def loss_evidence(metrics: Json, locations: tuple[tuple[int, int], ...], *, epochs: int, required: bool) -> str:
    total = len(locations)
    integer(metrics['endpoint_evaluations'], total * epochs, total * epochs)
    receipt = metrics.get('loss_endpoints')
    if receipt is None and not required:
        return 'aggregate-only'
    whole, bits = divmod(total, 8)
    bitmap = b'\xff' * whole + (bytes([(1 << bits) - 1]) if bits else b'')
    bitmap_sha = hashlib.sha256(bitmap).hexdigest()
    expected = {'schema_version': 1, 'locations_sha256': digest(locations), 'epochs': [
        {'epoch': epoch, 'losses': total, 'bitmap_sha256': bitmap_sha}
        for epoch in range(1, epochs + 1)]}
    if canonical(receipt) != canonical(expected):
        raise ContractError('actual loss receipt does not cover each selected endpoint exactly once per epoch')
    return 'observed'


def replay_baseline(journal: Any, role: str, actions: Any) -> int:
    """Re-score exact original candidates and acknowledged own-view histories."""
    from gf_common.card_instance_rules import card_instance_rules
    from gf_common.refresh_heuristic import parse_refresh_options
    from gf_models.card_instance_baselines import CardInstanceBaseline
    from gf_models.refresh_heuristic import RefreshHeuristicPolicy

    if journal.header['model_id'] != role or journal.end['end_kind'] != 'natural':
        raise ContractError('original natural baseline Journal required')
    rules = card_instance_rules()
    policy: CardInstanceBaseline | RefreshHeuristicPolicy
    if role == 'heuristic_refresh':
        options = parse_refresh_options(journal.header['baseline_options'])
        if options.attack_threshold != 12:
            raise ContractError('v2 Refresh did not use the original threshold 12')
        policy = RefreshHeuristicPolicy(actions, rules=rules, options=options)
    elif role == 'heuristic':
        policy = CardInstanceBaseline('heuristic', actions, rules=rules)
    else:
        raise ContractError('unknown v2 baseline replay policy')
    policy.reset(journal.header['sampling_seed'])
    for index in journal.accepted:
        row = journal.decisions[index]
        own = journal.bank.prefix(row.frame.boundary)
        actual = policy.select_frame(row.frame, own, row.generated)
        if actual != row.selection or policy.select_frame(row.frame, own, row.generated) != actual:
            raise ContractError(f'baseline replay differs for {journal.header["episode_id"]}/{journal.header["viewer"]}/{index}')
    return len(journal.accepted)


def _cold_receipt(scan: Any, parent: Path, state: Json, state_sha: str, *, archive: bool) -> tuple[Json, Json | None, str | None]:
    from gf_common.rust_player import (
        validate_exit,
        validate_local_admission,
        validate_operation,
        validate_prepared,
    )
    from gf_training.rust_player_lineage import validate_completion
    from gf_training.rust_player_retention import _validate_historical_audit

    current = []
    for invocation, entry in state['invocations'].items():
        path = parent / f'state-{invocation}.json'
        scan.object(path)
        if scan.verified_digest(path) == state_sha:
            current.append((invocation, entry))
    if len(current) != 1:
        raise ContractError('exact current immutable host state required')
    invocation, entry = current[0]
    operation_path = Path(entry['operation_path'])
    root = operation_path.parent
    if Path(entry['admission_path']) != root / f'admission-{invocation}.json':
        raise ContractError('terminal operation and admission namespace differ')
    operation = validate_operation(scan.object(operation_path, entry['operation_sha256']))
    admission = validate_local_admission(scan.object(Path(entry['admission_path']), entry['admission_sha256']))
    prepared_path, exit_path = root / f'prepared-{invocation}.json', root / f'exit-{invocation}.json'
    prepared = validate_prepared(scan.object(prepared_path), admission, operation=operation)
    exit_row = validate_exit(scan.object(exit_path), admission)
    prepared_sha = scan.verified_digest(prepared_path)
    exit_sha = scan.verified_digest(exit_path)
    if (operation['operation_type'] != 'hpo-train' or operation['parent_directory'] != str(parent)
            or operation['config_sha256'] != state['config_sha256'] or operation['run_id'] != state['run_id']
            or operation['execution_request'] != entry['execution_request']
            or admission['producer'] != state['identity']['player_runtime']['producer']
            or prepared['state_sha256'] != state_sha or prepared['state'] != state['status']
            or prepared['generation_sha256'] != state['generation_sha256']
            or exit_row['prepared_sha256'] != prepared_sha or not exit_row['cooperative']
            or exit_row['wait']['exit_code'] != 0 or exit_row['signals'] or not exit_row['descendants_reaped']):
        raise ContractError('terminal smoke host did not positively close its committed training run')
    scan.object(Path(prepared['close_ack_path']), prepared['close_ack_sha256'])
    completion_path = root / f'completion-{invocation}.json'
    audit_path = root / f'cold-audit-{invocation}.json'
    if not completion_path.exists() and archive:
        return operation, None, None
    completion = validate_completion(scan.object(completion_path))
    if (completion['operation_sha256'] != entry['operation_sha256'] or completion['exit_sha256'] != exit_sha
            or completion['prepared_sha256'] != prepared_sha or completion['state_sha256'] != state_sha
            or completion['run_id'] != state['run_id'] or completion['invocation_id'] != invocation
            or completion['state'] != state['status'] or completion['committed_update'] != state['updates']
            or completion['generation_sha256'] != state['generation_sha256']
            or completion['config_sha256'] != state['config_sha256'] or completion['audit_path'] != str(audit_path)
            or completion['eligible'] != (state['status'] == 'complete')
            or completion['source_manifest_sha256'] != prepared['source_manifest_sha256']):
        raise ContractError('cold smoke completion differs from the original terminal host')
    audit = scan.object(audit_path, completion['audit_sha256'])
    _validate_historical_audit(audit, state=state, prepared=prepared, completion=completion)
    return operation, audit, scan.verified_digest(completion_path)


def _source_report(ownership: Any, loaded: Any, state: Json, records: list[Json], hashes: list[str],
                   update: Json, *, limit: int, deadline: float, required_loss: bool) -> Json:
    from gf_common.schedule import scheduled_seats
    from gf_common.training_opponents import opponent_generation_update
    from gf_models.sharded_arrays import rollout_manifest_path
    from gf_training.card_instance_journal import read_card_instance_journal
    from gf_training.group_pack_pool import PackedArtifactPool
    from gf_training.rust_player_completion import _read
    from gf_training.rust_ppo_diagnostics import RustDiagnosticOriginals

    parent = ownership.directory
    proof = update['source_proof']
    batch = update['generation'] - 1
    storage = proof['storage']
    pool = PackedArtifactPool(max_owned_bytes=limit, deadline=deadline)
    loans: list[Any] = []
    originals = None
    try:
        originals = RustDiagnosticOriginals(ownership, Path(storage['descriptor_path']), storage['descriptor_sha256'],
            pool=pool, settings=loaded.config.preprocessing, deadline=deadline)
        manifest = originals.object(originals.root / 'manifest.json')
        if (originals.files['manifest.json']['sha256'] != proof['manifest_sha256']
                or manifest['linkage']['collection_generation'] != batch or manifest['run_id'] != state['run_id']):
            raise ContractError('projected collection does not match the audited original')
        numeric = rollout_manifest_path(parent / update['numeric'], update['numeric_files'])
        header, _ = _read(numeric, pool.budget, deadline, update['numeric_sha256'], loans=loans)
        counts, endpoints = update_population(manifest, header, update)
        training = loaded.config.hpo_spec['training_recipe']
        selection = proof['selection']
        from gf_common.hpo import selected_locations
        observed_loss = loss_evidence(update['metrics'], selected_locations(selection),
            epochs=training['epochs'], required=required_loss)
        results = {row['episode_id']: row for row in manifest['episodes']}
        chosen_by_seat: dict[tuple[str, int], list[int]] = {}
        for episode, viewer, position in endpoints:
            chosen_by_seat.setdefault((episode, viewer), []).append(position)

        def checkpoint(number: int) -> Json:
            return {'source_update': number, 'generation_sha256': hashes[number],
                'inference_sha256': records[number]['inference_sha256']}

        descriptor = loaded.config.hpo_spec['training_opponents']
        roles: dict[str, Json] = {}
        games = []
        for group in manifest['schedule']:
            for spec in group['episodes']:
                name, role = spec['episode_id'], spec['opponent_role']
                result = results[name]
                if result['end_kind'] != 'natural':
                    raise ContractError('smoke audit requires a natural outcome for every scheduled game')
                viewers = scheduled_seats(spec['learner_viewers'], explicit=True)
                accepted = integer(result['decisions'], 0)
                learned = sum(counts[name, viewer] for viewer in viewers)
                frozen = None
                replayed = 0
                if role == 'self':
                    frozen = checkpoint(batch)
                elif role.startswith('gen-'):
                    number = opponent_generation_update(role, completed_updates=batch,
                        generation_interval_updates=descriptor['generation_interval_updates'])
                    if number is None:
                        raise ContractError('actual historical opponent is unavailable at the source update')
                    frozen = checkpoint(number)
                else:
                    viewer = 3 - viewers[0]
                    path = originals.root / name / f'player-{viewer}.jsonl'
                    journal = read_card_instance_journal(path, actions=loaded.config.actions,
                        deadline=deadline, artifacts=originals.reader, artifact_prefix=name,
                        max_jsonl_bytes=originals.settings.max_source_file_mib * 1024**2,
                        max_record_bytes=originals.settings.max_record_mib * 1024**2)
                    replayed = replay_baseline(journal, role, loaded.config.actions)
                    del journal
                    if replayed != accepted - learned:
                        raise ContractError('baseline original ACKs and learner actions do not cover the actual game')
                locations = [chosen_by_seat.get((name, viewer), []) for viewer in viewers]
                used = sum(map(len, locations))
                summary = roles.setdefault(role, {'accepted_games': 0, 'learner_seats': 0, 'accepted_actions': 0,
                    'source_decisions': 0, 'selected_endpoints': 0, 'baseline_replayed': 0})
                increments = (1, len(viewers), accepted, learned, used, replayed)
                for key, value in zip(summary, increments, strict=True):
                    summary[key] += value
                games.append({'episode_id': name, 'game_id': result['game_id'], 'role': role,
                    'learner_viewers': viewers, 'learner_decisions': [counts[name, viewer] for viewer in viewers],
                    'opponent_checkpoint': frozen, 'selected_seat_ordinals': locations})
        for summary in roles.values():
            summary['observed_loss_visits'] = (summary['selected_endpoints'] * training['epochs']
                if observed_loss == 'observed' else None)
        if (len(games) != update['actual_games'] or len(games) != update['planned_games']
                or proof['closure_counts'] != {'natural': len(games)}
                or sum(row['accepted_actions'] for row in roles.values()) != proof['accepted_decisions']
                or sum(counts.values()) != selection['collected_decisions']):
            raise ContractError('report does not cover the verified original game/source population')
        originals.finalize()
        return {'batch': batch, 'current_checkpoint': checkpoint(batch), 'manifest_sha256': proof['manifest_sha256'],
            'numeric_sha256': update['numeric_sha256'], 'loss_evidence': observed_loss,
            'selected_coordinates_sha256': digest(endpoints), 'roles': roles, 'games': games}
    finally:
        if originals is not None:
            originals.close()
        for loan in loans:
            loan.close()
        pool.close()


def _check_goal(state: Json, spec: Json, *, case: str | None, objective: bool) -> None:
    from gf_common.training_opponents import parse_training_opponents

    descriptor = spec['training_opponents']
    if parse_training_opponents(descriptor, hpo6=True) != descriptor or descriptor['version'] != '2':
        raise ContractError('explicit normalized HPO6 v2 curriculum required')
    if case is not None:
        games, maximum, budget, weights = SMOKES[case]
        expected = parse_training_opponents({'version': '2', 'generation_interval_updates': 2, 'weights': weights}, hpo6=True)
        if (descriptor != expected or spec['decision_budget'] != budget
                or spec['training_recipe']['collection_games'] != games
                or spec['operating']['max_updates'] != maximum):
            raise ContractError(f'parent differs from the declared {case} smoke run')
        if not objective and state['updates'] != maximum:
            raise ContractError(f'{case} smoke did not commit all {maximum} updates')
    if objective:
        if state['status'] != 'complete' or state['used_decisions'] != spec['decision_budget']:
            raise ContractError('final campaign objective requires full original decision budget and positive completion')
    elif (state['status'] != 'incomplete' or state['stop_reason'] != 'update_cap'
          or not 0 < state['used_decisions'] < spec['decision_budget']):
        raise ContractError('bounded smoke requires a healthy update_cap stop and positive decisions')


def _archive_objective_projection(store: Any, loaded: Any, campaign: Json, proposal: Any, folder: str,
                                   training: Json, training_sha: str, evaluation: Json, *, deadline: float) -> Json:
    from gf_cli.hpo_evaluation import _rust_objective_policy, _verify_seed_objective_archive
    from gf_cli.rust_player_evaluation import _live_checkpoint_history, _live_objective
    from gf_common.rust_player import hex_identity, validate_global_termination
    from gf_models.structured_sealed import SealedScan
    from gf_training.hpo_gpu_lease import _GLOBAL_ROOT, require_resolved_namespace
    from gf_training.lineage import run_lock
    from gf_training.rust_player_evaluation import validate_seed_binding
    from gf_training.rust_player_lineage import validate_run

    source, source_sha = store.get(folder + '/source-validation.json')
    physical, physical_sha = store.get(folder + '/training-gpu-termination.json')
    validate_seed_binding(training, source, source_sha256=source_sha, termination_sha256=physical_sha)
    parent = Path(training['run_path'])
    if parent != Path(loaded.config.storage.parent_root) / training['run_id']:
        raise ContractError('final-D parent is outside the original campaign namespace')
    with run_lock(parent) as ownership:
        scan = SealedScan(max_owned_bytes=loaded.config.operating.parent_budget_bytes, deadline=deadline)
        state = validate_run(scan.object(parent / 'run.json', training['state_sha256']), hpo=True)
        operation, cold, completion_sha = _cold_receipt(scan, parent, state, training['state_sha256'], archive=False)
        if (cold is None or completion_sha != training['completion_receipt_sha256']
                or cold['saved_pair']['inference_sha256'] != training['inference_sha256']
                or state['status'] != 'complete' or state['used_decisions'] != loaded.config.decision_budget
                or training['used_decisions'] != state['used_decisions']
                or training['config_sha256'] != state['config_sha256']):
            raise ContractError('archived final-D evaluation lacks its qualified cold training closure')
        require_resolved_namespace()
        ticket = hex_identity(physical['ticket'], 32)
        global_root = _GLOBAL_ROOT / 'jobs' / ticket
        admission = scan.object(global_root / 'admission.json')
        observed = scan.object(global_root / 'termination.json', digest(physical))
        if (canonical(validate_global_termination(observed, admission)) != canonical(physical)
                or admission['context'] != operation['expected_context']
                or physical['exit_sha256'] != training['exit_sha256']
                or physical['exit_record']['prepared_sha256'] != training['prepared_sha256']):
            raise ContractError('archived final-D evaluation differs from actual training GPU retirement')
        if evaluation.get('schema_version') == 3:
            historical = _live_objective(store, loaded, campaign, proposal, training, training_sha, deadline=deadline)
            if canonical(historical) != canonical(evaluation):
                raise ContractError('historical live objective differs from its independently audited final-D panel')
            projected = historical['projection']
        else:
            reference, binding = _rust_objective_policy(training, state, source)
            projected = _verify_seed_objective_archive(store, loaded, campaign, folder, training, training_sha,
                evaluation, reference, binding, deadline=deadline, offline_ownership=ownership)
            _live_checkpoint_history(store, loaded, campaign, proposal, training['training_seed'], training['generation'],
                deadline=deadline, qualified_terminal=False, cold_terminal=True, expected_run_id=training['run_id'])
        scan.finalize()
        return projected


def _recorded_objective(loaded: Any, parent: Path, state: Json, completion_sha: str, *, deadline: float) -> Json:
    """Independently audit the original terminal panels and acknowledged trial objective."""
    from gf_cli.hpo_campaign import _INTENT_KEYS, _PROPOSAL_KEYS, Proposal, _checked
    from gf_cli.hpo_config import load_hpo_config
    from gf_cli.hpo_storage import CampaignStore
    from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
    from gf_evaluation.hpo import (
        EvaluationPlan,
        GameIdentity,
        GameProjection,
        RunIdentity,
        SeedEvaluationProjection,
        aggregate_evaluation,
    )
    from gf_models.hpo_config import hpo_model_config
    from gf_training.hpo_config import effective_settings, hpo_training_config

    root = Path(loaded.config.hpo_spec['storage']['campaign_dir'])
    maximum = loaded.config.hpo_spec['operating']['parent_budget_bytes']
    with CampaignStore(root, mode='resume', max_owned_bytes=maximum) as store:
        campaign, _ = store.get('campaign.json')
        if campaign['loaded_config_sha256'] != loaded.config.hpo_spec['campaign_config_sha256']:
            raise ContractError('recorded objective is from another campaign')
        suffix = f'/seeds/{state["seed"]}/training.json'
        matches = []
        for path in store.records():
            if path.startswith('proposals/') and path.endswith(suffix):
                training, training_sha = store.get(path)
                if training['run_id'] == state['run_id']:
                    matches.append((path.removesuffix('/training.json'), training, training_sha))
        if len(matches) != 1:
            raise ContractError('the final budget-complete parent lacks an unambiguous training receipt')
        folder, training, training_sha = matches[0]
        if (training['run_path'] != str(parent) or training['generation'] != state['updates']
                or training['generation_sha256'] != state['generation_sha256']
                or training['used_decisions'] != state['used_decisions']
                or training['config_sha256'] != state['config_sha256']
                or training['completion_receipt_sha256'] != completion_sha):
            raise ContractError('recorded final-D training receipt differs from this completed parent')
        trial = folder.split('/seeds/', 1)[0]
        source = [Path(row['path']) for row in campaign['config_inputs'] if row['kind'] == 'ppo-hpo']
        if len(source) != 1:
            raise ContractError('final-D original campaign input is ambiguous')
        original = load_hpo_config(source[0], expected_sha256=campaign['loaded_config_sha256'])
        proposal_data, proposal_sha = store.get(trial + '/proposal.json')
        intent, intent_sha = store.get(trial + '/intent.json')
        _checked(proposal_data, 'hpo-proposal', _PROPOSAL_KEYS)
        _checked(intent, 'hpo-proposal-intent', _INTENT_KEYS)
        model = hpo_model_config(proposal_data['effective_model'], layout=layout)
        recipe = hpo_training_config(proposal_data['effective_training'])
        settings = effective_settings(model, recipe, {}, layout=layout)
        if (proposal_data['intent_sha256'] != intent_sha or settings.identity != proposal_data['effective_settings_sha256']
                or proposal_sha != training['proposal_sha256'] or digest(campaign['conditions']) != campaign['conditions_sha256']):
            raise ContractError('final-D proposal/config does not bind its immutable training')
        proposal = Proposal(int(trial.split('/')[-1]), intent['slot'], proposal_data['trial_number'], proposal_sha, settings,
            canonical(proposal_data['raw_params']), canonical(proposal_data['distributions']))

        projections = []
        training_receipts, evaluation_receipts = [], []
        own_evaluation_sha = None
        for seed in original.config.learning_seeds:
            seed_folder = f'{trial}/seeds/{seed}'
            seed_training, seed_training_sha = store.get(seed_folder + '/training.json')
            evaluation, evaluation_sha = store.get(seed_folder + '/evaluation.json')
            if seed_training['training_seed'] != seed or seed_training['proposal_sha256'] != proposal.sha256:
                raise ContractError('objective seed receipt belongs to another seed/proposal')
            projected = _archive_objective_projection(store, original, campaign, proposal, seed_folder, seed_training,
                seed_training_sha, evaluation, deadline=deadline)
            raw_run = projected['run']
            run = RunIdentity(**{**raw_run, 'games': tuple(GameIdentity(**row) for row in raw_run['games'])})
            games = tuple(GameProjection(**{**row, 'identity': GameIdentity(**row['identity'])}) for row in projected['games'])
            projections.append(SeedEvaluationProjection(run, projected['used_decisions'], projected['conditions_sha256'], games))
            training_receipts.append(seed_training_sha)
            evaluation_receipts.append(evaluation_sha)
            if seed_training_sha == training_sha:
                own_evaluation_sha = evaluation_sha
        plan = EvaluationPlan(original.config.learning_seeds, original.config.evaluation_game_seeds,
            original.config.decision_budget, campaign['conditions_sha256'], tuple(item.run for item in projections))
        objective = aggregate_evaluation(plan, tuple(projections), allow_unmeasured_elapsed=True)
        aggregate, aggregate_sha = store.get(trial + '/evaluation.json')
        tell, _ = store.get(trial + '/tell.receipt.json')
        tell_intent, _ = store.get(trial + '/tell.intent.json')
        if (own_evaluation_sha is None or aggregate['training_receipts'] != training_receipts
                or aggregate['evaluation_receipts'] != evaluation_receipts
                or aggregate['projection_sha256'] != objective.projection_sha256
                or aggregate['label'] != objective.label or aggregate['value'] != objective.value
                or tell != tell_intent or tell['state'] != 'COMPLETE' or tell['reason'] is not None
                or tell['evaluation_receipt_sha256'] != aggregate_sha
                or tell['proposal_sha256'] != training['proposal_sha256']
                or tell['proposal_sha256'] != aggregate['proposal_sha256']
                or type(tell['value']) not in (int, float) or not math.isfinite(tell['value'])
                or tell['value'] != aggregate['value']):
            raise ContractError('original campaign did not acknowledge a verified final-D objective')
        return {'value': objective.value, 'aggregate_sha256': aggregate_sha, 'seed_evaluation_sha256': own_evaluation_sha}


def audit_run(parent: Path, *, case: str | None, allow_unqualified_archive: bool = False,
              require_objective: bool = False) -> Json:
    from gf_cli.config import load_rust_player_effective
    from gf_common.hpo import optimizer_delta
    from gf_models.structured_sealed import MAX_SEALED_SCAN_BYTES, SealedScan
    from gf_training.hpo_update_storage import check_update_inventory, read_hpo_update
    from gf_training.lineage import run_lock
    from gf_training.rust_player_lineage import (
        validate_generation_pool,
        validate_record_shape,
        validate_run,
    )
    from gf_training.rust_ppo_diagnostics import audit_source_update
    from gf_training.structured_lineage import _ChainScan
    from gf_training.structured_rollout import _owned_bytes

    if case is None and not require_objective:
        raise ContractError('select an original smoke case or the final objective')
    if allow_unqualified_archive and require_objective:
        raise ContractError('an unqualified archive cannot attest a final objective')
    started = time.monotonic()
    parent = parent.absolute()
    with run_lock(parent) as ownership:
        header = SealedScan(max_owned_bytes=64 * 1024**2, deadline=started + 60).object(parent / 'run.json')
        config = header['effective_config']
        limit = min(integer(config['preprocessing']['memory_budget_mib'], 1) * 1024**2,
            integer(config['hpo_spec']['operating']['source_budget_bytes'], 1), MAX_SEALED_SCAN_BYTES)
        seconds = config['run']['wall_seconds']
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            raise ContractError('positive original run wall budget required for offline audit')
        deadline = started + seconds
        del header, config
        with _ChainScan(directory=parent, max_owned_bytes=limit, deadline=deadline) as scan:
            state = validate_run(scan.object(parent / 'run.json'), hpo=True)
            state_sha = scan.verified_digest(parent / 'run.json')
            operation, cold, completion_sha = _cold_receipt(scan, parent, state, state_sha,
                archive=allow_unqualified_archive)
            config_path = Path(operation['config_path'])
            loaded = load_rust_player_effective(config_path, expected_sha256=state['config_sha256'])
            scan.charge(_owned_bytes(loaded))
            if canonical(loaded.effective) != canonical(state['effective_config']):
                raise ContractError('actual supervised input differs from the completed parent')
            spec = loaded.effective['hpo_spec']
            _check_goal(state, spec, case=case, objective=require_objective)
            model = loaded.effective['model']
            if case in ('five', 'heuristic', 'heuristic_refresh') and (
                    model['version'] != '5' or model['temporal'].get('window_size') != 8):
                raise ContractError(f'{case} smoke requires the public W8 model')
            check_update_inventory(parent, state['updates'], state, scan)
            records: list[Json] = []
            hashes: list[str] = []
            for generation in range(state['updates'] + 1):
                path = parent / 'generations' / f'{generation:06}.json'
                body = validate_record_shape(scan.object(path), 'generation', hpo=True)
                if (body['generation'] != generation or body['run_id'] != state['run_id']
                        or body['parent_sha256'] != (hashes[-1] if hashes else None)):
                    raise ContractError('immutable generation chain differs from actual committed updates')
                validate_generation_pool(body, state)
                records.append(body)
                hashes.append(scan.verified_digest(path))
            if (state['generation_sha256'] != hashes[-1]
                    or scan.object(parent / 'latest.json') != {'generation': state['updates'], 'sha256': hashes[-1]}
                    or records[-1]['used_decisions'] != state['used_decisions']
                    or records[-1]['optimizer_steps'] != state['optimizer_steps']):
                raise ContractError('terminal state and actual latest committed generation disagree')
            if cold is not None and cold['saved_pair']['artifact_files'] != records[-1]['artifact_files']:
                raise ContractError('cold final saved pair differs from the immutable latest generation')
            updates = []
            for generation, current in enumerate(records[1:], 1):
                previous = records[generation - 1]
                update = validate_record_shape(read_hpo_update(parent, generation, state, current['update_sha256'], scan=scan),
                    'update', hpo=True)
                proof = update['source_proof']
                used, collected = update['used_decisions'], update['collected_decisions']
                recipe = spec['training_recipe']
                expected_delta = optimizer_delta(used, epochs=recipe['epochs'], minibatch_size=recipe['minibatch_size'])
                if (not 0 < used <= collected or current['used_decisions'] - previous['used_decisions'] != used
                        or current['collected_decisions'] - previous['collected_decisions'] != collected
                        or current['optimizer_steps'] - previous['optimizer_steps'] != expected_delta
                        or update['expected_optimizer_step_delta'] != expected_delta):
                    raise ContractError('committed v2 learner counts or optimizer step delta differ')
                if cold is not None:
                    fact = cold['updates'][generation - 1]
                    expected = {'manifest_sha256': update['collection_manifest_sha256'],
                        'numeric_sha256': update['numeric_sha256'], 'learner_decisions': update['accepted_decisions'],
                        'source_set_sha256': proof['source_set_sha256'], 'episode_digests': proof['episode_digests']}
                    if any(fact[key] != value for key, value in expected.items()):
                        raise ContractError('immutable update differs from the cold Source receipt')
                inference_files = {n: records[n]['inference_sha256']
                    for n in (generation - 1, *previous['parent_controls']['snapshot_pool'])}
                remaining = limit - scan.retained
                audit_source_update(ownership, loaded, state, previous, current, update, full=True,
                    max_owned_bytes=remaining, deadline=deadline, inference_files=inference_files)
                report = _source_report(ownership, loaded, state, records, hashes, update,
                    limit=remaining, deadline=deadline, required_loss=case is not None and not allow_unqualified_archive)
                report['update_sha256'] = current['update_sha256']
                scan.charge(_owned_bytes(report))
                updates.append(report)
            outcome = {'schema_version': 1, 'kind': 'hpo6-selfplay-audit-v1', 'case': case,
                'run_id': state['run_id'], 'model': model['model_id'], 'model_version': state['model_version'],
                'window_size': model['temporal'].get('window_size'),
                'state_sha256': state_sha, 'generation_sha256': hashes[-1],
                'cold_completion_sha256': completion_sha, 'committed_updates': state['updates'],
                'stop_reason': state['stop_reason'], 'original_status': state['status'],
                'used_decisions': state['used_decisions'], 'collection_audit': 'full Journal, Replay and numeric',
                'verified_smoke': not allow_unqualified_archive and completion_sha is not None and not require_objective,
                'updates': updates}
            control_peak = scan.peak
            scan.finalize()
        # Release parent custody before checking campaign-wide objective records.
    if require_objective:
        assert completion_sha is not None
        outcome['final_objective'] = _recorded_objective(loaded, parent, state, completion_sha, deadline=deadline)
    outcome['external_audit'] = {'seconds': time.monotonic() - started, 'wall_budget_seconds': seconds,
        'shared_source_budget_bytes': limit, 'control_scan_peak_estimated_bytes': control_peak}
    return outcome


def main(argv: list[str] | None = None) -> int:
    from gf_common.artifact_hash_policy import hash_verification

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--case', choices=tuple(SMOKES))
    parser.add_argument('--allow-unqualified-archive', action='store_true',
        help='read diagnostic Source evidence without claiming cold closure or observed loss when receipts are missing')
    parser.add_argument('--require-objective', action='store_true',
        help='require the full decision budget and existing acknowledged final-D objective')
    args = parser.parse_args(argv)
    try:
        with hash_verification(True):
            print(canonical(audit_run(args.run_dir, case=args.case,
                allow_unqualified_archive=args.allow_unqualified_archive, require_objective=args.require_objective)))
    except (OSError, ValueError, TimeoutError, KeyError, TypeError, RuntimeError) as error:
        print(canonical({'verified_smoke': False, 'error': type(error).__name__, 'reason': str(error)}))
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
