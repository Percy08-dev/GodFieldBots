"""Exercise admission, original Pack loading, and Rust facts at the Python boundary."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gf_common.domain import ContractError, canonical
from gf_common.group_pack import MIB, PackMember, encode_pack, unpack_raw
from gf_training import group_pack_source, native_backend
from tests.test_group_pack_game_source import owner
from tests.test_group_pack_storage import writer


def _originals(root: Path) -> tuple[Path, dict[str, Any]]:
    w = writer(root)
    manifest: dict[str, Any] = {
        'schema_version': 8, 'collection_role': 'hpo-evaluation', 'run_id': 'run-1',
        'config': {'actions': {}}, 'policy_bindings': {}, 'neural_inputs': {},
        'episodes': [], 'schedule': [], 'groups': [], 'runtime_evidence': [],
    }
    for pair in range(2):
        ids = [f'eval-p{pair:06}-seat{seat}' for seat in range(2)]
        group = {'seed': f'seed-{pair}', 'episodes': [{'episode_id': name} for name in ids]}
        manifest['schedule'].append(group)
        manifest['groups'].append({'shared_slots': []})
        manifest['runtime_evidence'].append({})
        members = []
        index = []
        for name in ids:
            game = f'game-{name}'
            episode = {'episode_id': name, 'game_id': game, 'decisions': 1}
            manifest['episodes'].append(episode)
            index.append({'episode_id': name, 'game_id': game, 'record': {'episode': name}})
            w.store_control(f'{name}/result.json', canonical(episode).encode())
            members.extend(PackMember(kind, f'{name}/{filename}', filename.encode())
                           for kind, filename in (
                               ('result', 'native-terminal.json'),
                               ('journal', 'player-1.jsonl'), ('journal', 'player-2.jsonl'),
                               ('replay', 'replay-player-1.json'), ('replay', 'replay-player-2.json'),
                               ('candidates', 'player-1-decision-000000.columns'),
                               ('diagnostic', 'measurement.bin'),
                           ))
        pack = encode_pack(tuple(members))
        w.submit(ids[0], pack, raw_bytes=len(unpack_raw(pack)),
                 record={'seed': group['seed'], 'episode_ids': ids}, episodes=index)
    w.store_control('manifest.json', canonical(manifest).encode())
    w.store_control('report.json', b'{}')
    locator = w.seal()
    envelope = root / 'envelope'
    envelope.mkdir()
    (envelope / 'collection.locator.json').write_text(canonical({
        'format': 'sqlite-group-pack-locator-v1', 'schema_version': 1,
        'descriptor': str(locator.path), 'descriptor_sha256': hashlib.sha256(locator.path.read_bytes()).hexdigest(),
    }))
    return envelope, manifest


@pytest.mark.parametrize('outcome', ['ok', 'foreign', 'missing-group', 'foreign-candidate', 'failure', 'pool-expired'])
@pytest.mark.parametrize('borrowed', [False, True])
def test_native_eval8_stages_each_original_pack_once_and_retires_grant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str, borrowed: bool,
) -> None:
    from gf_training.group_pack_pool import PackedArtifactPool
    from gf_training.rust_player_evaluation import _BorrowedVerifierRetirement

    envelope, manifest = _originals(tmp_path)
    lender = PackedArtifactPool(max_owned_bytes=512 * MIB, deadline=time.monotonic() + 30) if borrowed else None
    holder = object()
    hold = lender.hold_close(holder) if lender is not None else None
    held = lender.budget.used if lender is not None else 0
    source = owner(envelope, lender)
    retirement = _BorrowedVerifierRetirement(source, hold, holder) if borrowed else source
    budget = source.pool.budget
    read_pack = group_pack_source.verified_pack
    loads: list[str] = []

    def track(*args: Any) -> Any:
        loads.append(args[2]['group_id'])
        return read_pack(*args)

    def audit(shared, pairs, workers, memory_bytes, max_source_bytes, max_record_bytes, deadline):
        assert json.loads(shared) == {'run_id': 'run-1', 'actions': {}, 'policy_bindings': {}, 'neural_inputs': {}}
        assert len(pairs) == workers == 2
        assert budget.used == budget.limit
        assert memory_bytes < budget.limit
        assert time.monotonic() < deadline == min(source.deadline, source.pool.deadline)
        assert max_record_bytes <= max_source_bytes
        assert source.artifacts is not None and not source.artifacts._loans
        facts = []
        for raw_context, members in pairs:
            context = json.loads(raw_context)
            ids = [row['episode_id'] for row in context['group']['episodes']]
            assert context['index_group']['episode_ids'] == ids
            assert [row['episode_id'] for row in context['index_episodes']] == ids
            original = dict(members)
            assert all(f'{name}/measurement.bin' not in original for name in ids)
            for name in ids:
                assert json.loads(original[f'{name}/result.json'])['episode_id'] == name
            facts.append({'group_id': ids[0], 'accepted_decisions': 2,
                          'candidate_names': sorted(name for name in original if name.endswith('.columns'))})
        if outcome == 'failure':
            raise InterruptedError('original Rust audit failed')
        if outcome == 'pool-expired':
            source.pool.deadline = time.monotonic() - 1
        if outcome == 'foreign':
            facts[-1]['group_id'] = 'foreign'
        if outcome == 'missing-group':
            facts.pop()
        if outcome == 'foreign-candidate':
            facts[-1]['candidate_names'][0] = 'foreign.columns'
        return canonical(facts).encode()

    def rejected() -> None:
        error = {'failure': InterruptedError, 'pool-expired': TimeoutError}.get(outcome, ContractError)
        with pytest.raises(error) as failed:
            source.audit_eval8_pairs(manifest, workers=2)
        if isinstance(retirement, _BorrowedVerifierRetirement):
            retirement.capture(failed.value)

    monkeypatch.setattr(group_pack_source, 'verified_pack', track)
    monkeypatch.setattr(native_backend, 'load_native', lambda: SimpleNamespace(
        audit_eval8_pairs=audit,
        build_info=lambda: [('card_instance_eval8_audit', 'eval8-pair-audit-v1')],
    ))
    try:
        for name, entry in source._entries.items():
            source.remember_inventory_entry(name, entry.get('length', entry.get('bytes')), entry['sha256'])
        proof = source.files.copy()
        assert source.artifacts is not None
        before = budget.used - source._charge_bytes - source.artifacts._detached_charge
        if outcome == 'ok':
            assert source.audit_eval8_pairs(manifest, workers=2) == 4
            assert source.files == proof
        else:
            rejected()
        assert loads == ['eval-p000000-seat0', 'eval-p000001-seat0']
        assert budget.used == before + source._charge_bytes + source.artifacts._detached_charge
    finally:
        retirement.close()
        assert budget.used == held
        if hold is not None and lender is not None:
            assert not lender.closed
            hold.retire(holder)
            lender.close()
    assert budget.used == 0


def test_native_audit_selection_refuses_fresh_before_opening_original(tmp_path: Path) -> None:
    from gf_cli.hpo_config import campaign_config
    from gf_cli.hpo_evaluation import verify_saved_evaluation
    from tests.test_hpo_checkpoint_config import _campaign_file

    raw = _campaign_file('model5-w8-grouped-v7-v2')
    raw['operating']['checkpoint_evaluation'].pop('runtime', None)
    loaded = campaign_config(raw, origin=tmp_path)
    with pytest.raises(ContractError, match='Native Eval8'):
        verify_saved_evaluation(tmp_path / 'absent', loaded, {}, deadline=time.monotonic() + 30,
                                _native_audit_workers=2)



def test_native_eval8_requires_matching_build_capability_before_loading_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    envelope, manifest = _originals(tmp_path)
    source = owner(envelope)

    def unexpected(*args: Any) -> Any:
        pytest.fail('unexpected original load or incompatible native audit')

    monkeypatch.setattr(group_pack_source, 'verified_pack', unexpected)
    monkeypatch.setattr(native_backend, 'load_native', lambda: SimpleNamespace(
        audit_eval8_pairs=unexpected,
        build_info=list,
    ))
    try:
        with pytest.raises(ContractError, match='capability unavailable'):
            source.audit_eval8_pairs(manifest, workers=2)
    finally:
        source.close()


@pytest.mark.parametrize('case', ['legacy', 'selected', 'override', 'interrupt'])
def test_saved_verifier_uses_frozen_worker_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    from gf_cli import hpo_evaluation
    from gf_cli.hpo_config import campaign_config
    from gf_common.card_instance_collection import hpo_evaluation_baseline_fields
    from gf_common.hpo_checkpoint_evaluation import (
        NATIVE_BATCHED_EVALUATION,
        checkpoint_evaluation_opponent,
    )
    from gf_training import structured_source
    from gf_training.group_pack_game_source import PackedSourceOwner
    from tests.test_hpo_checkpoint_config import _campaign_file

    raw = _campaign_file('model5-w8-grouped-v7-v2')
    evaluation = raw['operating']['checkpoint_evaluation']
    evaluation['runtime'] = NATIVE_BATCHED_EVALUATION
    if case != 'legacy':
        evaluation['audit_workers'] = 8
    loaded = campaign_config(raw, origin=tmp_path)
    actions = loaded.base.config.actions
    seeds = loaded.config.evaluation_game_seeds
    linkage = {'purpose': 'checkpoint', 'evaluation_id': 'sample', 'game_seeds': list(seeds),
               **hpo_evaluation_baseline_fields(actions,
                   checkpoint_evaluation_opponent(loaded.config.checkpoint_evaluation), checkpoint=True)}
    manifest = {'linkage': linkage}
    count = 2 * len(seeds)
    proof = {'games': count, 'missing_replays': [], 'closure_counts': {'natural': count}}
    events: list[str] = []

    def inspect(actual_owner, actual_actions, split, **options):
        events.append('inspect')
        assert type(actual_owner) is PackedSourceOwner
        assert actual_actions is actions and split == 'validation'
        if case == 'legacy':
            assert options['_summary_only'] and '_native_audit_workers' not in options
        else:
            assert not options['_summary_only'] and options['_native_audit_workers'] == 8
        if case == 'interrupt':
            raise InterruptedError('native audit failed')
        return SimpleNamespace(manifest=manifest, proof=proof)

    monkeypatch.setattr(PackedSourceOwner, '__init__', lambda *args, **kwargs: events.append('open'))
    monkeypatch.setattr(PackedSourceOwner, 'close', lambda self: events.append('close'))
    monkeypatch.setattr(PackedSourceOwner, 'finalize', lambda self: events.append('finalize'))
    monkeypatch.setattr(structured_source, '_inspect_component_collection', inspect)
    monkeypatch.setattr(hpo_evaluation, 'check_evaluation_execution', lambda *args: events.append('execution'))
    deadline = time.monotonic() + 30
    if case == 'override':
        with pytest.raises(ContractError, match='cannot be overridden'):
            hpo_evaluation.verify_saved_evaluation(tmp_path, loaded, linkage, deadline=deadline,
                evaluation_runtime=NATIVE_BATCHED_EVALUATION, _native_audit_workers=8)
        assert not events
    elif case == 'interrupt':
        with pytest.raises(InterruptedError, match='native audit failed'):
            hpo_evaluation.verify_saved_evaluation(tmp_path, loaded, linkage, deadline=deadline,
                evaluation_runtime=NATIVE_BATCHED_EVALUATION)
        assert events == ['open', 'inspect', 'close']
    else:
        assert hpo_evaluation.verify_saved_evaluation(tmp_path, loaded, linkage, deadline=deadline,
            evaluation_runtime=NATIVE_BATCHED_EVALUATION) == (manifest, proof)
        assert events == ['open', 'inspect', 'execution', 'finalize', 'close']
