from __future__ import annotations

import copy
import hashlib
from compression import zstd
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from gf_common.domain import ContractError, canonical
from gf_common.rust_ppo_source import PACK_AUDIT, TRAINING_DATA
from gf_common.structured import EventBank, Selection
from gf_models.arrays import atomic_json, sha256
from gf_models.structured_artifacts import semantics_v3
from gf_training import rust_ppo_rollout
from gf_training.hpo_collection import replay_selection, selection_for_counts
from gf_training.hpo_rollout import HpoRollout, read_hpo_rollout, write_hpo_rollout
from gf_training.structured_rollout import (
    CANDIDATE_FIELDS,
    EVENT_FIELDS,
    FRAME_FIELDS,
    _array,
    _episode_correspondence_digest,
    _hpo_semantics,
    _source_correspondence,
    _token_dtype,
    _write_rollout,
    game_episode_records,
    game_rollout,
    read_game_rollout,
)
from tests.neural_pt_support import read_rollout_arrays, write_rollout_arrays

MODE = {'training_data': TRAINING_DATA, 'audit': PACK_AUDIT}
SNAPSHOT = 'a' * 64


@pytest.fixture(params=[False, True], ids=['ordinary', 'hpo'])
def cohort(request):
    pytest.importorskip('torch')
    from tests.test_card_instance_learning import ACTIONS, LAYOUT, RULES, learner_for, records_for
    from tests.test_hpo_numeric import learner_for as hpo_learner

    hpo = request.param
    learner = hpo_learner() if hpo else learner_for()
    first = records_for(learner)
    signed = replace(first.selections[-1], logprob=-0.0, value=-0.0)
    first = game_episode_records(first.bank, first.frames, first.tables, first.selections[:-1] + (signed,),
        first.end_kind, first.outcome, actions=ACTIONS, rules=RULES)
    empty_bank = EventBank(2, 'no-learner-decisions', layout=LAYOUT, action_contract=ACTIONS.action_contract)
    empty = game_episode_records(empty_bank.view(), (), (), (), 'natural', 'draw', actions=ACTIONS, rules=RULES)
    records = first, empty
    selection = None
    if hpo:
        selection = selection_for_counts((3, 0), learning_seed=17, batch=0, decision_budget=2, used_before=0)
        locations = replay_selection(selection, (3, 0))
        reference = HpoRollout(records, learner.model, learner.training, actions=ACTIONS, rules=RULES,
            selected_locations=locations)
        declaration = _hpo_semantics(reference.model, reference._context)
    else:
        reference = game_rollout(records, learner.model, actions=ACTIONS, rules=RULES)
        declaration = semantics_v3(learner.model, layout=LAYOUT, action_contract=ACTIONS.action_contract, rules=RULES)
    digests = tuple(map(_episode_correspondence_digest, records))
    correspondence = _source_correspondence('b' * 64, declaration, digests, hpo=hpo, game=True)

    def read(directory, *, mode=MODE, snapshot=SNAPSHOT, files=None):
        path = directory / 'rollout.json.zst'
        sha = sha256(path if path.exists() else directory / 'rollout.json')
        options = {'actions': ACTIONS, 'rules': RULES, 'expected_correspondence': correspondence, '_ppo_source': mode,
            '_expected_files': files}
        if hpo:
            return read_hpo_rollout(directory, sha, learner.model, learner.training, expected_selection=selection,
                expected_snapshot_identity=snapshot, **options)
        return read_game_rollout(directory, sha, learner.model, declaration=declaration, **options)

    return SimpleNamespace(hpo=hpo, learner=learner, records=records, reference=reference, selection=selection,
        digests=digests, read=read)


def _persist(directory, cohort):
    from tests.test_hpo_owned_numeric import budget

    def row_arrays(index, position):
        episode = cohort.reference.episodes[index]
        frame, table = episode.frames[position], episode.tables[position]
        return ({name: _array(getattr(frame, name), _token_dtype(name)) for name in (*FRAME_FIELDS, *EVENT_FIELDS)},
            {name: _array(getattr(table, name), _token_dtype(name)) for name in CANDIDATE_FIELDS})

    def episode_arrays(index):
        episode = cohort.reference.episodes[index]
        selections = episode.records.selections
        result = {'selected': np.asarray([row.index for row in selections], dtype=np.int64),
            'old_logprob': np.asarray([row.logprob for row in selections], dtype=np.float32),
            'old_value': np.asarray([row.value for row in selections], dtype=np.float32)}
        if selections:
            result.update(advantage=episode.advantage, target=episode.target)
        return result

    episodes = tuple(SimpleNamespace(
        facts={'viewer': record.bank.actor, 'episode_id': record.bank.episode},
        boundary=record.bank.boundary, outcome=record.outcome,
        events=tuple(canonical(event).encode() for event in record.bank.events()),
        rows=tuple(SimpleNamespace(frame=frame, selection=selection)
            for frame, selection in zip(record.frames, record.selections, strict=True)))
        for record in cohort.records)
    writer = rust_ppo_rollout._RustTrainingRollout.__new__(rust_ppo_rollout._RustTrainingRollout)
    writer._budget = budget()
    writer._charge = writer._budget.reserve(1024)
    writer._context = cohort.reference._context
    writer._check = lambda: None
    writer._native = SimpleNamespace(row_arrays=row_arrays, episode_arrays=episode_arrays)
    writer._arrays = {}
    writer._numeric_limit = 64 * 1024**2
    writer._snapshot_owner = SimpleNamespace(identity=SNAPSHOT)
    writer.model = cohort.learner.model
    writer.training = cohort.learner.training if cohort.hpo else None
    writer.used_decisions = len(cohort.reference)
    writer.resident_bytes = 0
    writer.input_binding = cohort.reference.input_binding
    writer.action_config_hash = cohort.reference.action_config_hash
    try:
        writer._prepare(episodes, MODE, cohort.selection)
        writer._state = 'SEALED'
        metadata, _ = writer.persist(directory)
        return metadata
    finally:
        writer.close()
        assert writer._budget.used == 0


def _legacy_manifest(manifest, cohort):
    legacy = copy.deepcopy(manifest)
    legacy['schema_version'] = 8 if cohort.hpo else 7
    for ei, (episode, original) in enumerate(zip(legacy['episodes'], cohort.records, strict=True)):
        episode['selections'] = list(map(asdict, original.selections))
        for block in episode['raw_blocks']:
            block['key'] = f"e.{ei}.raw-events.{block['start']}"
        for pos, frame in enumerate(episode['frames']):
            prefix = f'e.{ei}.f.{pos}'
            frame.update(payload_key=prefix + '.payload', token_prefix=prefix, event_token_prefix=f'e.{ei}.event-tokens.{pos}')
    return legacy


def _write_legacy_rollout(directory, compressed, manifest, cohort):
    legacy = _legacy_manifest(manifest, cohort)
    archive = zstd.decompress((compressed / 'rollout.pt.zst').read_bytes())
    directory.mkdir()
    (directory / 'rollout.pt').write_bytes(archive)
    legacy['data'].pop('archive_bytes')
    legacy['data'].update(file='rollout.pt', size=len(archive), sha256=hashlib.sha256(archive).hexdigest())
    atomic_json(directory / 'rollout.json', legacy)
    return legacy


def test_native_writer_omits_redundancy_and_both_schemas_keep_exact_source(tmp_path, cohort, monkeypatch):
    compact = tmp_path / 'compact'
    def checked_asdict(value):
        assert not isinstance(value, Selection), 'Native writer constructed redundant Selection JSON'
        return asdict(value)
    with monkeypatch.context() as patch:
        patch.setattr(rust_ppo_rollout, 'asdict', checked_asdict)
        manifest = _persist(compact, cohort)
    assert manifest['schema_version'] == (10 if cohort.hpo else 9)
    assert {path.name for path in compact.iterdir()} == {'rollout.json.zst', 'rollout.pt.zst'}
    for episode in manifest['episodes']:
        assert 'selections' not in episode
        assert all('key' not in block for block in episode['raw_blocks'])
        assert all(not {'payload_key', 'token_prefix', 'event_token_prefix'} & frame.keys() for frame in episode['frames'])
    assert not manifest['episodes'][1]['frames']
    legacy = tmp_path / 'legacy'
    _write_legacy_rollout(legacy, compact, manifest, cohort)
    assert (compact / 'rollout.json.zst').stat().st_size < (legacy / 'rollout.json').stat().st_size
    reference = tmp_path / 'reference'
    reference_manifest = (write_hpo_rollout(reference, cohort.reference, selection=cohort.selection) if cohort.hpo
        else _write_rollout(reference, cohort.reference))
    actual_arrays = read_rollout_arrays(compact, manifest['data'])
    reference_arrays = read_rollout_arrays(reference, reference_manifest['data'])
    assert tuple(actual_arrays) == tuple(reference_arrays)
    for name, array in actual_arrays.items():
        original = reference_arrays[name]
        assert array.shape == original.shape and array.dtype == original.dtype
        assert array.tobytes() == original.tobytes()
    for directory in (compact, legacy):
        restored = cohort.read(directory)
        assert tuple(_episode_correspondence_digest(episode.records) for episode in restored.episodes) == cohort.digests
        assert np.signbit(restored.episodes[0].records.selections[-1].logprob)
        assert np.signbit(restored.episodes[0].records.selections[-1].value)
        assert not restored.episodes[1].records.frames
        assert list(restored.locations) == list(cohort.reference.locations)
        if cohort.hpo:
            assert restored.used_decisions == 2 < restored.collected_decisions == 3
        np.testing.assert_equal([restored.vector(i) for i in range(len(restored))],
            [cohort.reference.vector(i) for i in range(len(restored))])


@pytest.mark.parametrize(('damage', 'expected'), [('shape', 'scalar shape'), ('source', 'ORIGINAL native Source'),
    ('legacy-scalar', 'selection/scalar binding'), ('legacy-key', 'frame/token ownership'), ('mode', 'recipe'),
    ('opposite-schema', 'schema|recipe'), ('missing-mode', 'schema|recipe|origin|invalid fields'),
    ('redundant', 'invalid fields')])
def test_native_numeric_audit_refuses_corruption(tmp_path, cohort, damage, expected):
    directory = tmp_path / 'numeric'
    manifest = _persist(directory, cohort)
    if damage.startswith('legacy-'):
        manifest = _legacy_manifest(manifest, cohort)
    if damage == 'legacy-key':
        manifest['episodes'][0]['frames'][0]['payload_key'] = 'e.9.f.9.payload'
    elif damage == 'mode':
        manifest['ppo_source'] = {**MODE, 'audit': 'foreign-audit'}
    elif damage == 'opposite-schema':
        manifest['schema_version'] = 9 if cohort.hpo else 10
    elif damage == 'redundant':
        manifest['episodes'][0]['selections'] = list(map(asdict, cohort.records[0].selections))
    elif damage != 'missing-mode':
        arrays = read_rollout_arrays(directory, manifest['data'])
        if damage == 'shape':
            arrays['e.0.selected'] = arrays['e.0.selected'][:-1]
        else:
            arrays['e.0.old_logprob'] = arrays['e.0.old_logprob'].copy()
            # Flipping the sign of zero changes the exact canonical Source
            # Selection, despite leaving its numerical value equal.
            arrays['e.0.old_logprob'][-1] = 0.0 if damage == 'source' else -0.5
        manifest['data'] = write_rollout_arrays(directory, arrays)
    if damage == 'missing-mode':
        (directory / 'rollout.json.zst').unlink()
        atomic_json(directory / 'rollout.json', manifest)
    else:
        (directory / 'rollout.json.zst').write_bytes(zstd.compress((canonical(manifest) + '\n').encode()))
    with pytest.raises(ContractError, match=expected):
        cohort.read(directory, mode=None if damage == 'missing-mode' else MODE)


def _assert_replay_rows_equal(original, restored):
    assert list(map(len, original)) == list(map(len, restored)) == [3, 0]
    for original_episode, restored_episode in zip(original, restored, strict=True):
        for before, after in zip(original_episode, restored_episode, strict=True):
            assert before['identity'] == after['identity']
            assert set(before['inputs']) == set(after['inputs'])
            for name, expected in before['inputs'].items():
                np.testing.assert_array_equal(after['inputs'][name], expected)


def test_fixed_input_diagnostics_derive_identical_frame_operands(tmp_path, cohort):
    from tools.model5_fixed_inference import replay_rows
    from tools.model5_fixed_ppo import checked_rollout

    compact = tmp_path / 'compact'
    manifest = _persist(compact, cohort)
    legacy = tmp_path / 'legacy'
    old = _write_legacy_rollout(legacy, compact, manifest, cohort)
    new_hash, new_rows = replay_rows(compact, cohort.learner.network)
    old_hash, old_rows = replay_rows(legacy, cohort.learner.network)
    assert new_hash == sha256(compact / 'rollout.json.zst')
    assert old_hash == sha256(legacy / 'rollout.json')
    _assert_replay_rows_equal(old_rows, new_rows)
    if cohort.hpo:
        arrays = read_rollout_arrays(compact, manifest['data'])
        fixed = checked_rollout(manifest, arrays, width=8)
        assert fixed.vectors == checked_rollout(old, arrays, width=8).vectors
        python = tmp_path / 'python'
        python_manifest = write_hpo_rollout(python, cohort.reference, selection=cohort.selection)
        python_arrays = read_rollout_arrays(python, python_manifest['data'])
        for schema in (5, 6):
            archived = python_manifest if schema == 5 else {**python_manifest, 'schema_version': 6,
                'origin': 'producer-owned-v1', 'encoder': 'canonical-python', 'snapshot_identity': SNAPSHOT}
            atomic_json(python / 'rollout.json', archived)
            _, python_rows = replay_rows(python, cohort.learner.network)
            _assert_replay_rows_equal(new_rows, python_rows)
            assert checked_rollout(archived, python_arrays, width=8).vectors == fixed.vectors
        with pytest.raises(ContractError, match='original snapshot identity'):
            cohort.read(compact, snapshot='c' * 64)


def test_numeric_reader_uses_committed_manifest_and_rejects_ambiguous_map(tmp_path, cohort):
    directory = tmp_path / 'numeric'
    manifest = _persist(directory, cohort)
    control = directory / 'rollout.json.zst'
    files = {control.name: sha256(control), manifest['data']['file']: manifest['data']['sha256']}
    assert len(cohort.read(directory, files=files)) == len(cohort.reference)
    with pytest.raises(ContractError, match='exactly one rollout manifest'):
        cohort.read(directory, files={**files, 'rollout.json': 'a' * 64})
    with pytest.raises(ContractError, match='exactly one rollout manifest'):
        cohort.read(directory, files={manifest['data']['file']: manifest['data']['sha256']})


def test_standalone_replay_does_not_fall_back_from_compressed_manifest(tmp_path, cohort):
    from tools.model5_fixed_inference import replay_rows

    directory = tmp_path / 'numeric'
    manifest = _persist(directory, cohort)
    atomic_json(directory / 'rollout.json', manifest)
    control = directory / 'rollout.json.zst'
    control.write_bytes(b'invalid zstd')
    with pytest.raises(ContractError, match='invalid rollout manifest zstd frame'):
        replay_rows(directory, cohort.learner.network)
    control.unlink()
    control.symlink_to('missing-target')
    with pytest.raises(ContractError, match='invalid bounded manifest'):
        replay_rows(directory, cohort.learner.network)
