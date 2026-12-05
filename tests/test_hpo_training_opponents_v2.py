import json
import re
from pathlib import Path

import pytest

from gf_cli.hpo_config import (
    campaign_config,
    load_hpo_config,
    materialize_hpo_run,
    normalized_rust_player_hpo,
)
from gf_cli.rust_player_campaign import campaign_snapshot, load_campaign_snapshot
from gf_common import training_opponents as opponents
from gf_common.domain import ContractError, canonical
from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as LAYOUT
from gf_training.hpo_config import HPOTrainingConfig, effective_settings, hpo_training_config
from tests.test_rust_player_config import ROOT, RUN_ID, campaign_raw

CASES = json.loads((ROOT / 'native/tests/fixtures/hpo_training_opponents_v2.json').read_text())


def descriptor(weights):
    return {'version': '2', 'generation_interval_updates': 2, 'weights': weights}


@pytest.mark.parametrize('case', CASES['valid'])
def test_shared_exact_allocation(case):
    value = opponents.parse_training_opponents(descriptor(case['weights']), hpo6=True)
    assert value == descriptor(case['weights'])
    assert opponents.allocate_training_opponents(value, collection_games=case['games'],
        completed_updates=case['updates']) == tuple(map(tuple, case['counts']))


@pytest.mark.parametrize('weights', CASES['invalid'])
def test_shared_invalid_weight_cases(weights):
    with pytest.raises(ContractError):
        opponents.parse_training_opponents(descriptor(weights), hpo6=True)


def test_available_generation_uses_completed_updates_and_positive_snapshots():
    resolve = opponents.opponent_generation_update
    assert resolve('gen-1', completed_updates=1, generation_interval_updates=2) is None
    assert resolve('gen-1', completed_updates=3, generation_interval_updates=2) == 2
    assert resolve('gen-1', completed_updates=7, generation_interval_updates=2) == 6
    assert resolve('gen-3', completed_updates=7, generation_interval_updates=2) == 2
    assert resolve('gen-1', completed_updates=7, generation_interval_updates=2**80) is None
    value = opponents.parse_training_opponents(descriptor({'gen-1': 1}), hpo6=True)
    with pytest.raises(ContractError, match='no eligible'):
        opponents.allocate_training_opponents(value, collection_games=4, completed_updates=1)


def _campaign_toml(path: Path, weights: str) -> Path:
    original = ROOT / 'configs/hpo/mlp-256-convergence-1000.toml'
    raw = original.read_text()
    raw = re.sub(r'^base_experiment = "([^"]+)"',
                 lambda match: f'base_experiment = "{(original.parent / match[1]).resolve()}"', raw,
                 flags=re.MULTILINE)
    raw = re.sub(r'(?m)^\[training_opponents\][\s\S]*?(?=^\[(?!training_opponents)|\Z)', '', raw)
    raw = re.sub(r'(?m)^collection_games = .*$', 'collection_games = 10', raw)
    path.write_text(raw + '\n[training_opponents]\nversion="2"\ngeneration_interval_updates=2\n'
                    f'weights={{ {weights} }}\n')
    return path


def test_normal_entry_preserves_exact_toml_and_materialized_identity(tmp_path):
    path = _campaign_toml(tmp_path / 'hpo.toml',
        'heuristic=0.49999999999999999999, self=5.0000000000000000001e-1, "gen-1"=0')
    loaded = load_hpo_config(path)
    assert loaded.effective['training_opponents'] == descriptor({
        'heuristic': '0.49999999999999999999', 'self': '0.50000000000000000001', 'gen-1': '0'})
    assert loaded.config.training.version == 'hpo-ppo-v2'
    assert loaded.config.training.collection_games == 10
    pinned = load_campaign_snapshot(campaign_snapshot(loaded))
    assert pinned.sha256 == loaded.sha256
    assert pinned.config.study_identity == loaded.config.study_identity
    settings = effective_settings(pinned.config.model, pinned.config.training, {}, layout=LAYOUT)
    run = materialize_hpo_run(pinned, settings, learning_seed=17, run_id=RUN_ID)
    assert run.effective['hpo_spec']['training_opponents'] == loaded.effective['training_opponents']
    assert canonical(normalized_rust_player_hpo(run.effective, inputs=run.inputs).effective) == canonical(run.effective)


def test_materialized_descriptor_and_recipe_versions_cannot_be_split(tmp_path):
    loaded = campaign_config(campaign_raw() | {'training_opponents': descriptor({'self': 1})}, origin=tmp_path)
    settings = effective_settings(loaded.config.model, loaded.config.training, {}, layout=LAYOUT)
    run = materialize_hpo_run(loaded, settings, learning_seed=17, run_id=RUN_ID)
    run.effective['hpo_spec'].pop('training_opponents')
    with pytest.raises(ContractError, match='recipe version'):
        normalized_rust_player_hpo(run.effective, inputs=run.inputs)


def test_v2_requires_an_additive_native_wheel_capability():
    from gf_cli.rust_player_entry import require_native_hpo_curriculum

    require_native_hpo_curriculum(None, {})
    require_native_hpo_curriculum({'version': '1'}, {})
    value = descriptor({'self': '1'})
    with pytest.raises(ContractError, match='runtime wheel'):
        require_native_hpo_curriculum(value, {})
    require_native_hpo_curriculum(value, {
        'card_instance_hpo_training_opponents_v2': 'hpo6;decimal-weights1;count-quota1'})


@pytest.mark.parametrize('weights', [
    'heuristic=0.5, self=0.50000000000000000001',
    'heuristic=0.5, self="0.5"',
    'heuristic=1, self=nan',
    'heuristic=1, self=1e-100000000',
    'heuristic=1.00000000000000000001',
])
def test_normal_entry_refuses_invalid_lexical_decimal(tmp_path, weights):
    path = _campaign_toml(tmp_path / 'hpo.toml', weights)
    with pytest.raises(ContractError, match='weight'):
        load_hpo_config(path)


def test_collection_count_grid_and_recipe_remain_versioned(tmp_path):
    raw = campaign_raw()
    raw['training_opponents'] = descriptor({'self': 1})
    raw['training'] = {'collection_games': 1}
    raw['space'] = {'parameters': [{'path': 'training.collection_games', 'kind': 'int',
                                   'low': 1, 'high': 10}], 'coupled': []}
    config = campaign_config(raw, origin=tmp_path).config
    settings = effective_settings(config.model, config.training,
        config.space.resolve({'training.collection_games': 9}), layout=LAYOUT)
    assert settings.training.collection_games == 9
    assert hpo_training_config(vars(settings.training)) == settings.training

    raw.pop('training_opponents')
    with pytest.raises(ContractError):
        campaign_config(raw, origin=tmp_path)
    raw['training'] = vars(HPOTrainingConfig(version='hpo-ppo-v2', collection_games=8))
    raw['space'] = {'parameters': [], 'coupled': []}
    with pytest.raises(ContractError, match='version'):
        campaign_config(raw, origin=tmp_path)
