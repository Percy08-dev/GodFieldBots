import tomllib
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from gf_cli.hpo_campaign import campaign_requests
from gf_cli.hpo_config import campaign_config, materialize_hpo_run, normalized_rust_player_hpo
from gf_common.domain import ContractError
from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as LAYOUT
from gf_models.hpo_config import model_defaults_v5
from gf_training.hpo_config import effective_settings

CONFIG = Path(__file__).resolve().parents[1] / "configs/hpo/mlp-256-convergence-1000.toml"


def _campaign(width=8):
    raw = tomllib.loads(CONFIG.read_text())
    model = model_defaults_v5()
    raw["model"] = asdict(replace(model, temporal=replace(model.temporal, window_size=width)))
    raw["runtime"]["inference_recipe"] = "batched-torch-parallel-window-v1"
    raw["operating"]["save_budget_bytes"] = 3 * 1024**3
    return raw


@pytest.mark.parametrize("width", (1, 4, 8, 16, 32))
def test_model5_fixed_campaign_survives_materialization(width):
    raw = _campaign(width)
    loaded = campaign_config(raw, origin=CONFIG.parent)
    settings = effective_settings(loaded.config.model, loaded.config.training, {}, layout=LAYOUT)
    assert campaign_requests(loaded.config, ()) == ((0, "control", settings),)
    run = materialize_hpo_run(loaded, settings, learning_seed=17,
                              run_id="00000000-0000-0000-0000-000000000017")
    resolved = normalized_rust_player_hpo(run.effective, inputs=run.inputs)
    assert resolved.config.model.architecture(layout=LAYOUT) == settings.model
    assert resolved.config.model.version == "5"
    assert resolved.config.model.event.kind == "position-feature-pooling"
    assert resolved.config.model.temporal.kind == "parallel-window-mlp"
    assert resolved.config.model.temporal.window_size == width


@pytest.mark.parametrize("recipe", ("batched-torch-graph-v1", "batched-torch-temporal-mlp-v1"))
def test_model5_rejects_legacy_runtime_recipe(recipe):
    raw = _campaign()
    raw["runtime"]["inference_recipe"] = recipe
    with pytest.raises(ContractError):
        campaign_config(raw, origin=CONFIG.parent)


@pytest.mark.parametrize("fields", ({}, {"hidden_size": 192}, {"kind": "joint-window-mlp"}))
def test_model5_rejects_implicit_or_legacy_toml_selector(fields):
    raw = _campaign()
    raw["model"] = {"version": "5", "temporal": fields}
    with pytest.raises(ContractError, match="explicit model.temporal.kind = parallel-window-mlp"):
        campaign_config(raw, origin=CONFIG.parent)


def test_model5_hpo_resolves_training_only_sample_with_fixed_architecture():
    raw = _campaign()
    raw.update(trial_count=2)
    raw["space"] = {
        "parameters": [{"path": "training.epochs", "kind": "categorical", "choices": [4, 2],
                        "when": {"model.state.kind": ["identity"]}}],
        "coupled": [{"name": "loss_weights", "paths": ["training.value_coefficient", "training.entropy_coefficient"],
                     "choices": [[.5, .01], [.75, .02]]}],
    }

    loaded = campaign_config(raw, origin=CONFIG.parent)
    config = loaded.config
    control = effective_settings(config.model, config.training, {}, layout=LAYOUT)
    assert campaign_requests(config, ()) == ((0, "control", control), (1, "sample", None))
    sampled = config.space.resolve({"training.epochs": 1, "loss_weights": 1})
    settings = effective_settings(config.model, config.training, sampled, layout=LAYOUT)
    assert settings.model == control.model == config.model
    assert settings.training == replace(config.training, epochs=2, value_coefficient=.75, entropy_coefficient=.02)
    assert settings.identity != control.identity
    run_id = "00000000-0000-0000-0000-000000000017"
    run = materialize_hpo_run(loaded, settings, learning_seed=17, run_id=run_id)
    resolved = normalized_rust_player_hpo(run.effective, inputs=run.inputs)
    assert resolved.config.model.architecture(layout=LAYOUT) == config.model
    assert resolved.config.hpo_spec["training_recipe"]["epochs"] == 2

    changed = effective_settings(config.model, settings.training,
                                 {"model.temporal.hidden_size": 128}, layout=LAYOUT)
    with pytest.raises(ContractError, match="different HPO model"):
        materialize_hpo_run(loaded, changed, learning_seed=17, run_id=run_id)


@pytest.mark.parametrize("space", [
    {"parameters": [{"path": "model.temporal.hidden_size", "kind": "fixed", "value": 192}], "coupled": []},
    {"parameters": [], "coupled": [{"name": "width_and_epochs",
        "paths": ["model.temporal.hidden_size", "training.epochs"], "choices": [[192, 4], [128, 2]]}]},
])
def test_model5_hpo_rejects_search_targets_that_change_the_fixed_model(space):
    raw = _campaign()
    raw["space"] = space
    with pytest.raises(ContractError, match="Model5 search permits only training"):
        campaign_config(raw, origin=CONFIG.parent)


def test_parallel_model5_requires_the_additive_native_capability():
    from gf_cli.rust_player_entry import require_native_hpo_model

    model = model_defaults_v5()
    old = {"card_instance_hpo_model5": "model5;temporal-mlp1;history-frames1"}
    with pytest.raises(ContractError, match="parallel Model5"):
        require_native_hpo_model(model, old)
    require_native_hpo_model(model, {
        "card_instance_hpo_model5_parallel_base": "model5;parallel-base1;history-frames1",
    })
