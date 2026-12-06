"""Native HPO6 prejoin writer workspace configuration and cold reads."""

import tomllib
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from gf_cli.config import LoadedConfig, load_rust_player_effective
from gf_cli.hpo_config import (
    LoadedHPOConfig,
    campaign_config,
    load_hpo_config,
    materialize_hpo_run,
)
from gf_cli.rust_player_campaign import campaign_snapshot, load_campaign_snapshot
from gf_common.domain import ContractError, Json, canonical, digest
from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as LAYOUT
from gf_training.hpo_config import effective_settings
from gf_training.hpo_lineage import rust_player_hpo_spec
from tests.test_hpo_config import campaign_raw as legacy_campaign

PRESET = Path(__file__).resolve().parents[1] / "configs/hpo/model5-w8-grouped-v7-compact-eager-v8.toml"
WORKSPACE = "prejoin_retirement_workspace_bytes"
GIB = 1024**3
RUN_ID = "00000000-0000-0000-0000-000000000017"


def _run(loaded: LoadedHPOConfig) -> LoadedConfig:
    cfg = loaded.config
    settings = effective_settings(cfg.model, cfg.training, {}, layout=LAYOUT)
    return materialize_hpo_run(loaded, settings, learning_seed=17, run_id=RUN_ID)


def _reopen(raw: Json, path: Path) -> LoadedConfig:
    path.write_bytes(canonical(raw).encode())
    return load_rust_player_effective(path, expected_sha256=digest(raw))


def test_prejoin_workspace_round_trips_through_toml_and_saved_configs(tmp_path: Path) -> None:
    old = load_hpo_config(PRESET)
    raw = PRESET.read_text()
    base_name = tomllib.loads(raw)["base_experiment"]
    raw = raw.replace(f'base_experiment = "{base_name}"',
                      f'base_experiment = "{old.config.base_experiment}"')
    raw = raw.replace("[operating]\n", f"[operating]\n{WORKSPACE} = {8 * GIB}\n")
    path = tmp_path / "workspace.toml"
    path.write_text(raw)
    loaded = load_hpo_config(path)

    assert loaded.effective["operating"][WORKSPACE] == 8 * GIB
    assert canonical(asdict(loaded.config)) == canonical(loaded.effective)
    assert loaded.config.checkpoint_evaluation == old.config.checkpoint_evaluation
    assert loaded.config.study_identity == old.config.study_identity
    assert loaded.sha256 != old.sha256
    restored = load_campaign_snapshot(campaign_snapshot(loaded))
    assert restored.sha256 == loaded.sha256
    assert restored.effective == loaded.effective
    run = _run(restored)
    assert run.effective["hpo_spec"]["operating"][WORKSPACE] == 8 * GIB
    assert run.effective["run"]["post_host_seconds"] == 600
    assert run.sha256 != _run(old).sha256
    assert rust_player_hpo_spec(run.effective) == run.effective["hpo_spec"]
    reopened = _reopen(run.effective, tmp_path / "effective.json")
    assert reopened.effective == run.effective
    assert reopened.sha256 == run.sha256


@pytest.mark.parametrize(("timed", "checkpoint"), [(False, False), (False, True), (True, False)])
def test_workspace_projects_with_optional_timing_and_checkpoint_controls(
    timed: bool, checkpoint: bool, tmp_path: Path,
) -> None:
    raw = tomllib.loads(PRESET.read_text())
    operating = raw["operating"]
    operating[WORKSPACE] = GIB
    if not timed:
        operating.pop("post_host_seconds")
    if not checkpoint:
        operating.pop("checkpoint_evaluation")
    loaded = campaign_config(raw, origin=PRESET.parent)
    run = _run(loaded)
    spec = run.effective["hpo_spec"]

    assert spec["operating"][WORKSPACE] == GIB
    assert ("checkpoint_evaluation" in spec["operating"]) is checkpoint
    assert ("post_host_seconds" in run.effective["run"]) is timed
    assert _reopen(run.effective, tmp_path / "effective.json").sha256 == run.sha256


def test_absent_workspace_preserves_published_operating_bytes(tmp_path: Path) -> None:
    loaded = load_hpo_config(PRESET)
    run = _run(loaded)
    assert WORKSPACE not in asdict(loaded.config.operating)
    assert digest(loaded.effective["operating"]) == (
        "484a0db6d84e4261b32c2074cfb67b9d6eea158d8f8d010c58da334e42786053"
    )
    assert digest(run.effective["hpo_spec"]["operating"]) == (
        "d613eaca569bf8deb9b9374182adb1f1fa5a832f0a18e215fb75bb2c258d0dd9"
    )
    reopened = _reopen(run.effective, tmp_path / "legacy-effective.json")
    assert reopened.sha256 == run.sha256


@pytest.mark.parametrize("workspace", [True, 0, -1, 1.25, "1"])
def test_only_positive_integer_workspace_is_allowed(workspace: object, tmp_path: Path) -> None:
    raw = tomllib.loads(PRESET.read_text())
    raw["operating"][WORKSPACE] = workspace
    with pytest.raises(ContractError, match=WORKSPACE):
        campaign_config(raw, origin=PRESET.parent)

    effective = _run(load_hpo_config(PRESET)).effective
    effective["hpo_spec"]["operating"][WORKSPACE] = workspace
    with pytest.raises(ContractError, match=WORKSPACE):
        _reopen(effective, tmp_path / "invalid-workspace.json")


@pytest.mark.parametrize(("source_budget", "cap"), [
    (12 * GIB, 12 * GIB), (11 * GIB + 1, 11 * GIB), (13 * GIB, 12 * GIB),
])
def test_workspace_and_parent_fit_projected_source_hard_cap(source_budget: int, cap: int) -> None:
    raw = tomllib.loads(PRESET.read_text())
    raw["operating"]["source_budget_bytes"] = source_budget
    raw["operating"][WORKSPACE] = cap - raw["operating"]["parent_budget_bytes"]
    loaded = campaign_config(raw, origin=PRESET.parent)
    assert _run(loaded).effective["preprocessing"]["memory_budget_mib"] * 1024**2 == cap

    raw["operating"][WORKSPACE] += 1
    with pytest.raises(ContractError, match="Source.*hard cap"):
        campaign_config(raw, origin=PRESET.parent)

    expanded = replace(loaded.config.operating, prejoin_retirement_workspace_bytes=raw["operating"][WORKSPACE])
    with pytest.raises(ContractError, match="Source.*hard cap"):
        _run(replace(loaded, config=replace(loaded.config, operating=expanded)))


def test_cold_workspace_uses_stored_preprocessing_cap(tmp_path: Path) -> None:
    effective = _run(load_hpo_config(PRESET)).effective
    effective["hpo_spec"]["operating"][WORKSPACE] = 8 * GIB
    effective["preprocessing"]["memory_budget_mib"] = 10 * 1024

    with pytest.raises(ContractError, match="Source.*hard cap"):
        rust_player_hpo_spec(effective)
    with pytest.raises(ContractError, match="Source.*hard cap"):
        _reopen(effective, tmp_path / "overbudget-workspace.json")


def test_workspace_requires_native_hpo6(tmp_path: Path) -> None:
    raw = legacy_campaign()
    raw.setdefault("operating", {})[WORKSPACE] = GIB
    with pytest.raises(ContractError, match="Native HPO6"):
        campaign_config(raw, origin=tmp_path)


@pytest.mark.parametrize("change", ["scheduler", "window", "curriculum"])
def test_fresh_workspace_requires_the_native_prejoin_profile(change: str) -> None:
    raw = tomllib.loads(PRESET.read_text())
    raw["operating"].pop("checkpoint_evaluation")
    raw["operating"][WORKSPACE] = 8 * GIB
    if change == "scheduler":
        raw["runtime"]["scheduler"] = "fixed"
    elif change == "window":
        raw["model"]["temporal"]["window_size"] = 4
    else:
        raw.pop("training_opponents")
    with pytest.raises(ContractError, match=f"{WORKSPACE}.*grouped v7"):
        campaign_config(raw, origin=PRESET.parent)


def test_cold_workspace_requires_staged_collection(tmp_path: Path) -> None:
    effective = _run(load_hpo_config(PRESET)).effective
    effective["hpo_spec"]["operating"][WORKSPACE] = 8 * GIB
    effective["storage"].pop("collection_work_root")
    with pytest.raises(ContractError, match=f"{WORKSPACE}.*staged"):
        rust_player_hpo_spec(effective)
    with pytest.raises(ContractError, match=f"{WORKSPACE}.*staged"):
        _reopen(effective, tmp_path / "unstaged-workspace.json")
