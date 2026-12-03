"""Compatibility checks for versioned configuration presets."""

from __future__ import annotations

import json
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest

from gf_common.domain import ContractError

ROOT = Path(__file__).resolve().parents[1]
CATALOG = Path("configs/preset-releases.toml")
TRAIN = "configs/experiments/ppo.toml"
OLD_HPO = "configs/hpo/mlp-256-convergence-1000-v3-startup-v2.toml"
V7_HPO = "configs/hpo/model5-w8-grouped-v7.toml"
V7_BASE = "configs/experiments/hpo-rust-model5-w8-grouped-v7-base.toml"
ADR = "docs/adr/0105-grouped-v7-checkpoint-evaluation.md"


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com",
         "-c", "commit.gpgsign=false", *args],
        cwd=root, check=True, capture_output=True,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    shutil.copytree(ROOT / "configs", tmp_path / "configs", ignore=shutil.ignore_patterns(".*"))
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "commit", "--allow-empty", "-qm", "initial checkout")
    return tmp_path


def _release(root: Path, kind: str, path: str, version: int = 1) -> dict[str, Any]:
    from tools.check_config_presets import inspect_preset

    info = inspect_preset(root, kind, path)
    return {"lineage": "convergence", "version": version, "entry": path, "features": list(info.features)}


def _write(root: Path, rows: dict[str, list[dict[str, Any]]], *, pins: dict[str, str] | None = None) -> None:
    from tools.check_config_presets import inspect_preset

    if pins is None:
        pins = {}
        for kind, releases in rows.items():
            for release in releases:
                info = inspect_preset(root, kind, release["entry"], release.get("support_files", ()))
                pins.update(info.files)
    lines = ["schema_version = 1"]
    for kind, releases in rows.items():
        for release in releases:
            lines.append(f"\n[[{kind}]]")
            for key, value in release.items():
                if isinstance(value, dict):
                    value = "{ " + ", ".join(f"{json.dumps(k)} = {json.dumps(v)}" for k, v in value.items()) + " }"
                else:
                    value = json.dumps(value)
                lines.append(f"{key} = {value}")
    lines.append("\n[files]")
    lines.extend(f"{json.dumps(path)} = {json.dumps(sha)}" for path, sha in pins.items())
    (root / CATALOG).write_text("\n".join(lines) + "\n")


def test_entry_inspection_distinguishes_hpo_training_and_file_closure() -> None:
    from tools.check_config_presets import inspect_preset

    ref = inspect_preset(ROOT, "hpo", OLD_HPO)
    v7 = inspect_preset(ROOT, "hpo", V7_HPO, ("configs/uv/model5-v7/uv.lock",))
    train = inspect_preset(ROOT, "training", TRAIN)
    assert "standalone-pause-resume" in ref.features
    assert "standalone-pause-resume" not in v7.features
    assert {"checkpoint-evaluation", "weighted-evaluation-opponents", "native-ppo-source"} <= set(v7.features)
    assert {"configs/hpo/model5-w8-grouped-v7.toml", "configs/test-server-startup-v2.toml",
            "configs/uv/model5-v7/uv.lock"} <= set(v7.files)
    assert "ppo-training" in train.features
    assert "configs/training/ppo.toml" in train.files
    with pytest.raises(ContractError):
        inspect_preset(ROOT, "training", OLD_HPO)


def test_native_batched_evaluation_is_an_additive_successor_capability(repo: Path) -> None:
    from tools.check_config_presets import inspect_preset

    predecessor = inspect_preset(repo, "hpo", V7_HPO)
    assert "native-batched-evaluation" not in predecessor.features
    entry = "configs/hpo/model5-w8-native-evaluation-successor.toml"
    selected = (repo / V7_HPO).read_text().replace(
        "[operating.checkpoint_evaluation]\n",
        '[operating.checkpoint_evaluation]\nruntime = "rust-player-batched-v1"\n',
        1,
    )
    (repo / entry).write_text(selected)
    successor = inspect_preset(repo, "hpo", entry)
    assert set(successor.features) == set(predecessor.features) | {"native-batched-evaluation"}


def test_native_saved_evaluation_audit_is_an_additive_v4_capability(repo: Path) -> None:
    from tools.check_config_presets import inspect_preset

    catalog = tomllib.loads((repo / CATALOG).read_text())
    release = next(row for row in catalog["hpo"] if row["lineage"] == "mlp-convergence" and row["version"] == 3)
    predecessor = inspect_preset(repo, "hpo", release["entry"])
    assert predecessor.features == tuple(release["features"])
    assert "native-batched-evaluation" in predecessor.features
    assert "native-saved-evaluation-audit" not in predecessor.features

    entry = "configs/hpo/model5-w8-native-audit-successor.toml"
    selected = (repo / release["entry"]).read_text().replace(
        "[operating.checkpoint_evaluation]\n",
        "[operating.checkpoint_evaluation]\naudit_workers = 8\n",
        1,
    )
    (repo / entry).write_text(selected)
    successor = inspect_preset(repo, "hpo", entry)
    assert set(successor.features) == set(predecessor.features) | {"native-saved-evaluation-audit"}


def test_hpo_only_base_is_not_an_ordinary_training_entry() -> None:
    from tools.check_config_presets import inspect_preset

    with pytest.raises(ContractError, match="requires standalone native HPO6"):
        inspect_preset(ROOT, "training", V7_BASE)


def test_dependency_change_and_wrong_pins_are_rejected(repo: Path) -> None:
    from tools.check_config_presets import check_catalog, inspect_preset

    rows = {"training": [_release(repo, "training", TRAIN)]}
    _write(repo, rows)
    check_catalog(repo)
    dep = repo / "configs/training/ppo.toml"
    before = dep.read_bytes()
    dep.write_bytes(before + b"\n# Changed dependency\n")
    with pytest.raises(ContractError, match="configs/training/ppo.toml"):
        check_catalog(repo)
    dep.write_bytes(before)
    pins = inspect_preset(repo, "training", TRAIN).files
    _write(repo, rows, pins={**pins, "configs/extra.toml": "0" * 64})
    with pytest.raises(ContractError, match="configs/extra.toml"):
        check_catalog(repo)
    _write(repo, rows, pins={path: digest for path, digest in pins.items() if path != TRAIN})
    with pytest.raises(ContractError, match=TRAIN):
        check_catalog(repo)


def test_release_cannot_capture_a_config_reference_through_a_symlink(repo: Path) -> None:
    from tools.check_config_presets import inspect_preset

    alias = repo / "configs/training/ppo-alias.toml"
    alias.symlink_to("ppo.toml")
    entry = repo / TRAIN
    entry.write_text(entry.read_text().replace("../training/ppo.toml", "../training/ppo-alias.toml"))
    with pytest.raises(ContractError, match="ppo-alias.toml"):
        inspect_preset(repo, "training", TRAIN)


def test_release_rejects_reference_whose_lexical_and_resolved_paths_differ(repo: Path) -> None:
    from gf_cli.config import load_config
    from tools.check_config_presets import inspect_preset

    training = repo / "configs/training"
    other = repo / "configs/other"
    (other / "nested").mkdir(parents=True)
    (other / "ppo.toml").write_text((training / "ppo.toml").read_text().replace("1000", "123"))
    (training / "redirect").symlink_to(other / "nested", target_is_directory=True)
    entry = repo / TRAIN
    entry.write_text(entry.read_text().replace("../training/ppo.toml", "../training/redirect/../ppo.toml"))
    assert load_config(entry).config.training.max_updates == 123
    with pytest.raises(ContractError, match="redirect"):
        inspect_preset(repo, "training", TRAIN)


def test_release_rejects_default_server_config_symlink(repo: Path) -> None:
    from gf_cli.config import ServerConfig, load_config
    from tools.check_config_presets import inspect_preset

    entry = repo / TRAIN
    entry.write_text(entry.read_text().replace('config = "../test-server.toml"\n', ""))
    default = entry.parent / ServerConfig().config
    default.parent.mkdir()
    for target in (repo / "configs/test-server.toml", repo / "configs/test-server-startup-v2.toml"):
        default.symlink_to(target)
        assert Path(load_config(entry).config.server.config) == target
        with pytest.raises(ContractError, match=default.relative_to(repo).as_posix()):
            inspect_preset(repo, "training", TRAIN)
        default.unlink()


def test_successor_removal_requires_accepted_status_and_keeps_past_approval(repo: Path) -> None:
    from tools.check_config_presets import check_catalog

    first, second = _release(repo, "hpo", OLD_HPO), _release(repo, "hpo", V7_HPO, 2)
    rows = {"hpo": [first, second]}
    adr = repo / ADR
    adr.parent.mkdir(parents=True)
    adr.write_text("# Decision\n\n- Status: Proposed\n\n## Context\n\n- Status: Accepted\n")
    _write(repo, rows)
    with pytest.raises(ContractError, match="standalone-pause-resume"):
        check_catalog(repo)
    second["removed_features"] = {"standalone-pause-resume": ADR}
    _write(repo, rows)
    with pytest.raises(ContractError, match="Accepted"):
        check_catalog(repo)
    adr.write_text("# Decision\n\n- Status: Superseded\n")
    with pytest.raises(ContractError, match="Accepted"):
        check_catalog(repo)
    adr.write_text("# Decision\n\n- Status: Proposed\n- Status: Accepted\n")
    with pytest.raises(ContractError, match="Accepted"):
        check_catalog(repo)
    adr.write_text("# Decision\n\n- Status: accepted\n")
    check_catalog(repo)
    _git(repo, "add", "configs", "docs")
    _git(repo, "commit", "-qm", "publish presets")
    adr.write_text("# Decision\n\n- Status: Superseded\n")
    check_catalog(repo)


def test_versions_and_existing_git_snapshot(repo: Path) -> None:
    from tools.check_config_presets import check_catalog

    row = _release(repo, "training", TRAIN, 2)
    _write(repo, {"training": [row]})
    with pytest.raises(ContractError, match="version"):
        check_catalog(repo)
    row["version"] = 1
    _write(repo, {"training": [row]})
    check_catalog(repo)
    _git(repo, "add", "configs")
    _git(repo, "commit", "-qm", "publish preset")

    dep = repo / "configs/training/ppo.toml"
    with dep.open("a") as stream:
        stream.write("\n# Attempt to rewrite a released input and its pin\n")
    _write(repo, {"training": [row]})
    with pytest.raises(ContractError, match="existing.*pin"):
        check_catalog(repo)
    with pytest.raises(ContractError, match="base ref"):
        check_catalog(repo, base_ref="unknown-revision")
