"""Compatibility checks for versioned configuration presets."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tarfile
import tomllib
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest

from gf_common.domain import ContractError

ROOT = Path(__file__).resolve().parents[1]
CATALOG = Path("configs/preset-releases.toml")
TRAIN = "configs/experiments/ppo.toml"
OLD_HPO = "configs/hpo/mlp-256-convergence-1000-v3-startup-v2.toml"
V7_HPO = "configs/hpo/model5-w8-grouped-v7-v2.toml"
MODEL5_DEFAULT = "configs/hpo/model5-w8-grouped-v7.toml"
MODEL5_COMPACT_EAGER = "configs/hpo/model5-w8-grouped-v7-compact-eager.toml"
MODEL5_TRANSITION_ADR = "docs/adr/0113-model5-v7-default-entry-transition.md"
MODEL5_RETIREMENT_ADR = "docs/adr/0117-model5-v7-canonical-fixed-preset.md"
MODEL5_PRE_RETIREMENT = "612acce3f3248f03c7d50ac390fc9b888023dd15"
MODEL5_PRE_UV_RENAME = "ba01e89fa8c27e8e544837a0404186a405033e1d"
MODEL5_FIXED_UV_LOCK = "configs/uv/model5-v7/uv.lock"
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


def _archived_config_checkout(tmp_path: Path, revision: str) -> Path:
    args = ["git", "archive", revision, "configs"]
    archive = subprocess.run(args, cwd=ROOT, capture_output=True, check=False)
    if archive.returncode:
        shallow = subprocess.run(["git", "rev-parse", "--is-shallow-repository"], cwd=ROOT,
                                 capture_output=True, check=True)
        if shallow.stdout.strip() == b"true":
            pytest.skip("the archived Model5 presets are outside this shallow checkout")
        archive.check_returncode()
    with tarfile.open(fileobj=BytesIO(archive.stdout)) as files:
        files.extractall(tmp_path, filter="data")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "commit", "--allow-empty", "-qm", "initial checkout")
    return tmp_path


@pytest.fixture
def model5_legacy_repo(tmp_path: Path) -> Path:
    return _archived_config_checkout(tmp_path, MODEL5_PRE_RETIREMENT)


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
    v7 = inspect_preset(ROOT, "hpo", MODEL5_DEFAULT, (MODEL5_FIXED_UV_LOCK,))
    train = inspect_preset(ROOT, "training", TRAIN)
    assert "standalone-pause-resume" in ref.features
    assert "standalone-pause-resume" not in v7.features
    assert {"checkpoint-evaluation", "weighted-evaluation-opponents", "native-ppo-source"} <= set(v7.features)
    assert {MODEL5_DEFAULT, "configs/test-server-startup-v2.toml", MODEL5_FIXED_UV_LOCK} <= set(v7.files)
    assert "ppo-training" in train.features
    assert "configs/training/ppo.toml" in train.files
    with pytest.raises(ContractError):
        inspect_preset(ROOT, "training", OLD_HPO)


def test_native_batched_evaluation_is_an_additive_successor_capability(model5_legacy_repo: Path) -> None:
    from tools.check_config_presets import inspect_preset

    repo = model5_legacy_repo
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


def test_native_saved_evaluation_audit_is_an_additive_v4_capability(model5_legacy_repo: Path) -> None:
    from tools.check_config_presets import inspect_preset

    repo = model5_legacy_repo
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

    first, second = _release(repo, "hpo", OLD_HPO), _release(repo, "hpo", MODEL5_DEFAULT, 2)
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



@pytest.fixture
def model5_entry_transition(model5_legacy_repo: Path) -> tuple[Path, dict[str, list[dict[str, Any]]]]:
    from tools.check_config_presets import check_catalog

    repo = model5_legacy_repo
    catalog = tomllib.loads((repo / CATALOG).read_text())
    lineage = [row for row in catalog["hpo"] if row["lineage"] == "mlp-convergence" and row["version"] <= 4]
    releases = {row["version"]: row for row in lineage}
    rows = {"hpo": lineage, "training": [_release(repo, "training", TRAIN)]}
    removal = repo / ADR
    removal.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / ADR, removal)

    archive, default = repo / V7_HPO, repo / MODEL5_DEFAULT
    approved_v5 = default.read_bytes()
    shutil.copyfile(archive, default)
    archive.unlink()
    releases[2]["entry"] = MODEL5_DEFAULT
    _write(repo, rows)
    check_catalog(repo)
    _git(repo, "add", "configs", "docs")
    _git(repo, "commit", "-qm", "publish pre-transition presets")
    _git(repo, "tag", "pre-transition")

    default.rename(archive)
    default.write_bytes(approved_v5)
    releases[2]["entry"] = V7_HPO
    lineage.append({**releases[4], "version": 5, "entry": MODEL5_DEFAULT})
    (repo / MODEL5_TRANSITION_ADR).write_text("# Decision\n\n- Status: Accepted\n")
    return repo, rows


def test_model5_transition_allows_only_the_approved_git_migration(
    model5_entry_transition: tuple[Path, dict[str, list[dict[str, Any]]]],
) -> None:
    from tools.check_config_presets import check_catalog

    repo, rows = model5_entry_transition
    _write(repo, rows)
    checked = check_catalog(repo, base_ref="pre-transition")
    assert checked.releases["hpo", "mlp-convergence", 2].entry == V7_HPO
    assert checked.releases["hpo", "mlp-convergence", 5].entry == MODEL5_DEFAULT

    _git(repo, "add", "configs", "docs")
    _git(repo, "commit", "-qm", "publish migrated entry")
    check_catalog(repo)
    for path in (V7_HPO, MODEL5_DEFAULT):
        target = repo / path
        original = target.read_bytes()
        target.write_bytes(original + b"\n# Rewrite a published pin\n")
        _write(repo, rows)
        with pytest.raises(ContractError, match="existing preset file pin"):
            check_catalog(repo)
        target.write_bytes(original)
    _write(repo, rows)
    check_catalog(repo)


@pytest.mark.parametrize("fault", [
    "archive-path", "archive-bytes", "v2-metadata", "v5-metadata", "v5-destination",
    "v5-effective-settings", "adr", "unrelated-release",
])
def test_model5_transition_does_not_waive_other_catalog_checks(
    model5_entry_transition: tuple[Path, dict[str, list[dict[str, Any]]]], fault: str,
) -> None:
    from tools.check_config_presets import check_catalog

    repo, rows = model5_entry_transition
    releases = {row["version"]: row for row in rows["hpo"]}
    if fault in {"archive-path", "v5-destination"}:
        row = releases[2 if fault == "archive-path" else 5]
        other = "configs/hpo/unapproved-entry.toml"
        (repo / row["entry"]).rename(repo / other)
        row["entry"] = other
    elif fault == "archive-bytes":
        with (repo / V7_HPO).open("a") as archive:
            archive.write("\n# Changed archive\n")
    elif fault in {"v2-metadata", "v5-metadata"}:
        releases[2 if fault == "v2-metadata" else 5]["support_files"] = []
    elif fault == "v5-effective-settings":
        default = repo / MODEL5_DEFAULT
        original = default.read_text()
        changed = original.replace("audit_workers = 8", "audit_workers = 7", 1)
        assert changed != original
        default.write_text(changed)
    elif fault == "adr":
        (repo / MODEL5_TRANSITION_ADR).write_text("# Decision\n\n- Status: Proposed\n")
    else:
        rows["training"][0]["lineage"] = "renamed"
    _write(repo, rows)
    expected = {"adr": "Accepted ADR", "v5-effective-settings": "v5 pin differs from the entry approved by ADR0113"}.get(
        fault, "existing preset release",
    )
    with pytest.raises(ContractError, match=expected):
        check_catalog(repo, base_ref="pre-transition")


def test_model5_fixed_entry_retires_the_old_launch_paths(model5_legacy_repo: Path) -> None:
    from tools.check_config_presets import check_catalog

    repo = model5_legacy_repo
    old_entry = (repo / V7_HPO).read_bytes()
    _git(repo, "add", "configs")
    _git(repo, "commit", "-qm", "publish prior Model5 presets")
    shutil.rmtree(repo / "configs")
    shutil.copytree(ROOT / "configs", repo / "configs", ignore=shutil.ignore_patterns(".*"))
    shutil.copytree(ROOT / "docs" / "adr", repo / "docs" / "adr")

    result = check_catalog(repo)
    active = [row for row in result.releases.values() if row.kind == "hpo" and row.lineage == "mlp-convergence"]
    assert {row.version: row.entry for row in active} == {
        1: OLD_HPO,
        6: MODEL5_DEFAULT,
        7: MODEL5_COMPACT_EAGER,
        8: "configs/hpo/model5-w8-grouped-v7-compact-eager-v8.toml",
        9: "configs/hpo/model5-w8-grouped-v7-compact-eager-v9.toml",
    }

    catalog = repo / CATALOG
    original = catalog.read_text()
    for name, message in ((MODEL5_DEFAULT, "pin differs from the fixed Model5 release"),
                          (TRAIN, "existing preset file pin")):
        path = repo / name
        published = path.read_bytes()
        edited = published + b"\n# Attempt to repin an edited preset\n"
        path.write_bytes(edited)
        catalog.write_text(original.replace(hashlib.sha256(published).hexdigest(), hashlib.sha256(edited).hexdigest()))
        with pytest.raises(ContractError, match=message):
            check_catalog(repo)
        path.write_bytes(published)
        catalog.write_text(original)

    (repo / V7_HPO).write_bytes(old_entry)
    with pytest.raises(ContractError, match="retired Model5"):
        check_catalog(repo)
    (repo / V7_HPO).unlink()

    adr = repo / MODEL5_RETIREMENT_ADR
    adr.write_text("# Decision\n\n- Status: Proposed\n")
    with pytest.raises(ContractError, match="Accepted ADR"):
        check_catalog(repo)


@pytest.mark.parametrize("fault", [None, "modified-v2", "partial-v2", "modified-fix", "partial-fix"])
def test_model5_uv_rename_requires_exact_historical_pin_pairs(tmp_path: Path, fault: str | None) -> None:
    from tools.check_config_presets import check_catalog

    revision = MODEL5_PRE_RETIREMENT if fault in {"modified-v2", "partial-v2"} else MODEL5_PRE_UV_RENAME
    repo = _archived_config_checkout(tmp_path, revision)
    if fault is not None:
        catalog = tomllib.loads((repo / CATALOG).read_text())
        directory = "model5-v7" if fault.endswith("-v2") else "model5-v7-attack-order"
        path = f"configs/uv/{directory}/uv.lock"
        if fault.startswith("modified-"):
            catalog["files"][path] = "0" * 64
        else:
            del catalog["files"][path]
        _write(repo, {kind: catalog[kind] for kind in ("hpo", "training")}, pins=catalog["files"])
    _git(repo, "add", "configs")
    _git(repo, "commit", "-qm", "publish prior Model5 uv projects")
    shutil.rmtree(repo / "configs")
    shutil.copytree(ROOT / "configs", repo / "configs", ignore=shutil.ignore_patterns(".*"))
    shutil.copytree(ROOT / "docs" / "adr", repo / "docs" / "adr")

    if fault is None:
        result = check_catalog(repo)
        release = result.releases["hpo", "mlp-convergence", 6]
        assert release.support_files == ("configs/uv/model5-v7/pyproject.toml", MODEL5_FIXED_UV_LOCK)
        assert "configs/uv/model5-v7-attack-order/uv.lock" not in result.files
    else:
        with pytest.raises(ContractError, match="unrecognized existing Model5 uv pin"):
            check_catalog(repo)


def test_model5_uv_rename_preserves_other_published_support_pins(model5_legacy_repo: Path) -> None:
    from tools.check_config_presets import check_catalog

    repo = model5_legacy_repo

    def attach_model5_lock() -> None:
        catalog = tomllib.loads((repo / CATALOG).read_text())
        release = next(row for row in catalog["training"] if row["entry"] == TRAIN)
        release.setdefault("support_files", []).append(MODEL5_FIXED_UV_LOCK)
        _write(repo, {kind: catalog[kind] for kind in ("hpo", "training")}, pins=catalog["files"])

    attach_model5_lock()
    _git(repo, "add", "configs")
    _git(repo, "commit", "-qm", "publish a training release with the original uv lock")
    shutil.rmtree(repo / "configs")
    shutil.copytree(ROOT / "configs", repo / "configs", ignore=shutil.ignore_patterns(".*"))
    shutil.copytree(ROOT / "docs" / "adr", repo / "docs" / "adr")
    attach_model5_lock()
    with pytest.raises(ContractError, match=rf"{TRAIN}:.*published support pin.*{MODEL5_FIXED_UV_LOCK}"):
        check_catalog(repo)

    _git(repo, "add", "configs", "docs")
    _git(repo, "commit", "-qm", "publish training with the stable Model5 uv lock")
    assert MODEL5_FIXED_UV_LOCK in check_catalog(repo).releases["training", "ppo", 1].support_files
