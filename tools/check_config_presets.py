"""Check versioned training presets using the existing configuration loaders."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from gf_cli.config import (
    ServerConfig,
    StagedGroupPackStorageConfig,
    load_config,
    require_storage_command,
)
from gf_cli.hpo_config import (
    HPODiagnosticStorageConfig,
    HPOExperimentConfig,
    load_hpo_config,
    materialize_hpo_run,
    require_grouped_hpo_profile,
)
from gf_common.card_instance import require_ungrouped_producer
from gf_common.domain import ContractError, Json, closed
from gf_common.hpo_checkpoint_evaluation import (
    checkpoint_evaluation_audit_workers,
    checkpoint_evaluation_opponent,
    checkpoint_native_evaluation,
)
from gf_common.rust_ppo_source import source_mode
from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT
from gf_models.structured_tree_config import ConfiguredTreeModelV3
from gf_training.hpo_config import effective_settings

CATALOG = Path("configs/preset-releases.toml")
ENTRY_DIRS = {"hpo": Path("configs/hpo"), "training": Path("configs/experiments")}
_SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_ADR = re.compile(r"\d{4}-[a-z0-9]+(?:-[a-z0-9]+)*\.md")
_ADR_STATUS = re.compile(
    r"\s*(?:[-*]\s+)?(?:Status|状態|状況)(?:\s*[:：—]\s*|\s+is\s+|\s*は\s*|\s+)(.*)",
    re.IGNORECASE,
)


_MODEL5_V2 = ("hpo", "mlp-convergence", 2)
_MODEL5_V3 = ("hpo", "mlp-convergence", 3)
_MODEL5_V4 = ("hpo", "mlp-convergence", 4)
_MODEL5_V5 = ("hpo", "mlp-convergence", 5)
_MODEL5_V6 = ("hpo", "mlp-convergence", 6)
_MODEL5_DEFAULT = "configs/hpo/model5-w8-grouped-v7.toml"
_MODEL5_ARCHIVE = "configs/hpo/model5-w8-grouped-v7-v2.toml"
_MODEL5_NATIVE_EVAL = "configs/hpo/model5-w8-grouped-v7-native-eval.toml"
_MODEL5_NATIVE_AUDIT = "configs/hpo/model5-w8-grouped-v7-native-audit.toml"
_MODEL5_ATTACK_ORDER = "configs/hpo/model5-w8-grouped-v7-attack-order.toml"
_MODEL5_V2_SHA = "9189ea16ccae689dcf9d5f15b871060ccd45e460340dd2efdc1b266097a7aaf0"
_MODEL5_V5_SHA = "ac1248f74d2e06d7b480f5a95b1117dc1ef9cb8be499da26ae10c67934404e3a"
_MODEL5_V6_SHA = "a6279784f3295b2224124fa0db7b12e2d8799946a721d98493beba6601cf8140"
_MODEL5_PRE_UV_RENAME_SHA = "3cf7dcea8f9ded0cd55466f62f2afaa05a51c6a73f315d9964d1c0e24a840524"
_MODEL5_FIXED_SHA = "bdc27023195b2ed23e07add1d2decc555426dcbfbd0eaa0c68867e74a26d1ae0"
_MODEL5_TRANSITION_ADR = "docs/adr/0113-model5-v7-default-entry-transition.md"
_MODEL5_RETIREMENT_ADR = "docs/adr/0117-model5-v7-canonical-fixed-preset.md"
_MODEL5_FIXED_SUPPORT = {
    "configs/uv/model5-v7/pyproject.toml": "a7570fa0df71604655a1af9ac46f41b55de409cbe5563b4f4c94d101f3f5be5f",
    "configs/uv/model5-v7/uv.lock": "ba4c38fb23d2c45193fa5c6e5a0bfe2801054c37f4e484dceeb191933a78843a",
}
_MODEL5_V2_SUPPORT = {
    "configs/uv/model5-v7/pyproject.toml": "372ec570692a2a0d180239616b9e2945bb92f6caf7486375676c16346e7b651b",
    "configs/uv/model5-v7/uv.lock": "f927d16513d9990fb82e7a079507d00148884472d602d13d6e44217113b5bd34",
}
_MODEL5_TRANSITIONAL_SUPPORT = {
    "configs/uv/model5-v7-attack-order/pyproject.toml": "824050a2ff4660790c55a3d5b79dde91dadb3fbee689e9eaf5147696db1cd747",
    "configs/uv/model5-v7-attack-order/uv.lock": "5bfc808d6bc32390f3d486bc88fabb5fa4a30eba68acf0f0d517fb54bd250b1a",
}
_MODEL5_RETIRING_RELEASES = {
    _MODEL5_V2: {_MODEL5_ARCHIVE, _MODEL5_DEFAULT},
    _MODEL5_V3: {_MODEL5_NATIVE_EVAL},
    _MODEL5_V4: {_MODEL5_NATIVE_AUDIT},
    _MODEL5_V5: {_MODEL5_DEFAULT},
}
_MODEL5_RETIRED_FILES = {
    _MODEL5_ARCHIVE, _MODEL5_NATIVE_EVAL, _MODEL5_NATIVE_AUDIT, _MODEL5_ATTACK_ORDER,
    "configs/experiments/hpo-rust-model5-w8-grouped-v7-native-eval-base.toml",
    "configs/experiments/hpo-rust-model5-w8-grouped-v7-native-audit-base.toml",
    *_MODEL5_TRANSITIONAL_SUPPORT,
} | {
    f"configs/uv/{project}/{name}"
    for project in ("model5-v7-native-eval", "model5-v7-native-audit")
    for name in ("pyproject.toml", "uv.lock")
}


@dataclass(frozen=True)
class PresetInspection:
    features: tuple[str, ...]
    files: dict[str, str]


@dataclass(frozen=True)
class Release:
    kind: str
    lineage: str
    version: int
    entry: str
    features: tuple[str, ...]
    support_files: tuple[str, ...]
    removed_features: dict[str, str]

    @property
    def key(self) -> tuple[str, str, int]:
        return self.kind, self.lineage, self.version


@dataclass(frozen=True)
class PresetCatalog:
    releases: dict[tuple[str, str, int], Release]
    files: dict[str, str]


def _relative_path(value: Any, directory: Path) -> Path:
    if type(value) is not str or not value:
        raise ContractError(f"expected a repository file path under {directory}")
    path = Path(value)
    if (not path.is_relative_to(directory) or path == directory or ".." in path.parts
            or path.as_posix() != value):
        raise ContractError(f"{value}: expected a normalized repository file path under {directory}")
    return path


def _file_path(root: Path, relative: Path) -> Path:
    path = root / relative
    if path.resolve() != path or not path.is_file():
        raise ContractError(f"{relative}: expected an existing regular repository file")
    return path


def _hpo_features(path: Path) -> tuple[set[str], tuple[Json, ...], ServerConfig]:
    loaded = load_hpo_config(path)
    config = loaded.config
    features = {"hpo-training"}
    checkpoint = config.checkpoint_evaluation
    if checkpoint is not None:
        features.add("checkpoint-evaluation")
        if isinstance(checkpoint_evaluation_opponent(checkpoint), dict):
            features.add("weighted-evaluation-opponents")
        if checkpoint_native_evaluation(checkpoint):
            features.add("native-batched-evaluation")
        if checkpoint_evaluation_audit_workers(checkpoint) is not None:
            features.add("native-saved-evaluation-audit")
    if isinstance(config.storage, HPODiagnosticStorageConfig):
        features.add("http-diagnostics")
    if isinstance(getattr(loaded.base.config, "storage", None), StagedGroupPackStorageConfig):
        features.add("staged-collection")
    standalone = config.schema_version == 4 or (config.schema_version == 5 and config.model_id == "mlp")
    if config.schema_version == 6:
        settings = effective_settings(config.model, config.training, {}, layout=CORRECTED_CARD_INSTANCE_LAYOUT)
        run = materialize_hpo_run(
            loaded, settings, learning_seed=config.learning_seeds[0],
            run_id="00000000-0000-4000-8000-000000000001",
        )
        assert isinstance(run.config, HPOExperimentConfig)
        if run.config.hpo_spec.get("training_opponents", {}).get("version") == "2":
            features.add("training-opponents-v2")
        if "prejoin_retirement_workspace_bytes" in run.config.hpo_spec["operating"]:
            features.add("prejoin-retirement-overlap")
        if source_mode(run.effective) is not None:
            features.add("native-ppo-source")
        try:
            require_grouped_hpo_profile(run.config, standalone=True)
        except ContractError:
            standalone = False  # The general profile has already passed materialization.
        else:
            standalone = True
    if standalone:
        features.add("standalone-pause-resume")
    return features, loaded.inputs, loaded.base.config.server


def _training_features(path: Path, data: Json) -> tuple[set[str], tuple[Json, ...], ServerConfig]:
    if "training" not in data and "training" not in data.get("references", {}):
        raise ContractError(f"{path}: ordinary training requires an explicit training recipe")
    loaded = load_config(path)
    config = loaded.config
    if config.run.split != "train" or config.training.algorithm == "none":
        raise ContractError(f"{path}: ordinary training requires a training recipe and train split")
    if hasattr(config.run, "player_runtime"):
        from gf_cli.rust_player_entry import startup_preview

        require_ungrouped_producer(config.actions)
        startup_preview(loaded)
    else:
        command = "fit-game-tree" if isinstance(config.model, ConfiguredTreeModelV3) else "train"
        require_storage_command(config, command)
    features = {f"{config.training.algorithm.replace('_', '-')}-training"}
    if isinstance(getattr(config, "storage", None), StagedGroupPackStorageConfig):
        features.add("staged-collection")
    if source_mode(loaded.effective) is not None:
        features.add("native-ppo-source")
    return features, loaded.inputs, config.server


def _config_path(root: Path, path: Path) -> Path:
    if not path.is_relative_to(root):
        raise ContractError(f"external configuration input {path}")
    return _relative_path(path.relative_to(root).as_posix(), Path("configs"))


def _literal_input(root: Path, config: Path, reference: str) -> Path:
    # Loaders resolve symlinks. A release must also pin the literal reference path.
    spelling = config.parent / reference
    absolute = Path(os.path.abspath(spelling))
    pinned = _file_path(root, _config_path(root, absolute))
    if spelling.resolve() != pinned:
        raise ContractError(f"{reference}: loader and pinned configuration paths differ")
    return pinned


def inspect_preset(
    root: Path, kind: str, entry: str, support_files: tuple[str, ...] | list[str] = (),
) -> PresetInspection:
    """Return statically verified capabilities and the release's repository inputs."""
    root = root.resolve()
    if kind not in ENTRY_DIRS:
        raise ContractError(f"unknown preset kind: {kind}")
    relative = _relative_path(entry, ENTRY_DIRS[kind])
    if relative.suffix != ".toml":
        raise ContractError(f"{entry}: preset entry must be a TOML file")
    path = _file_path(root, relative)
    try:
        data = tomllib.loads(path.read_text())
        if kind == "hpo":
            features, inputs, server = _hpo_features(path)
            path = _literal_input(root, path, data["base_experiment"])
            data = tomllib.loads(path.read_text())
        else:
            features, inputs, server = _training_features(path, data)
        for reference in data.get("references", {}).values():
            _literal_input(root, path, reference)
        server_reference = data.get("server", {}).get("config", type(server)().config)
        server_path = _literal_input(root, path, server_reference)
        if server_path != Path(server.config):
            raise ContractError(f"{server_reference}: loader and pinned TestServer configuration paths differ")
    except (OSError, ValueError) as error:
        raise ContractError(f"{entry}: {error}") from error

    files = {_config_path(root, Path(row["path"])).as_posix(): row["sha256"] for row in inputs}
    supplemental = [_relative_path(value, Path("configs")) for value in support_files]
    supplemental.append(_config_path(root, server_path))
    for dependency in supplemental:
        key = dependency.as_posix()
        if key not in files:
            files[key] = hashlib.sha256(_file_path(root, dependency).read_bytes()).hexdigest()
    return PresetInspection(tuple(sorted(features)), files)


def _unique_strings(value: Any, field: str) -> tuple[str, ...]:
    if (type(value) is not list or any(type(item) is not str or not item for item in value)
            or len(value) != len(set(value))):
        raise ContractError(f"{field}: expected an array of unique nonempty strings")
    return tuple(sorted(value))


def _parse_catalog(content: bytes) -> PresetCatalog:
    data = closed(tomllib.loads(content.decode()), {"schema_version", "files"}, set(ENTRY_DIRS))
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ContractError("unsupported preset catalog schema_version")
    if type(data["files"]) is not dict:
        raise ContractError("preset catalog requires a files table")
    files = data["files"]
    for path, sha in files.items():
        _relative_path(path, Path("configs"))
        if type(sha) is not str or _SHA256.fullmatch(sha) is None:
            raise ContractError(f"{path}: expected a SHA-256 pin")
    releases: dict[tuple[str, str, int], Release] = {}
    entries: set[str] = set()
    for kind, directory in ENTRY_DIRS.items():
        rows = data.get(kind, [])
        if type(rows) is not list:
            raise ContractError(f"{kind}: expected an array of release tables")
        for raw in rows:
            row = closed(raw, {"lineage", "version", "entry", "features"}, {"support_files", "removed_features"})
            lineage, version = row["lineage"], row["version"]
            if type(lineage) is not str or _SLUG.fullmatch(lineage) is None:
                raise ContractError(f"{kind}: expected a lowercase lineage slug")
            if type(version) is not int or version < 1:
                raise ContractError(f"{kind}/{lineage}: expected a positive integer version")
            entry = _relative_path(row["entry"], directory).as_posix()
            if entry in entries:
                raise ContractError(f"{entry}: duplicate preset entry")
            features = _unique_strings(row["features"], "features")
            if any(_SLUG.fullmatch(feature) is None for feature in features):
                raise ContractError(f"{entry}: expected feature slugs")
            support = _unique_strings(row.get("support_files", []), "support_files")
            for path in support:
                _relative_path(path, Path("configs"))
            removed = row.get("removed_features", {})
            if type(removed) is not dict:
                raise ContractError(f"{entry}: removed_features must map feature names to ADRs")
            for feature, target in removed.items():
                adr = _relative_path(target, Path("docs/adr"))
                if _SLUG.fullmatch(feature) is None or adr.parent != Path("docs/adr") or _ADR.fullmatch(adr.name) is None:
                    raise ContractError(f"{entry}: removed_features requires a feature slug and an ADR file")
            release = Release(kind, lineage, version, entry, features, support, removed)
            if release.key in releases:
                raise ContractError(f"{entry}: duplicate release version")
            releases[release.key] = release
            entries.add(entry)
    return PresetCatalog(releases, files)


def _git(root: Path, *args: str) -> bytes:
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, check=False)
    if result.returncode:
        raise ContractError(f"preset catalog Git check failed: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def _base_catalog(root: Path, base_ref: str) -> PresetCatalog:
    try:
        commit = _git(root, "rev-parse", "--verify", "--end-of-options", f"{base_ref}^{{commit}}").decode().strip()
    except ContractError as error:
        raise ContractError(f"invalid preset catalog base ref {base_ref!r}: {error}") from error
    if not _git(root, "ls-tree", commit, "--", CATALOG.as_posix()):
        if _git(root, "log", "-1", "--format=%H", commit, "--", CATALOG.as_posix()):
            raise ContractError("existing preset catalog was removed at the base ref")
        return PresetCatalog({}, {})
    return _parse_catalog(_git(root, "show", f"{commit}:{CATALOG.as_posix()}"))


def _check_adr(root: Path, relative: str, *, historical: bool, change: str = "feature removal") -> None:
    content = _file_path(root, Path(relative)).read_text()
    statuses = []
    for line in content.splitlines()[1:]:
        if line.startswith("#"):
            break
        status = _ADR_STATUS.match(line)
        if status is not None:
            statuses.append(status[1])
    allowed = r"(?:Accepted|Superseded)\b" if historical else r"Accepted\b"
    if len(statuses) == 1 and re.match(allowed, statuses[0], re.IGNORECASE):
        return
    raise ContractError(f"{relative}: {change} requires an Accepted ADR")


def _model5_transition_base(root: Path, base: PresetCatalog, catalog: PresetCatalog) -> PresetCatalog:
    """Apply the one entry relocation authorized by ADR0113 to the expected base."""
    original, predecessor = base.releases.get(_MODEL5_V2), base.releases.get(_MODEL5_V4)
    if (original is None or original.entry != _MODEL5_DEFAULT
            or base.files.get(_MODEL5_DEFAULT) != _MODEL5_V2_SHA
            or _MODEL5_ARCHIVE in base.files or _MODEL5_V5 in base.releases
            or predecessor is None or predecessor.entry != _MODEL5_NATIVE_AUDIT):
        return base
    archived = replace(original, entry=_MODEL5_ARCHIVE)
    replacement = replace(predecessor, version=5, entry=_MODEL5_DEFAULT)
    if (catalog.releases.get(_MODEL5_V2) != archived or catalog.releases.get(_MODEL5_V5) != replacement
            or catalog.files.get(_MODEL5_ARCHIVE) != _MODEL5_V2_SHA):
        return base
    if catalog.files.get(_MODEL5_DEFAULT) != _MODEL5_V5_SHA:
        raise ContractError(f"{_MODEL5_DEFAULT}: v5 pin differs from the entry approved by ADR0113")
    archive = _file_path(root, Path(_MODEL5_ARCHIVE))
    if hashlib.sha256(archive.read_bytes()).hexdigest() != _MODEL5_V2_SHA:
        raise ContractError(f"{_MODEL5_ARCHIVE}: relocated preset bytes differ from the original v2 pin")
    _check_adr(root, _MODEL5_TRANSITION_ADR, historical=False, change="Model5 default entry transition")
    files = base.files.copy()
    files[_MODEL5_ARCHIVE] = files.pop(_MODEL5_DEFAULT)
    return PresetCatalog(base.releases | {_MODEL5_V2: archived}, files)


def _model5_retirement_base(root: Path, base: PresetCatalog, catalog: PresetCatalog) -> PresetCatalog | None:
    """Project only the historical releases and files retired by ADR0117."""
    fixed = catalog.releases.get(_MODEL5_V6)
    if fixed is None or fixed.entry != _MODEL5_DEFAULT:
        return None
    previous = base.releases.get(_MODEL5_V6)
    _check_adr(root, _MODEL5_RETIREMENT_ADR, historical=previous == fixed, change="Model5 preset retirement")
    if fixed.removed_features != {"standalone-pause-resume": "docs/adr/0105-grouped-v7-checkpoint-evaluation.md"}:
        raise ContractError(f"{fixed.entry}: retain the approved Model5 feature removal")
    if set(fixed.support_files) != set(_MODEL5_FIXED_SUPPORT):
        raise ContractError(f"{fixed.entry}: use the approved Model5 uv project")
    fixed_pins = {_MODEL5_DEFAULT: _MODEL5_FIXED_SHA, **_MODEL5_FIXED_SUPPORT}
    for path, sha in fixed_pins.items():
        if catalog.files.get(path) != sha:
            raise ContractError(f"{path}: pin differs from the fixed Model5 release approved by ADR0117")

    transitional = replace(fixed, support_files=tuple(sorted(_MODEL5_TRANSITIONAL_SUPPORT)))
    early_v6 = replace(transitional, entry=_MODEL5_ATTACK_ORDER, removed_features={})
    base_uv = dict(_MODEL5_V2_SUPPORT) if _MODEL5_V2 in base.releases else {}
    approved_base_pins: tuple[str | None, ...]
    if previous is None:
        approved_base_pins = (None, _MODEL5_V2_SHA, _MODEL5_V5_SHA)
    elif previous == fixed:
        approved_base_pins = (_MODEL5_FIXED_SHA,)
        base_uv.update(_MODEL5_FIXED_SUPPORT)
    elif previous == transitional:
        approved_base_pins = (_MODEL5_PRE_UV_RENAME_SHA,)
        base_uv.update(_MODEL5_TRANSITIONAL_SUPPORT)
    elif previous == early_v6 and base.files.get(_MODEL5_ATTACK_ORDER) == _MODEL5_V6_SHA:
        approved_base_pins = (_MODEL5_V5_SHA,)
        base_uv.update(_MODEL5_TRANSITIONAL_SUPPORT)
    else:
        raise ContractError(f"{fixed.entry}: cannot replace an unrecognized existing Model5 release")
    if base.files.get(_MODEL5_DEFAULT) not in approved_base_pins:
        raise ContractError(f"{fixed.entry}: cannot replace an unrecognized existing preset file pin")
    for path in sorted(_MODEL5_FIXED_SUPPORT.keys() | _MODEL5_TRANSITIONAL_SUPPORT.keys()):
        if base.files.get(path) != base_uv.get(path):
            raise ContractError(f"{path}: cannot replace an unrecognized existing Model5 uv pin")

    replaced_pins = {path for path in fixed_pins.keys() & base.files.keys() if fixed_pins[path] != base.files[path]}
    for key, release in base.releases.items():
        if key == _MODEL5_V6 or key in _MODEL5_RETIRING_RELEASES:
            continue
        for path in release.support_files:
            if path in replaced_pins:
                raise ContractError(f"{release.entry}: Model5 migration cannot replace published support pin {path}")

    for key, entries in _MODEL5_RETIRING_RELEASES.items():
        prior = base.releases.get(key)
        if prior is not None and prior.entry not in entries:
            raise ContractError(f"{prior.entry}: cannot retire an unrecognized existing Model5 release")
        if key in catalog.releases:
            raise ContractError(f"{catalog.releases[key].entry}: retired Model5 presets must stay in Git history")
    for path in sorted(_MODEL5_RETIRED_FILES):
        if (root / path).exists() or (root / path).is_symlink():
            raise ContractError(f"{path}: retired Model5 files must stay in Git history")
    return PresetCatalog(
        {key: release for key, release in base.releases.items() if key not in _MODEL5_RETIRING_RELEASES}
        | {_MODEL5_V6: fixed},
        {path: sha for path, sha in base.files.items() if path not in _MODEL5_RETIRED_FILES}
        | fixed_pins,
    )


def check_catalog(root: Path, *, base_ref: str = "HEAD") -> PresetCatalog:
    """Verify immutable releases and report the checked catalog."""
    root = root.resolve()
    catalog = _parse_catalog(_file_path(root, CATALOG).read_bytes())
    base = _base_catalog(root, base_ref)
    retirement = _model5_retirement_base(root, base, catalog)
    expected = retirement if retirement is not None else _model5_transition_base(root, base, catalog)
    for key, release in expected.releases.items():
        if catalog.releases.get(key) != release:
            raise ContractError(f"{release.entry}: existing preset release may not change or disappear")
    for path, sha in expected.files.items():
        if catalog.files.get(path) != sha:
            raise ContractError(f"{path}: existing preset file pin may not change or disappear")

    seen: set[str] = set()
    for release in catalog.releases.values():
        previous_version = 1 if retirement is not None and release.key == _MODEL5_V6 else release.version - 1
        prev = catalog.releases.get((release.kind, release.lineage, previous_version))
        if release.version != 1 and prev is None:
            raise ContractError(f"{release.entry}: versions must be consecutive beginning with 1")
        removed = set(prev.features if prev else ()) - set(release.features)
        if removed != set(release.removed_features):
            raise ContractError(f"{release.entry}: removed_features must exactly cover {sorted(removed)}")
        for adr in release.removed_features.values():
            _check_adr(root, adr, historical=release.key in base.releases)
        inspected = inspect_preset(root, release.kind, release.entry, release.support_files)
        if (retirement is None and expected is not base and release.key != _MODEL5_V5
                and _MODEL5_DEFAULT in inspected.files):
            raise ContractError(f"{release.entry}: transitioned Model5 entry is reserved for v5")
        if inspected.features != release.features:
            raise ContractError(f"{release.entry}: features must match actual capabilities {list(inspected.features)}")
        for path, sha in inspected.files.items():
            if catalog.files.get(path) != sha:
                raise ContractError(f"{release.entry}: missing or changed input pin for {path}")
        seen.update(inspected.files)
    if extras := set(catalog.files) - seen:
        raise ContractError(f"unused preset file pins: {sorted(extras)}")
    return catalog


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-ref", default="HEAD", help="Git revision for the immutable release comparison")
    args = parser.parse_args()
    try:
        catalog = check_catalog(Path(__file__).resolve().parents[1], base_ref=args.base_ref)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    hpo = sum(release.kind == "hpo" for release in catalog.releases.values())
    print(f"Verified {hpo} HPO and {len(catalog.releases) - hpo} training releases, {len(catalog.files)} pinned files")


if __name__ == "__main__":
    main()
