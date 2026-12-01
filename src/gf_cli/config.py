"""Closed TOML config, fieldwise precedence, origin-relative paths and provenance."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tomllib
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from gf_common.action_contract import engineering_contract, parse_action_contract
from gf_common.card_instance import (
    CARD_INSTANCE_SIMULATOR_REVISION,
    CORRECTED_SIMULATOR_REVISION,
    SHARED_TESTSERVER_REVISION,
    ActionConfigV3,
    action_config_v3,
    card_instance_contract,
    is_corrected_contract,
    is_shared_contract,
    parse_card_instance_contract,
)
from gf_common.domain import (
    SIMULATOR_REVISION,
    ActionConfig,
    ContractError,
    Json,
    canonical,
    clone,
    closed,
    digest,
    integer,
)
from gf_common.preprocessing import PreparationConfig, preparation_config
from gf_common.rust_player import player_runtime, require_legacy_player_entry, validate_player_model
from gf_common.structured import ActionConfigV2, action_config_v2
from gf_common.structured_layout import layout_for_contract
from gf_models.config import (
    GRUModelConfig,
    MLPModelConfig,
    ModelConfig,
    PPOTrainingConfig,
    RustPPOTrainingConfig,
    SequencePPOTrainingConfig,
    TrainingConfig,
    TransformerModelConfig,
    model_config,
    ppo_update_config,
    training_config,
    validate_capacity,
)
from gf_models.refresh_heuristic_config import RefreshHeuristicConfig
from gf_models.structured_binding import (
    ConfiguredNeuralModelV2,
    ConfiguredNeuralModelV3,
    ConfiguredNeuralModelV4,
    model_defaults_v2,
    model_defaults_v3,
)
from gf_models.structured_tree_config import ConfiguredTreeModelV2, ConfiguredTreeModelV3


@dataclass(frozen=True)
class RunConfig:
    name: str = "baseline"
    split: str = "validation"
    output_dir: str = "runs"
    seeds: tuple[str, ...] = ("00000000-0000-0000-0000-000000000001",)
    sampling_seeds: tuple[int, ...] = (0, 1, 2)
    pairs_per_seed: int = 1
    concurrency: int = 2
    wall_seconds: float = 7200
    admission_seconds: float = 5400
    execution_seconds: float = 7140
    finalization_seconds: float = 60
    report_reserve_seconds: float = 1
    max_decisions: int = 20000


@dataclass(frozen=True)
class RunConfigV2(RunConfig):
    global_cuda_budget_bytes: int = 12884901888
    max_participant_workers: int = 4


@dataclass(frozen=True)
class SharedRunConfigV2(RunConfigV2):
    inference_service: Json = field(default_factory=dict)


@dataclass(frozen=True)
class RustPlayerRunConfigV2(RunConfigV2):
    player_runtime: Json = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class RustPlayerPublicRunConfigV2(RustPlayerRunConfigV2):
    post_host_seconds: float


@dataclass(frozen=True, kw_only=True)
class RustPlayerPublicHpoRunConfigV2(RunConfigV2):
    post_host_seconds: float


@dataclass(frozen=True, kw_only=True)
class _RustPPODataRun:
    ppo_source: Json


@dataclass(frozen=True)
class RustPPODataRun(_RustPPODataRun, RustPlayerRunConfigV2):
    pass


@dataclass(frozen=True)
class RustPPODataPublicRun(_RustPPODataRun, RustPlayerPublicRunConfigV2):
    pass


@dataclass(frozen=True)
class RustPPODataHpoRun(_RustPPODataRun, RunConfigV2):
    pass


@dataclass(frozen=True)
class RustPPODataPublicHpoRun(_RustPPODataRun, RustPlayerPublicHpoRunConfigV2):
    pass


@dataclass(frozen=True)
class ServerConfig:
    binary: str = "../GodFieldSimurator/target/debug/gf-test-server"
    config: str = "configs/test-server.toml"
    external_url: str | None = None
    simulator_revision: str = SIMULATOR_REVISION
    source_dir: str | None = None
    fixed_seed_experiment: bool = False
    expected_fingerprint: str | None = None
    startup_seconds: float = 15
    request_seconds: float = 10
    worker_seconds: float = 10
    shutdown_seconds: float = 30
    cleanup_reserve_seconds: float = 2
    transport_retries: int = 2


@dataclass(frozen=True)
class ServerConfigV2(ServerConfig):
    simulator_revision: str = CARD_INSTANCE_SIMULATOR_REVISION
    gameplay_api: str = "v2"


@dataclass(frozen=True)
class CorrectedServerConfigV2(ServerConfigV2):
    binary: str = "../GodFieldSimurator/target/release/gf-test-server"
    simulator_revision: str = CORRECTED_SIMULATOR_REVISION


@dataclass(frozen=True)
class SharedTestServerConfig(CorrectedServerConfigV2):
    simulator_revision: str = SHARED_TESTSERVER_REVISION
    shared_max_active_games: int = 512
    shared_tokio_workers: int = 1


_SHARED_TESTSERVER_KEYS = {"shared_max_active_games", "shared_tokio_workers"}


def _card_server_type(values: Json, *, corrected: bool) -> type[ServerConfigV2]:
    if values.keys() & _SHARED_TESTSERVER_KEYS:
        return SharedTestServerConfig
    return CorrectedServerConfigV2 if corrected else ServerConfigV2


@dataclass(frozen=True)
class EvaluationConfig:
    bootstrap_samples: int = 2000
    bootstrap_seed: int = 0


@dataclass(frozen=True)
class ExperimentConfig:
    schema_version: int = 1
    kind: str = "experiment"
    run: RunConfig | RunConfigV2 = field(default_factory=RunConfig)
    server: ServerConfig | ServerConfigV2 = field(default_factory=ServerConfig)
    actions: ActionConfig | ActionConfigV2 | ActionConfigV3 = field(default_factory=ActionConfig)
    model: RefreshHeuristicConfig | ModelConfig | MLPModelConfig | GRUModelConfig | TransformerModelConfig | ConfiguredNeuralModelV2 | ConfiguredNeuralModelV3 | ConfiguredNeuralModelV4 | ConfiguredTreeModelV2 | ConfiguredTreeModelV3 = field(default_factory=ModelConfig)
    opponent: RefreshHeuristicConfig | ModelConfig | MLPModelConfig | GRUModelConfig | TransformerModelConfig | ConfiguredNeuralModelV2 | ConfiguredNeuralModelV3 | ConfiguredTreeModelV2 | ConfiguredTreeModelV3 = field(default_factory=ModelConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    training: TrainingConfig | PPOTrainingConfig = field(default_factory=TrainingConfig)
    preprocessing: PreparationConfig = field(default_factory=PreparationConfig)


@dataclass(frozen=True)
class GroupPackStorageConfig:
    format: str = "sqlite-group-pack-v1"
    db_root: str = "/mnt/d/godfield"
    ram_root: str = "/dev/shm/godfieldbots"
    budget_mib: int = 2048
    queue_mib: int = 512
    max_pack_mib: int = 256

    def __post_init__(self) -> None:
        if self.format != "sqlite-group-pack-v1":
            raise ContractError("unsupported storage format")
        for root in (self.db_root, self.ram_root):
            if type(root) is not str or not root or not Path(root).is_absolute():
                raise ContractError("storage roots must be absolute after origin resolution")
        for size in (self.budget_mib, self.queue_mib, self.max_pack_mib):
            integer(size, 1)
        settings = self.settings()
        if settings.max_pack_bytes > settings.budget_bytes - 128 * 1024**2:
            raise ContractError("impossible storage Pack budget")

    def settings(self) -> Any:
        from gf_common.group_pack import MIB, StorageSettings
        return StorageSettings(Path(self.db_root), Path(self.ram_root),
            self.budget_mib * MIB, self.queue_mib * MIB, self.max_pack_mib * MIB)


@dataclass(frozen=True, kw_only=True)
class StagedGroupPackStorageConfig(GroupPackStorageConfig):
    collection_work_root: str

    def __post_init__(self) -> None:
        super().__post_init__()
        value = self.collection_work_root
        if type(value) is not str or '\x00' in value or value.startswith('//'):
            raise ContractError("collection_work_root requires an absolute normalized path")
        path = Path(value)
        if not path.is_absolute() or '..' in path.parts or str(path) != value:
            raise ContractError("collection_work_root requires an absolute normalized path")


def group_pack_storage(values: Json) -> GroupPackStorageConfig:
    cls = StagedGroupPackStorageConfig if "collection_work_root" in values else GroupPackStorageConfig
    return cls(**values)


@dataclass(frozen=True)
class GroupPackExperimentConfig(ExperimentConfig):
    storage: GroupPackStorageConfig = field(default_factory=GroupPackStorageConfig)


@dataclass(frozen=True, kw_only=True)
class RefreshOpponentsExperimentConfig(ExperimentConfig):
    training_opponents: Json


@dataclass(frozen=True, kw_only=True)
class PackedRefreshOpponentsExperimentConfig(GroupPackExperimentConfig):
    training_opponents: Json


def _require_hpo_model4_storage(config: ExperimentConfig, command: str, *, standalone: bool) -> None:
    from gf_cli.hpo_config import HPOExperimentConfig
    if (type(config) is not HPOExperimentConfig or type(config.model) is not ConfiguredNeuralModelV4
            or command not in ('collect', 'evaluate') or standalone):
        raise ContractError('HPO Model4 storage requires its concrete owned collector')
    if config.run.split != ('validation' if command == 'evaluate' else 'train'):
        raise ContractError('HPO collector role differs from its exact runtime split')


def require_storage_command(config: ExperimentConfig, command: str, *, standalone: bool = True) -> None:
    if (command != 'validate' and isinstance(config, GroupPackExperimentConfig)
            and isinstance(config.storage, StagedGroupPackStorageConfig)):
        from gf_common.card_instance import require_ungrouped_producer

        require_ungrouped_producer(config.actions)
        raise ContractError('collection_work_root requires supervised native PPO training')
    if command != 'validate':
        require_legacy_player_entry(config)
    if getattr(getattr(config,'run',None),'inference_service',None) is not None and command not in ('train','validate') and not (command=='collect' and not standalone):
        raise ContractError('shared serving currently requires owned ordinary PPO training')
    if type(getattr(config, 'model', None)) is ConfiguredNeuralModelV4:
        _require_hpo_model4_storage(config, command, standalone=standalone)
        return
    if not isinstance(config, GroupPackExperimentConfig):
        return
    if command == "validate":
        return
    if command in ('train', 'train-formal', 'validate-formal-policy') or command == 'collect' and not standalone:
        if (type(config.actions) is not ActionConfigV3 or type(config.model) is not ConfiguredNeuralModelV3
                or config.preprocessing.backend not in ('python', 'rust') or config.preprocessing.reader != 'participant-structured-v2'
                or type(config.training) is not PPOTrainingConfig
                or config.run.split not in (('train', 'validation') if command == 'validate-formal-policy' else ('train',))
                or type(config.opponent) is ConfiguredTreeModelV3):
            raise ContractError('group Pack storage PPO requires ordinary corrected PPO')
        if config.preprocessing.backend == 'rust':
            from gf_training.native_backend import group_pack_reader_settings
            group_pack_reader_settings(config.preprocessing)
            if command in ('train-formal', 'validate-formal-policy'):
                from gf_training.card_instance_formal import require_native_formal_controls
                from gf_training.native_backend import load_native
                require_native_formal_controls(load_native(), packed=True)
        return
    if command in ('game-dataset', 'fit-game-tree'):
        if (type(config.actions) is not ActionConfigV3 or type(config.model) is not ConfiguredTreeModelV3
                or type(config.training) is not TrainingConfig or config.preprocessing.backend not in ('python', 'rust')
                or config.preprocessing.reader != 'participant-structured-v2'):
            raise ContractError('packed storage Dataset/Tree commands require checked corrected Tree3 configuration')
        return
    if not standalone or command not in ("smoke", "collect", "evaluate"):
        raise ContractError("group Pack storage is not integrated for this command yet")


@dataclass(frozen=True)
class LoadedConfig:
    config: ExperimentConfig
    effective: Json
    sha256: str
    inputs: tuple[Json, ...]


def _merge(base: Json, override: Json) -> Json:
    try:
        result = clone(base)
        for key, value in override.items():
            result[key] = _merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else clone(value)
        return result
    except ContractError:
        raise
    except (TypeError, ValueError) as exc:
        raise ContractError("configuration contains invalid/nonfinite values") from exc


_TABLES: dict[str, type[Any]] = {"run": RunConfig, "server": ServerConfig, "actions": ActionConfig,
                               "model": ModelConfig, "opponent": ModelConfig, "evaluation": EvaluationConfig, "training": TrainingConfig, "preprocessing": PreparationConfig}
_PATHS = {("run", "output_dir"), ("server", "binary"), ("server", "config"), ("server", "source_dir"), ("model", "checkpoint"), ("opponent", "checkpoint"), ("training", "pilot_run"), ("training", "dataset_manifest")}


def _validate_table(name: str, values: Json, *, context: Json | None = None) -> None:
    context = {} if context is None else context
    values = _merge(context.get(name, {}), values)
    def check(values: Json, defaults: Json) -> None:
        closed(values, set(), set(defaults))
        for key, value in values.items():
            default = defaults[key]
            if name == "run" and key == "player_runtime":
                continue  # The closed declaration has its own zero-wait semantics.
            elif name == 'run' and key == 'ppo_source':
                from gf_common.rust_ppo_source import validate_source_mode
                validate_source_mode(value)
            elif name == "training" and key == "ppo_update":
                ppo_update_config(value)
            elif isinstance(default, dict):
                check(value, default)
            elif default is None:
                if value is not None:
                    if name == "training" and key == "accepted_decision_target":
                        integer(value, 1)
                    elif name in ("model", "opponent") and key == "cuda_visible_devices" and type(value) is str:
                        pass
                    elif not isinstance(value, str) or not value:
                        raise ContractError(f"{name}.{key}: expected nonempty string")
            elif type(default) is bool:
                if type(value) is not bool:
                    raise ContractError(f"{name}.{key}: expected bool")
            elif isinstance(default, tuple):
                if not isinstance(value, (tuple, list)) or not value and key not in ("train_runs", "validation_runs"):
                    raise ContractError(f"{name}.{key}: array required")
                item_type = type(default[0]) if default else str
                if any(type(item) is not item_type for item in value):
                    raise ContractError(f"{name}.{key}: invalid array element")
            elif name in ("model", "opponent") and values.get("model_id") == "heuristic_refresh" and key == "attack_threshold":
                if type(value) is not int or value <= 0:
                    raise ContractError("refresh attack threshold must be a positive integer")
            elif type(default) is int and not key.endswith("seconds"):
                integer(value, 0)
            elif isinstance(default, (int, float)):
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or value == 0 and key != "max_overshoot":
                    raise ContractError(f"{name}.{key}: positive finite number required")
            elif type(value) is not str or not value:
                raise ContractError(f"{name}.{key}: nonempty string required")
    cls = TransformerModelConfig if name in ("model", "opponent") and values.get("model_id") == "transformer" else GRUModelConfig if name in ("model", "opponent") and values.get("model_id") == "gru" else SequencePPOTrainingConfig if name == "training" and "sequence_length" in values else MLPModelConfig if name in ("model", "opponent") and values.get("model_id") == "mlp" else PPOTrainingConfig if name == "training" and values.get("algorithm") == "ppo" else _TABLES[name]
    # Partial model presets may specify closed structural keys before dispatch.
    defaults = asdict(cls())
    timed_native_run = False
    structured_model = name in ("model", "opponent") and values.get("version") in ("2", "3")
    if name in ("model", "opponent") and values.get("model_id") == "heuristic_refresh":
        defaults = asdict(RefreshHeuristicConfig())
    elif structured_model:
        if values.get("version") == "3":
            defaults = asdict(ConfiguredTreeModelV3() if values.get("model_id") == "lightgbm"
                              else model_defaults_v3(values.get("model_id", "mlp")))
        else:
            defaults = asdict(ConfiguredTreeModelV2() if values.get("model_id") == "lightgbm" else model_defaults_v2(values.get("model_id", "mlp")))
    elif name == "actions" and values.get("version") == "2":
        defaults = asdict(ActionConfigV2(action_contract=engineering_contract()))
    elif name == "actions" and values.get("version") == "3":
        defaults = asdict(ActionConfigV3(action_contract=card_instance_contract()))
    elif name == "server" and values.get("gameplay_api") in ("v2", "v3"):
        defaults = asdict(_card_server_type(
            values, corrected=values.get("simulator_revision") == CORRECTED_SIMULATOR_REVISION)())
    elif name == "run" and context.get("actions", {}).get("version") in ("2", "3"):
        defaults = asdict(RunConfigV2())
        if "player_runtime" in values:
            if "inference_service" in values:
                raise ContractError("run.inference_service and run.player_runtime are mutually exclusive")
            defaults["player_runtime"] = player_runtime(values["player_runtime"],game_concurrency=values.get("concurrency",2))
        if 'post_host_seconds' in values and ('player_runtime' in values
                or context.get('hpo_spec', {}).get('schema_version') == 6):
            timed_native_run = True
        if "inference_service" in values:
            from gf_common.shared_inference import shared_runtime
            defaults["inference_service"] = shared_runtime(values["inference_service"],game_concurrency=values.get("concurrency",2))
        if 'ppo_source' in values and ('player_runtime' in values
                or context.get('hpo_spec', {}).get('schema_version') == 6):
            defaults['ppo_source'] = {}
    if name in ("model", "opponent") and "model_id" not in values and not structured_model:
        defaults["inference"] = asdict(MLPModelConfig().inference)
        defaults["network"].update(asdict(MLPModelConfig().network))
        defaults["network"].update(asdict(GRUModelConfig().network))
        defaults["network"].update(asdict(TransformerModelConfig().network))
        defaults["inference"].update(asdict(GRUModelConfig().inference))
    if name == "training" and "algorithm" not in values:
        defaults.update(asdict(SequencePPOTrainingConfig()))
    if name == "training" and "ppo_update" in values:
        defaults["ppo_update"] = {}
    check({key: value for key, value in values.items() if key != 'post_host_seconds'}
        if timed_native_run else values, defaults)
    if timed_native_run:
        _validate_post_host(asdict(RunConfigV2()) | values)


def load_config(path: str | Path, overrides: Json | None = None) -> LoadedConfig:
    inputs: list[Json] = []
    stack: set[Path] = set()

    def read(source: Path, expected_kind: str | None = None) -> Json:
        source = source.resolve()
        if source in stack:
            raise ContractError("configuration reference cycle")
        stack.add(source)
        raw_bytes = source.read_bytes()
        data = tomllib.loads(raw_bytes.decode())
        closed(data, {"schema_version", "kind"}, set(_TABLES) | {"references", "training", "storage", "training_opponents"})
        if type(data["schema_version"]) is not int or data["schema_version"] != 1:
            raise ContractError("unsupported config schema_version")
        if data["kind"] not in ("experiment", "actions", "model", "training", "preprocessing") or expected_kind is not None and data["kind"] != expected_kind:
            raise ContractError("unsupported/mismatched preset kind")
        if data["kind"] == "preprocessing" and "preprocessing" not in data:
            raise ContractError("preprocessing preset requires its settings table")
        allowed = set(_TABLES) | {"storage", "training_opponents"} if data["kind"] == "experiment" else {data["kind"]} | ({"training"} if data["kind"] == "model" else set())
        if set(data) - allowed - {"schema_version", "kind", "references"}:
            raise ContractError("preset contains unrelated tables")
        refs = data.get("references", {})
        closed(refs, set(), {"actions", "model", "opponent", "training", "preprocessing"})
        if data["kind"] != "experiment" and refs:
            raise ContractError("only experiments may reference presets")
        merged: Json = {}
        if "training_opponents" in data:
            from gf_common.training_opponents import parse_training_opponents
            merged["training_opponents"] = parse_training_opponents(data["training_opponents"])
        if "storage" in data:
            storage = data["storage"]
            closed(storage, set(), set(StagedGroupPackStorageConfig.__dataclass_fields__))
            storage = {**asdict(GroupPackStorageConfig()), **storage}
            roots = ("db_root", "ram_root", "collection_work_root")
            for key in (name for name in roots if name in storage):
                if type(storage[key]) is not str or not storage[key]:
                    raise ContractError("storage root requires a path string")
                storage[key] = os.path.abspath(source.parent / storage[key])
            for key in ("budget_mib", "queue_mib", "max_pack_mib"):
                integer(storage[key], 1)
            if storage["format"] != "sqlite-group-pack-v1":
                raise ContractError("unsupported storage format")
            settings = group_pack_storage(storage).settings()
            if settings.max_pack_bytes > settings.budget_bytes - 128 * 1024**2:
                raise ContractError("impossible storage Pack budget")
            merged["storage"] = storage
        for key in ("actions", "training", "model", "opponent", "preprocessing"):
            if key not in refs:
                continue
            ref = refs[key]
            if not isinstance(ref, str) or not ref:
                raise ContractError("reference path must be a string")
            try:
                inherited = read(source.parent / ref, "model" if key == "opponent" else key)
            except OSError as exc:
                raise ContractError("referenced configuration unavailable") from exc
            merged[key] = inherited["model" if key == "opponent" else key]
            if key == "model" and "training" in inherited:
                merged["training"] = _merge(merged.get("training", {}), inherited["training"])
        for name in _TABLES:
            if name in data:
                table_context = _merge(merged, {"actions": data.get("actions", merged.get("actions", {}))})
                _validate_table(name, data[name], context=table_context)
                table = clone(data[name])
                for table_name, key in _PATHS:
                    if name == table_name and key in table and table[key] is not None:
                        table[key] = str((source.parent / table[key]).resolve())
                if name == "training":
                    for key in ("train_runs", "validation_runs"):
                        if key in table:
                            table[key] = [str((source.parent / item).resolve()) for item in table[key]]
                merged[name] = _merge(merged.get(name, {}), table)
        inputs.append({"path": str(source), "sha256": hashlib.sha256(raw_bytes).hexdigest(), "kind": data["kind"]})
        stack.remove(source)
        return merged

    source = Path(path).resolve()
    data = read(source, "experiment")
    base = asdict(ExperimentConfig())
    for table, key in _PATHS:
        if key in base[table] and base[table][key] is not None:
            base[table][key] = str((source.parent / base[table][key]).resolve())
    if overrides:
        if "storage" in overrides:
            raise ContractError("storage must be explicit in the input file; no CLI storage override")
        closed(overrides, set(), set(_TABLES))
        validation_context = _merge(data, {"actions": _merge(data.get("actions", {}), overrides.get("actions", {}))})
        for name, values in overrides.items():
            _validate_table(name, values, context=validation_context)
            for table, key in _PATHS:
                if name == table and key in values and values[key] is not None:
                    values[key] = str(Path(values[key]).resolve())
            if name == "training":
                for key in ("train_runs", "validation_runs"):
                    if key in values:
                        values[key] = [str(Path(item).resolve()) for item in values[key]]
        data = _merge(data, overrides)
    structured_actions = data.get("actions", {}).get("version") == "2"
    card_instance_actions = data.get("actions", {}).get("version") == "3"
    gameplay_api = data.get("server", {}).get("gameplay_api")
    card_instance_server = gameplay_api in ("v2", "v3")
    card_server_cls: type[ServerConfigV2] = ServerConfigV2
    card_revision = CARD_INSTANCE_SIMULATOR_REVISION
    if card_instance_actions != card_instance_server:
        raise ContractError("actions3 requires an explicit card-instance Gameplay server and conversely")
    if card_instance_actions:
        if "action_contract" not in data["actions"]:
            raise ContractError("raw actions3 Config must explicitly declare an action_contract")
        selected_contract = parse_card_instance_contract(data["actions"]["action_contract"])
        card_revision = selected_contract.simulator_revision
        if data["server"].get("simulator_revision") != card_revision or gameplay_api != selected_contract.gameplay_api:
            raise ContractError("Gameplay API and simulator revision must match the explicit pinned profile")
        card_server_cls = _card_server_type(data["server"], corrected=is_corrected_contract(selected_contract))
        base["actions"] = asdict(ActionConfigV3(action_contract=selected_contract))
        base["server"] = asdict(card_server_cls(gameplay_api=selected_contract.gameplay_api))
        base["run"] = asdict(RunConfigV2())
        if "player_runtime" in data.get("run", {}):
            base["run"]["player_runtime"] = player_runtime(data["run"]["player_runtime"],game_concurrency=data["run"].get("concurrency",2))
        if "inference_service" in data.get("run",{}):
            from gf_common.shared_inference import shared_runtime
            base["run"]["inference_service"] = shared_runtime(data["run"]["inference_service"],game_concurrency=data["run"].get("concurrency",2))
        for table, key in _PATHS:
            if table in ("server", "run") and base[table].get(key) is not None:
                base[table][key] = str((source.parent / base[table][key]).resolve())
    if structured_actions:
        # Resolved raw inputs must explicitly declare/inherit the descriptor.
        # Current defaults must never upgrade a pre-adoption v2 Config.
        if "action_contract" not in data["actions"]:
            raise ContractError("raw actions2 Config must explicitly declare an action_contract")
        parse_action_contract(data["actions"]["action_contract"])
        base["actions"] = asdict(ActionConfigV2(action_contract=engineering_contract()))
        base["run"] = asdict(RunConfigV2())
    if (any(data.get(name, {}).get("version") == "3" for name in ("model", "opponent"))
            and (not card_instance_actions or not is_corrected_contract(selected_contract))):
        raise ContractError("model3 experiment Config requires the corrected card-instance contract")
    for name in ("model", "opponent"):
        if data.get(name, {}).get("model_id") == "heuristic_refresh":
            base[name] = asdict(RefreshHeuristicConfig())
            continue
        if data.get(name, {}).get("version") == "3":
            base[name] = asdict(ConfiguredTreeModelV3() if data[name].get("model_id") == "lightgbm"
                                else model_defaults_v3(data[name].get("model_id", "mlp")))
            continue
        if data.get(name, {}).get("version") == "2":
            base[name] = asdict(ConfiguredTreeModelV2() if data[name].get("model_id") == "lightgbm" else model_defaults_v2(data[name].get("model_id", "mlp")))
            continue
        if data.get(name, {}).get("model_id") == "transformer":
            base[name] = asdict(TransformerModelConfig())
        if data.get(name, {}).get("model_id") == "gru":
            base[name] = asdict(GRUModelConfig())
        if data.get(name, {}).get("model_id") == "mlp":
            base[name] = asdict(MLPModelConfig())
    if data.get("training", {}).get("algorithm") == "ppo":
        base["training"] = asdict(SequencePPOTrainingConfig() if data.get("model", {}).get("model_id") in ("gru", "transformer") and data.get("model", {}).get("version", "1") == "1" else PPOTrainingConfig())
    effective = _merge(base, data)
    return _normalized_config(effective, data=data, inputs=tuple(inputs))


def _normalized_config(effective: Json, *, data: Json, inputs: tuple[Json, ...]) -> LoadedConfig:
    """Existing normalized validation/construction shared with supervised input."""
    structured_actions = effective["actions"].get("version") == "2"
    card_instance_actions = effective["actions"].get("version") == "3"
    gameplay_api = effective["server"].get("gameplay_api")
    card_instance_server = gameplay_api in ("v2", "v3")
    if card_instance_actions != card_instance_server:
        raise ContractError("actions3 requires an explicit card-instance Gameplay server and conversely")
    card_server_cls: type[ServerConfigV2] = ServerConfigV2
    card_revision = CARD_INSTANCE_SIMULATOR_REVISION
    if card_instance_actions:
        selected_contract = parse_card_instance_contract(effective["actions"]["action_contract"])
        if gameplay_api != selected_contract.gameplay_api:
            raise ContractError("Gameplay API must match the explicit pinned profile")
        card_revision = selected_contract.simulator_revision
        card_server_cls = _card_server_type(effective["server"], corrected=is_corrected_contract(selected_contract))
    for name in _TABLES:
        _validate_table(name, effective[name], context=effective)
    run = effective["run"]
    _validate_run_controls(run)
    if structured_actions or card_instance_actions:
        rust_player = "player_runtime" in run
        integer(run["concurrency"], 1, 2**32 - 1 if rust_player else 2)
        integer(run["max_participant_workers"], 1, 2**64 - 1 if rust_player else 4)
        integer(run["global_cuda_budget_bytes"], 1, 12884901888)
        if not rust_player and run["max_participant_workers"] < 2 * run["concurrency"]:
            raise ContractError("participant capacity must cover both players of every concurrent game")
    if (any(effective[name].get("model_id") == "heuristic_refresh" for name in ("model", "opponent"))
            and (not card_instance_actions or not is_corrected_contract(selected_contract))):
        raise ContractError("refresh baseline requires the corrected card-instance layout")
    models = {name: model_config(effective[name], layout=layout_for_contract(selected_contract))
              if effective[name].get("version") == "3" or effective[name].get("model_id") == "heuristic_refresh" else model_config(effective[name])
              for name in ("model", "opponent")}
    training_fields = effective["training"]
    update = None
    if "ppo_update" in training_fields:
        update = ppo_update_config(training_fields["ppo_update"])
        training_fields = {key: value for key, value in training_fields.items() if key != "ppo_update"}
    training = training_config(training_fields)
    if update is not None:
        if (type(training) is not PPOTrainingConfig or "player_runtime" not in run
                or type(models["model"]) is not ConfiguredNeuralModelV3):
            raise ContractError("training.ppo_update requires ordinary Rust Model3 PPO")
        if "training_opponents" in data and update.collection_games != 16:
            raise ContractError("mixed-refresh-16-v1 requires collection_games=16")
    preprocessing = preparation_config(effective["preprocessing"])
    if ("training" in data or "training" in data.get("references", {})) and models["model"].model_id not in ("lightgbm", "mlp", "gru", "transformer"):
        raise ContractError("training/model mismatch")
    if (isinstance(training, PPOTrainingConfig)) != (models["model"].model_id in ("mlp", "gru", "transformer")) and "training" in data:
        raise ContractError("training algorithm/model mismatch")
    legacy_sequence = models["model"].model_id in ("gru", "transformer") and models["model"].version == "1"
    if isinstance(training, SequencePPOTrainingConfig) != legacy_sequence and isinstance(training, PPOTrainingConfig):
        raise ContractError("sequence training/model mismatch")
    for model in models.values():
        validate_capacity(model, effective["actions"]["max_sequence_length"])
    if card_instance_actions:
        actions_v3 = action_config_v3(effective["actions"])
        game_reader = (preprocessing.backend in ("python", "rust") and preprocessing.reader == "participant-structured-v2"
            and is_corrected_contract(actions_v3.action_contract)
            and (isinstance(models["model"], ConfiguredNeuralModelV3) and isinstance(training, PPOTrainingConfig)
                 or type(models["model"]) is ConfiguredTreeModelV3 and type(training) is TrainingConfig))
        if not game_reader and (preprocessing.backend != "python" or preprocessing.reader != "legacy"):
            raise ContractError("actions3 preprocessing is not implemented; only inert Python/legacy settings are supported")
        if any(not isinstance(model, (ConfiguredNeuralModelV3, ConfiguredTreeModelV3, RefreshHeuristicConfig))
               and (type(model) is not ModelConfig or model.model_id not in ("random", "heuristic"))
               for model in models.values()):
            raise ContractError("actions3 requires model3 or baseline Config; legacy artifacts are incompatible")
        if any(type(model) is ConfiguredTreeModelV3 and model.encoder.max_positions > 18 for model in models.values()):
            raise ContractError("Tree3 game Config requires real18 capacity")
        if any(isinstance(model, (ConfiguredNeuralModelV3, ConfiguredTreeModelV3))
               and actions_v3.max_candidates > model.inference.max_candidates for model in models.values()):
            raise ContractError("action presentation limit exceeds configured model3 admission")
    elif structured_actions:
        actions_v2 = action_config_v2(effective["actions"])
        if preprocessing.reader != "structured-v1":
            raise ContractError("actions2 requires explicit preprocessing.reader='structured-v1'")
        if any(not isinstance(model, (ConfiguredNeuralModelV2, ConfiguredTreeModelV2)) and model.model_id not in ("random", "heuristic") for model in models.values()):
            raise ContractError("actions2 cannot consume legacy neural/tree model artifacts")
        if any(isinstance(model, (ConfiguredNeuralModelV2, ConfiguredTreeModelV2)) and actions_v2.max_candidates > model.inference.max_candidates for model in models.values()):
            raise ContractError("action presentation limit exceeds configured model admission")
    else:
        if preprocessing.reader == "participant-structured-v2":
            raise ContractError("card-instance reader requires corrected actions3/model3")
        if preprocessing.reader == "structured-v1" or any(isinstance(model, (ConfiguredNeuralModelV2, ConfiguredTreeModelV2)) for model in models.values()):
            raise ContractError("structured model/reader requires actions2")
        actions = effective["actions"]
        if actions["scorer"] != "public_heuristic_v1":
            raise ContractError("unsupported search scorer")
        if actions["strategy"] not in ("beam", "enumerate"):
            raise ContractError("unsupported candidate strategy")
        for key in ("beam_width", "max_candidates", "max_expansions"):
            integer(actions[key], 1)
        integer(actions["max_sequence_length"])
        if set(actions["exchange_allocations"]) - {"balanced", "hp", "mp", "money"} or set(actions["targets"]) - {"self", "opponent"}:
            raise ContractError("unknown allocation or target")
    server = effective["server"]
    _validate_server_controls(server, run, revision=card_revision if card_instance_actions else SIMULATOR_REVISION)
    _validate_evaluation_controls(effective["evaluation"])
    if "player_runtime" in run:
        if "storage" not in data:
            raise ContractError("Rust player requires explicit packed storage")
        if not card_instance_actions:
            raise ContractError("Rust player requires corrected actions3")
        run["player_runtime"] = player_runtime(run["player_runtime"],game_concurrency=run["concurrency"])
        _validate_rust_player_profile(run=run, server=server, actions=actions_v3,
            model=models["model"], opponent=models["opponent"], training=training, preprocessing=preprocessing)
    if "inference_service" in run:
        from gf_common.shared_inference import shared_runtime
        run["inference_service"] = shared_runtime(run["inference_service"],game_concurrency=run["concurrency"])
        if (not card_instance_actions or not is_shared_contract(selected_contract)
                or type(models["model"]) is not ConfiguredNeuralModelV3 or models["model"].model_id != "mlp"
                or models["model"].inference.device != "cuda:0" or type(training) is not PPOTrainingConfig
                or preprocessing.backend != "python" or preprocessing.reader != "participant-structured-v2"):
            raise ContractError("shared mode requires new-profile Python MLP CUDA PPO")
    if card_instance_actions and is_shared_contract(selected_contract) and preprocessing.backend != "python":
        raise ContractError("shared contract profile has no native implementation")
    converted: dict[str, Any] = {}
    for name, cls in _TABLES.items():
        if name in models:
            converted[name] = models[name]
            continue
        if name == "training":
            converted[name] = training if update is None else RustPPOTrainingConfig(**asdict(training), ppo_update=update)
            continue
        if name == "preprocessing":
            converted[name] = preprocessing
            continue
        if name == "actions" and structured_actions:
            converted[name] = actions_v2
            continue
        if name == "actions" and card_instance_actions:
            converted[name] = actions_v3
            continue
        if name == "server" and card_instance_server:
            cls = card_server_cls
        if name == "run" and (structured_actions or card_instance_actions):
            cls = RustPlayerRunConfigV2 if "player_runtime" in effective["run"] else SharedRunConfigV2 if "inference_service" in effective["run"] else RunConfigV2
            if 'post_host_seconds' in effective['run'] and cls is RustPlayerRunConfigV2:
                cls = RustPlayerPublicRunConfigV2
        values = effective[name]
        defaults = asdict(cls(**({'post_host_seconds': values['post_host_seconds']}
            if cls is RustPlayerPublicRunConfigV2 else {})))
        if name == 'run' and 'ppo_source' in values:
            cls = RustPPODataPublicRun if cls is RustPlayerPublicRunConfigV2 else RustPPODataRun
        values = {k: tuple(v) if isinstance(defaults.get(k), tuple) else v for k, v in values.items()}
        converted[name] = cls(**values)
    mixed = data.get("training_opponents")
    if mixed is not None and (not card_instance_actions or not is_corrected_contract(selected_contract)
            or type(models["model"]) is not ConfiguredNeuralModelV3 or type(training) is not PPOTrainingConfig):
        raise ContractError("training_opponents requires corrected ordinary Model3 PPO")
    if "storage" in data:
        if (not card_instance_actions or not is_corrected_contract(selected_contract)
                or server["external_url"] is not None):
            raise ContractError("storage requires corrected actions3 and a locally managed server")
        config: ExperimentConfig = (PackedRefreshOpponentsExperimentConfig(**converted,
            storage=group_pack_storage(data["storage"]), training_opponents=mixed) if mixed is not None else
            GroupPackExperimentConfig(**converted, storage=group_pack_storage(data["storage"])))
    else:
        config = RefreshOpponentsExperimentConfig(**converted, training_opponents=mixed) if mixed is not None else ExperimentConfig(**converted)
    return LoadedConfig(config, clone(asdict(config)), digest(asdict(config)), tuple(inputs))



def _validate_evaluation_controls(evaluation: Json) -> None:
    integer(evaluation["bootstrap_samples"], 1)


def _validate_run_controls(run: Json, *, hpo: bool = False) -> None:
    if run["split"] not in ("train", "validation", "test"):
        raise ContractError("invalid split")
    if not run["name"].strip() or any(c in run["name"] for c in "/\\"):
        raise ContractError("invalid run name")
    for seed in run["seeds"]:
        try:
            if str(uuid.UUID(seed)) != seed:
                raise ValueError
        except ValueError as exc:
            raise ContractError("seeds must be canonical UUIDs") from exc
    for key in ("pairs_per_seed", "concurrency", "max_decisions"):
        integer(run[key], 1, 2**63 - 1 if hpo and key == "concurrency" else 2**32 - 1)
    for seed in run["sampling_seeds"]:
        integer(seed)
    if run["admission_seconds"] > run["execution_seconds"] or run["execution_seconds"] + run["finalization_seconds"] > run["wall_seconds"]:
        raise ContractError("run deadlines inconsistent")
    if 'post_host_seconds' in run:
        _validate_post_host(run)


def _validate_post_host(run: Json) -> None:
    p = run['post_host_seconds']
    if (type(p) not in (int, float) or not 0 < p < run['wall_seconds'] - run['execution_seconds']
            or not math.isfinite(p)):
        raise ContractError('post_host_seconds must be explicit, finite and inside the original total tail')


def _validate_server_controls(server: Json, run: Json, *, revision: str) -> None:
    if run["report_reserve_seconds"] + server["cleanup_reserve_seconds"] >= run["finalization_seconds"]:
        raise ContractError("cleanup/report reserves must fit inside finalization allowance")
    integer(server["transport_retries"], 0, 2)
    if server["simulator_revision"] != revision:
        raise ContractError("unsupported simulator contract revision")
    if not server["fixed_seed_experiment"]:
        raise ContractError("fixed-seed collection requires explicit fixed_seed_experiment")
    if server.keys() & _SHARED_TESTSERVER_KEYS:
        if (server["simulator_revision"] != SHARED_TESTSERVER_REVISION
                or server.get("gameplay_api") != "v3"
                or server["external_url"] is not None or server["expected_fingerprint"] is not None):
            raise ContractError("shared TestServer requires its pinned managed V3 release")
        integer(server.get("shared_max_active_games"), 1, 2**32 - 1)
        integer(server.get("shared_tokio_workers"), 1, 2**32 - 1)
    if server["external_url"] is not None:
        from urllib.parse import urlsplit
        parts = urlsplit(server["external_url"])
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
            raise ContractError("invalid external URL")
        if len(set(run["seeds"])) != 1 or not server["expected_fingerprint"]:
            raise ContractError("external server requires one seed and explicit expected fingerprint")
    if server["expected_fingerprint"] is not None:
        import hashlib as _hashlib
        expected = "v1-" + _hashlib.sha256(b"godfield-test-server-seed-fingerprint-v1" + uuid.UUID(run["seeds"][0]).bytes).hexdigest()
        if server["expected_fingerprint"] != expected or len(set(run["seeds"])) != 1:
            raise ContractError("expected fingerprint/seed mismatch")


def _validate_rust_player_profile(*, run: Json, server: Json, actions: Any,
                                  model: Any, opponent: Any, training: Any,
                                  preprocessing: Any, hpo: bool = False,
                                  runtime: Json | None = None) -> None:
    expected_model = ConfiguredNeuralModelV4 if hpo else ConfiguredNeuralModelV3
    from gf_common.rust_ppo_source import source_encoder

    validate_player_model(run.get("player_runtime", {}) if runtime is None else runtime,
                          model.model_id, hpo=hpo, encoder=source_encoder({"run": run}),
                          model_version=model.version, temporal_kind=model.temporal.kind)
    if not ((type(opponent) is ConfiguredNeuralModelV3 and opponent.model_id == "mlp")
            or (type(opponent) is ModelConfig and opponent.model_id in ("random", "heuristic"))
            or type(opponent) is RefreshHeuristicConfig):
        raise ContractError("Rust player opponent must be Model3 MLP, Random, Heuristic or Refresh")
    if (type(actions) is not ActionConfigV3 or not is_shared_contract(actions.action_contract)
            or server.get("gameplay_api") != actions.action_contract.gameplay_api or server["external_url"] is not None
            or type(model) is not expected_model
            or model.checkpoint is not None or type(training) is not PPOTrainingConfig
            or run["split"] != "train" or preprocessing.backend != "python"
            or preprocessing.reader != "participant-structured-v2"):
        raise ContractError("Rust player requires shared-profile fresh configured PPO with Python Source reader")
    for participant in (model, opponent):
        if (isinstance(participant, (ConfiguredNeuralModelV3, ConfiguredNeuralModelV4))
                and (actions.max_sequence_length > participant.max_positions
                    or actions.max_candidates > participant.inference.max_candidates)):
            raise ContractError("Rust player actions exceed configured model capacity")


def load_rust_player_effective(path: Path, *, expected_sha256: str) -> LoadedConfig:
    """Read the exact canonical document used by this supervised invocation.

    Upstream TOML receipts are diagnostic provenance elsewhere. This input owns
    neither independent campaign verification nor resource/learning authority.
    """
    source = path.absolute()
    raw = source.read_bytes()
    try:
        effective = json.loads(raw)
        encoded = canonical(effective).encode()
    except (ValueError, UnicodeDecodeError) as error:
        raise ContractError("invalid canonical effective configuration") from error
    if (type(effective) is not dict or raw != encoded
            or hashlib.sha256(raw).hexdigest() != expected_sha256):
        raise ContractError("effective configuration bytes/hash must be exact canonical JSON")
    inputs = ({"path": str(source), "sha256": expected_sha256},)
    spec = effective.get("hpo_spec")
    if "hpo_spec" in effective and (
            type(spec) is not dict or type(spec.get("schema_version")) is not int
            or spec["schema_version"] != 6):
        raise ContractError("explicit supported Rust player HPO spec6 required")
    if spec is not None:
        from gf_cli.hpo_config import normalized_rust_player_hpo
        try:
            loaded = normalized_rust_player_hpo(effective, inputs=inputs)
        except (KeyError, TypeError) as error:
            raise ContractError('complete normalized HPO effective settings required') from error
    else:
        closed(effective, {"schema_version", "kind", *_TABLES, "storage"}, {"training_opponents"})
        try:
            loaded = _normalized_config(effective, data=effective, inputs=inputs)
        except (KeyError, TypeError) as error:
            raise ContractError("complete normalized effective settings required") from error
        if not isinstance(loaded.config.run, RustPlayerRunConfigV2):
            raise ContractError("explicit Rust player effective input required")
    # Normalization may update nested tables in place. Bind the original bytes.
    if canonical(asdict(loaded.config)).encode() != raw:
        raise ContractError("complete normalized effective settings required without defaults")
    for table, key in _PATHS:
        value = effective[table].get(key)
        if value is not None and not Path(value).is_absolute():
            raise ContractError("effective configuration paths must remain absolute")
    return loaded
