"""Pure declarations for optional HPO checkpoint evaluation."""

from __future__ import annotations

import re
import uuid
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Literal, cast

from gf_common.card_instance import ActionConfigV3
from gf_common.card_instance_rules import card_instance_rules
from gf_common.domain import (
    ActionConfig,
    ContractError,
    RuntimePolicyBinding,
    canonical,
    closed,
    digest,
    integer,
)
from gf_common.refresh_heuristic import RefreshOptions, refresh_policy_label

if TYPE_CHECKING:
    from gf_common.structured import ActionConfigV2

_DEFAULT_UPDATES = (0, 100, 250, 500, 1000, 2000, 3000, 5000, 7500, 10000)
_OPTIONAL_FIELDS = {"updates", "retain_updates", "final_test_game_seeds"}
_HPO6_OPTIONAL_FIELDS = {"game_concurrency", "opponent", "runtime", "audit_workers"}
NATIVE_BATCHED_EVALUATION: Literal["rust-player-batched-v1"] = "rust-player-batched-v1"
_PANEL_DIGEST = "evaluation_game_seeds_sha256"
_EVALUATION_REFRESH = RefreshOptions(version="1", attack_threshold=12)
_OPPONENT_IDS = {"heuristic", "heuristic_refresh"}
type EvaluationOpponent = str | dict[str, float]


@dataclass(frozen=True)
class HPOCheckpointEvaluationConfig:
    wall_seconds: float
    updates: tuple[int, ...]
    retain_updates: tuple[int, ...]
    final_test_game_seeds: tuple[str, ...]
    enabled: Literal[True] = field(default=True, init=False)


@dataclass(frozen=True)
class BoundedHPOCheckpointEvaluationConfig(HPOCheckpointEvaluationConfig):
    game_concurrency: int


@dataclass(frozen=True)
class RefreshHPOCheckpointEvaluationConfig(HPOCheckpointEvaluationConfig):
    opponent: Literal["heuristic_refresh"] = field(default="heuristic_refresh", init=False)


@dataclass(frozen=True)
class BoundedRefreshHPOCheckpointEvaluationConfig(
    BoundedHPOCheckpointEvaluationConfig, RefreshHPOCheckpointEvaluationConfig
):
    pass


@dataclass(frozen=True)
class WeightedHPOCheckpointEvaluationConfig(HPOCheckpointEvaluationConfig):
    opponent: dict[str, float]


@dataclass(frozen=True)
class BoundedWeightedHPOCheckpointEvaluationConfig(
    BoundedHPOCheckpointEvaluationConfig, WeightedHPOCheckpointEvaluationConfig
):
    pass


@dataclass(frozen=True)
class NativeHPOCheckpointEvaluationConfig(BoundedHPOCheckpointEvaluationConfig):
    opponent: EvaluationOpponent
    runtime: Literal["rust-player-batched-v1"] = field(default=NATIVE_BATCHED_EVALUATION, init=False)


@dataclass(frozen=True)
class NativeAuditedHPOCheckpointEvaluationConfig(NativeHPOCheckpointEvaluationConfig):
    audit_workers: int


def checkpoint_evaluation_audit_workers(config: HPOCheckpointEvaluationConfig | None) -> int | None:
    if isinstance(config, NativeAuditedHPOCheckpointEvaluationConfig):
        return config.audit_workers
    return None


def checkpoint_native_evaluation(config: HPOCheckpointEvaluationConfig | None) -> bool:
    return isinstance(config, NativeHPOCheckpointEvaluationConfig)


def normalize_evaluation_opponent(value: Any) -> EvaluationOpponent:
    if type(value) is str and value in _OPPONENT_IDS:
        return value
    if type(value) is not dict or not value or not value.keys() <= _OPPONENT_IDS:
        raise ContractError("checkpoint_evaluation.opponent requires heuristic or heuristic_refresh shares")
    if any(type(weight) not in (int, float) or not 0 <= weight <= 1 for weight in value.values()):
        raise ContractError("checkpoint_evaluation.opponent weights must be numbers between 0 and 1")
    if sum(Fraction(str(weight)) for weight in value.values()) != 1:
        raise ContractError("checkpoint_evaluation.opponent weights must sum to 1")
    positive = {name: float(weight) for name, weight in sorted(value.items()) if weight > 0}
    return next(iter(positive)) if len(positive) == 1 else positive


def checkpoint_evaluation_opponent(config: HPOCheckpointEvaluationConfig | None) -> EvaluationOpponent:
    if isinstance(config, (RefreshHPOCheckpointEvaluationConfig, WeightedHPOCheckpointEvaluationConfig,
                           NativeHPOCheckpointEvaluationConfig)):
        return config.opponent
    return "heuristic"


def evaluation_opponent_pair_ids(opponent: EvaluationOpponent, pair_count: int) -> tuple[str, ...]:
    """Allocate whole seat-swap pairs to the frozen comparator selection."""
    if isinstance(opponent, str):
        return (opponent,) * pair_count
    quotas = {name: Fraction(str(weight)) * pair_count for name, weight in opponent.items()}
    counts = {name: int(quota) for name, quota in quotas.items()}
    remainders = sorted(quotas, key=lambda name: (counts[name] - quotas[name], name))
    for name in remainders[:pair_count - sum(counts.values())]:
        counts[name] += 1
    positions = sorted(range(pair_count), key=lambda index: digest({
        "recipe": "hpo-evaluation-opponent-allocation-v1", "panel_index": index,
    }))
    by_index = dict(zip(positions, (name for name in sorted(counts) for _ in range(counts[name])), strict=True))
    return tuple(by_index[index] for index in range(pair_count))


def scheduled_evaluation_opponent_bindings(actions: ActionConfig | ActionConfigV2 | ActionConfigV3,
                                           opponent: EvaluationOpponent,
                                           pair_count: int) -> dict[str, RuntimePolicyBinding]:
    names = sorted(set(evaluation_opponent_pair_ids(opponent, pair_count)))
    return dict(evaluation_opponent_binding(actions, name) for name in names)


def evaluation_opponent_binding(actions: ActionConfig | ActionConfigV2 | ActionConfigV3,
                                opponent: str) -> tuple[str, RuntimePolicyBinding]:
    if opponent == "heuristic":
        return "heuristic-card-instance-v2", RuntimePolicyBinding("heuristic")
    if opponent == "heuristic_refresh":
        options = _EVALUATION_REFRESH
        # The refresh identity function checks the exact corrected action configuration.
        return (refresh_policy_label(cast(ActionConfigV3, actions), card_instance_rules(), options),
                RuntimePolicyBinding("heuristic_refresh", asdict(options)))
    raise ContractError("checkpoint_evaluation.opponent requires heuristic or heuristic_refresh")


def checkpoint_evaluation_concurrency(config: HPOCheckpointEvaluationConfig | None,
                                      training_concurrency: int) -> int:
    if isinstance(config, BoundedHPOCheckpointEvaluationConfig):
        return config.game_concurrency
    return training_concurrency


def game_seeds(value: Any, *, allow_empty: bool = False) -> tuple[str, ...]:
    if type(value) not in (list, tuple) or (not value and not allow_empty):
        raise ContractError("explicit evaluation GameSeed sequence required")
    result: set[str] = set()
    for seed in value:
        if type(seed) is not str:
            raise ContractError("evaluation GameSeed must be a canonical UUID")
        try:
            parsed = uuid.UUID(seed)
        except ValueError as exc:
            raise ContractError("evaluation GameSeed must be a canonical UUID") from exc
        if str(parsed) != seed:
            raise ContractError("evaluation GameSeed must be a canonical UUID")
        if seed in result:
            raise ContractError("duplicate experiment seed")
        result.add(seed)
    return tuple(value)


def _updates(value: Any, *, name: str, cap: int) -> tuple[int, ...]:
    if (type(value) not in (list, tuple)
            or any(type(update) is not int or not 0 <= update <= cap for update in value)
            or any(left >= right for left, right in pairwise(value))):
        raise ContractError(f"checkpoint_evaluation.{name} must contain increasing integers in 0..{cap}")
    return tuple(value)


def checkpoint_evaluation_config(value: Any, *, schema_version: int, max_updates: int,
                                 run_wall_seconds: float,
                                 evaluation_game_seeds: tuple[str, ...],
                                 training_concurrency: int | None = None) -> HPOCheckpointEvaluationConfig | None:
    """Normalize the optional campaign table and check any configured seed split."""
    if type(value) is not dict or "enabled" not in value:
        raise ContractError("checkpoint_evaluation table with explicit enabled required")
    enabled = value["enabled"]
    if type(enabled) is not bool:
        raise ContractError("checkpoint_evaluation.enabled must be a boolean")
    if not enabled:
        if set(value) != {"enabled"}:
            raise ContractError("disabled checkpoint_evaluation accepts only enabled")
        return None
    if schema_version not in (4, 5, 6):
        raise ContractError("checkpoint_evaluation requires HPO campaign schema 4, 5 or 6")
    optional = _OPTIONAL_FIELDS | (_HPO6_OPTIONAL_FIELDS if schema_version == 6 else set())
    if set(value) - {"enabled", "wall_seconds"} - optional:
        raise ContractError("unknown checkpoint_evaluation setting")
    opponent = normalize_evaluation_opponent(value.get("opponent", "heuristic"))
    wall: Any = value.get("wall_seconds")
    if type(wall) not in (int, float) or not 0 < wall <= run_wall_seconds:
        raise ContractError("checkpoint_evaluation.wall_seconds must be positive and within run_wall_seconds")
    updates = (_updates(value["updates"], name="updates", cap=max_updates) if "updates" in value
        else tuple(update for update in _DEFAULT_UPDATES if update <= max_updates))
    if not updates:
        raise ContractError("checkpoint_evaluation.updates must contain at least one checkpoint")
    retained = _updates(value.get("retain_updates", ()), name="retain_updates", cap=max_updates)
    holdout = game_seeds(value.get("final_test_game_seeds", ()), allow_empty=True)
    if not set(holdout).isdisjoint(evaluation_game_seeds):
        raise ContractError("checkpoint_evaluation final-test seeds must be disjoint from evaluation_game_seeds")
    if "audit_workers" in value and value.get("runtime") != NATIVE_BATCHED_EVALUATION:
        raise ContractError("checkpoint_evaluation.audit_workers requires explicit native batched HPO6 runtime")
    if "runtime" in value:
        if value["runtime"] != NATIVE_BATCHED_EVALUATION or training_concurrency is None:
            raise ContractError("checkpoint_evaluation.runtime requires the native batched HPO6 recipe")
        width = integer(value.get("game_concurrency", training_concurrency), 1, training_concurrency)
        if "audit_workers" in value:
            try:
                workers = integer(value["audit_workers"], 1)
            except ContractError as error:
                raise ContractError("checkpoint_evaluation.audit_workers requires a positive integer") from error
            return NativeAuditedHPOCheckpointEvaluationConfig(float(wall), updates, retained, holdout,
                width, opponent, workers)
        return NativeHPOCheckpointEvaluationConfig(float(wall), updates, retained, holdout, width, opponent)
    if "game_concurrency" in value:
        if training_concurrency is None:
            raise ContractError("evaluation game_concurrency requires the original training width")
        width = integer(value["game_concurrency"], 1, training_concurrency)
        if isinstance(opponent, dict):
            return BoundedWeightedHPOCheckpointEvaluationConfig(
                float(wall), updates, retained, holdout, opponent=opponent, game_concurrency=width)
        bounded = (BoundedRefreshHPOCheckpointEvaluationConfig if opponent == "heuristic_refresh"
                   else BoundedHPOCheckpointEvaluationConfig)
        return bounded(float(wall), updates, retained, holdout, width)
    if isinstance(opponent, dict):
        return WeightedHPOCheckpointEvaluationConfig(float(wall), updates, retained, holdout, opponent)
    normalized = (RefreshHPOCheckpointEvaluationConfig if opponent == "heuristic_refresh"
                  else HPOCheckpointEvaluationConfig)
    return normalized(float(wall), updates, retained, holdout)


def require_checkpoint_evaluation_room(config: HPOCheckpointEvaluationConfig, *, finalization_seconds: float) -> None:
    if config.wall_seconds <= finalization_seconds:
        raise ContractError("checkpoint_evaluation.wall_seconds must exceed the run finalization reserve")


def persisted_checkpoint_evaluation(value: Any, *, schema_version: int, max_updates: int,
                                    run_wall_seconds: float, finalization_seconds: float,
                                    training_concurrency: int | None = None) -> HPOCheckpointEvaluationConfig:
    """Read an active effective-run block, which binds the campaign panel by digest."""
    raw = closed(value, {"enabled", "wall_seconds", _PANEL_DIGEST} | _OPTIONAL_FIELDS,
                 _HPO6_OPTIONAL_FIELDS if schema_version == 6 else set())
    panel = raw[_PANEL_DIGEST]
    if type(panel) is not str or re.fullmatch(r"[0-9a-f]{64}", panel) is None:
        raise ContractError("checkpoint_evaluation requires the original evaluation_game_seeds_sha256")
    options = {key: item for key, item in raw.items() if key != _PANEL_DIGEST}
    config = checkpoint_evaluation_config(options, schema_version=schema_version, max_updates=max_updates,
                                          run_wall_seconds=run_wall_seconds, evaluation_game_seeds=(),
                                          training_concurrency=training_concurrency)
    if config is None or canonical(asdict(config)) != canonical(options):
        raise ContractError("active normalized checkpoint_evaluation required")
    require_checkpoint_evaluation_room(config, finalization_seconds=finalization_seconds)
    return config
