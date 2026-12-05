"""Shared pure fixed episode scheduling; no evaluation/training dependency."""
from __future__ import annotations

import time

from gf_common.domain import ContractError, EpisodeGroup, EpisodeSpec, Json, digest, integer


def baseline_policy_labels(actions_version: int = 1) -> tuple[str, str]:
    integer(actions_version, 1, 3)
    if actions_version == 3:
        return 'random-card-instance-v2', 'heuristic-card-instance-v2'
    return (("random", "heuristic") if actions_version == 1
            else ("random-structured-v1", "heuristic-structured-v1"))


def _check_deadline(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise TimeoutError("schedule deadline")


def schedule(seeds: tuple[str, ...], sampling_seeds: tuple[int, ...], pairs_per_seed: int,
             model: str, opponent: str, *, deadline: float = float("inf")) -> tuple[EpisodeGroup, ...]:
    """Sampling RNG derives solely from public experiment sampling/schedule indices."""
    _check_deadline(deadline)
    groups = []
    for seed_index, seed in enumerate(seeds):
        _check_deadline(deadline)
        episodes = []
        for sampling_index, sampling_seed in enumerate(sampling_seeds):
            for repeat in range(pairs_per_seed):
                _check_deadline(deadline)
                pair_id = f"s{seed_index}-m{sampling_index}-r{repeat}"
                for swap in range(2):
                    # Keep each model's policy stream fixed across its seat swap.
                    sampling = (int(digest({"sampling_seed": sampling_seed, "repeat": repeat, "policy_stream": 0})[:16], 16),
                                int(digest({"sampling_seed": sampling_seed, "repeat": repeat, "policy_stream": 1})[:16], 16))
                    policies = (model, opponent) if swap == 0 else (opponent, model)
                    if swap:
                        sampling = (sampling[1], sampling[0])
                    episodes.append(EpisodeSpec(pair_id + f"-seat{swap}", policies, sampling, pair_id))
        groups.append(EpisodeGroup(seed, tuple(episodes)))
    return tuple(groups)


def scheduled_seats(value: object, *, explicit: bool) -> tuple[int, ...]:
    """Decode one version's learning-seat record in ascending viewer order."""
    if not explicit:
        return (integer(value, 1, 2),)
    if not isinstance(value, (list, tuple)) or len(value) not in (1, 2):
        raise ContractError("explicit training seats are required")
    seats = tuple(integer(viewer, 1, 2) for viewer in value)
    if len(seats) == 2 and seats != (1, 2):
        raise ContractError("self-play training seats require viewer order")
    return seats


def episode_seats(spec: Json, *, schema: int) -> int | list[int]:
    if schema == 5:
        role = spec.get("opponent_role")
        seats = scheduled_seats(spec.get("learner_viewers"), explicit=True)
        if "learner_viewer" in spec or type(role) is not str or (role == "self") != (len(seats) == 2):
            raise ContractError("invalid explicit training seat and opponent role")
        if role not in ("self", "heuristic", "heuristic_refresh"):
            distance = role.removeprefix("gen-")
            if distance == role or not distance.isascii() or not distance.isdigit() or distance[0] == "0":
                raise ContractError("invalid explicit training opponent generation")
        return list(seats)
    if "learner_viewers" in spec or "opponent_role" in spec:
        raise ContractError("legacy schedule forbids explicit training seat records")
    return integer(spec.get("learner_viewer"), 1, 2)


def serialize_schedule(groups: tuple[EpisodeGroup, ...], schema: int) -> list[Json]:
    """Write only the fields belonging to the requested schedule version."""
    from dataclasses import asdict

    from gf_common.domain import clone
    if schema not in (3, 4, 5):
        raise ContractError("unsupported schedule schema")
    result = [asdict(group) for group in groups]
    for group in result:
        for spec in group["episodes"]:
            if schema < 5:
                if spec.pop("learner_viewers") is not None or spec.pop("opponent_role") is not None:
                    raise ContractError("explicit learning seats require schedule schema 5")
                if schema == 3:
                    spec.pop("learner_viewer")
            else:
                if spec.pop("learner_viewer") is not None:
                    raise ContractError("schedule schema 5 forbids a legacy learner seat")
                seats = episode_seats(spec, schema=5)
                spec["learner_viewers"] = seats
    return clone(result)
