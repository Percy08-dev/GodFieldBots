"""Shared TestServer management wire types. Nothing here enters policy input."""
from __future__ import annotations

import re
import uuid
from collections.abc import Iterable
from typing import Any

from gf_common.domain import ContractError, Json, canonical, closed, integer

_SLOT = re.compile(r"[A-Za-z0-9_-]{1,64}")
_GAME_ID = re.compile(r"[0-7][0-9A-HJKMNP-TV-Z]{25}")
_PLAN_LIMIT = 1 << 20


def seed_plan(slots: Iterable[tuple[str, str]], max_active_games: int) -> bytes:
    """Use the same exact, ordered plan bytes for startup and saved-Source audit."""
    rows = []
    seen = set()
    for slot, seed in slots:
        if type(slot) is not str or not _SLOT.fullmatch(slot) or slot in seen:
            raise ContractError("invalid or duplicate Shared TestServer slot")
        try:
            canonical_seed = str(uuid.UUID(seed))
        except (ValueError, TypeError, AttributeError):
            raise ContractError("invalid Shared TestServer seed") from None
        if canonical_seed != seed:
            raise ContractError("Shared TestServer seed must be canonical")
        seen.add(slot)
        rows.append({"slot_id": slot, "seed": seed})
    limit = integer(max_active_games, 1, len(rows))
    plan = canonical({"schema_version": 1, "max_active_games": limit, "slots": rows}).encode()
    if len(plan) > _PLAN_LIMIT:
        raise ContractError("Shared TestServer seed plan exceeds 1 MiB")
    return plan


def validate_shared_info(raw: Any) -> Json:
    info = closed(raw, {"schema_version", "server_instance_id", "plan_digest", "slot_count",
                        "max_active_games", "effective_config"})
    slot_count = integer(info["slot_count"], 1)
    integer(info["max_active_games"], 1, slot_count)
    integer(info["schema_version"], 1, 1)
    try:
        instance = uuid.UUID(info["server_instance_id"])
    except (ValueError, TypeError, AttributeError):
        raise ContractError("invalid Shared TestServer instance ID") from None
    if instance.version != 4 or str(instance) != info["server_instance_id"]:
        raise ContractError("invalid Shared TestServer instance ID")
    if type(info["plan_digest"]) is not str or not re.fullmatch(r"[0-9a-f]{64}", info["plan_digest"]):
        raise ContractError("invalid Shared TestServer plan digest")
    config = closed(info["effective_config"], {
        "max_invalid_attempts_per_decision", "waiting_for_players_timeout_secs",
        "player_action_timeout_secs", "max_game_turns", "server_idle_timeout_secs",
        "graceful_shutdown_timeout_secs", "storage",
    })
    integer(config["max_invalid_attempts_per_decision"], 1, 2**32 - 1)
    integer(config["max_game_turns"], 150, 2**32 - 1)
    integer(config["server_idle_timeout_secs"], 0, 0)
    for key in ("waiting_for_players_timeout_secs", "player_action_timeout_secs", "graceful_shutdown_timeout_secs"):
        integer(config[key], 1, 86400)
    storage = closed(config["storage"], {
        "http_log_mode", "game_history_enabled", "archive_enabled", "snapshots_enabled",
    })
    if (storage["http_log_mode"] != "errors" or not all(
            storage[key] is True for key in ("game_history_enabled", "archive_enabled", "snapshots_enabled"))):
        raise ContractError("Shared TestServer requires errors logging and full persistence")
    return info


def validate_shared_slot(raw: Any, *, slot_id: str, game_id: str) -> Json:
    receipt = closed(raw, {"slot_id", "state", "game_id"})
    if (receipt["slot_id"] != slot_id or receipt["state"] != "created"
            or type(game_id) is not str or not _GAME_ID.fullmatch(game_id)
            or receipt["game_id"] != game_id):
        raise ContractError("Shared TestServer slot receipt differs from the planned episode or actual game")
    return receipt
