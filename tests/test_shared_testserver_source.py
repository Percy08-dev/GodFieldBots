import json
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pytest

from gf_cli.config import SharedTestServerConfig, load_config
from gf_common.card_instance import SHARED_TESTSERVER_REVISION
from gf_common.domain import ContractError
from gf_simulator_client.http_diagnostics import _scan
from gf_simulator_client.shared_testserver import seed_plan
from gf_training.card_instance_collection_source import validate_shared_testserver_collection


def test_shared_preset_preserves_legacy_server_shape() -> None:
    configs = Path(__file__).resolve().parents[1] / "configs/experiments"
    current = load_config(configs / "hpo-rust-mlp-shared-testserver-base.toml")
    legacy = load_config(configs / "hpo-rust-mlp-defense-v3-storage-base.toml")
    assert isinstance(current.config.server, SharedTestServerConfig)
    assert current.config.server.simulator_revision == SHARED_TESTSERVER_REVISION
    assert current.config.server.shared_max_active_games == 512
    assert "shared_max_active_games" not in legacy.effective["server"]
    assert "shared_tokio_workers" not in legacy.effective["server"]


def _sealed_claim():
    seed = "1b0f14ae-1b2b-43e8-a755-be19b625c48a"
    names = ("pair-seat0", "pair-seat1")
    games = ("01ARZ3NDEKTSV4RRFFQ69G5FAV", "01ARZ3NDEKTSV4RRFFQ69G5FAW")
    plan = seed_plan([(n, seed) for n in names], 1)
    effective = {"max_invalid_attempts_per_decision": 3, "waiting_for_players_timeout_secs": 60,
                     "player_action_timeout_secs": 300, "max_game_turns": 2000, "server_idle_timeout_secs": 0,
                     "graceful_shutdown_timeout_secs": 30,
                     "storage": {"http_log_mode": "errors", "game_history_enabled": True,
                                  "snapshots_enabled": True, "archive_enabled": True}}
    info = {"schema_version": 1, "server_instance_id": "aa2490b6-5d1b-48f2-a3ad-a413fb4458e0",
                "plan_digest": sha256(plan).hexdigest(), "slot_count": 2, "max_active_games": 1,
                "effective_config": effective}
    runtime = {"executed": {"pid": 18, "start_time": 1234}}
    slots = [{"slot_id": name, "state": "created", "game_id": game} for name, game in zip(names, games, strict=True)]
    return {
        "schema_version": 13,
        "config": {"server": {"simulator_revision": SHARED_TESTSERVER_REVISION, "shared_max_active_games": 1}},
        "schedule": [{"seed": seed, "episodes": [{"episode_id": n} for n in names]}],
        "groups": [{"runtime_evidence": runtime, "shared_slots": slots,
                    "expected_effective": effective,
                    "startup": {"base_url": "http://127.0.0.1:5501", "http_log_path": None,
                                "data_dir": "/tmp/sample", "shared_test_server_info": info},
                    "process": {"exit_code": 0, "shutdown": "stdin_eof", "log_error": None}}],
        "runtime_evidence": [runtime],
        "episodes": [{"episode_id": n, "seed": seed, "game_id": g} for n, g in zip(names, games, strict=True)],
        "logical_retirement": {"completed_reports": [
            {"episode": n, "report": {"game": g, "shared_slot": deepcopy(slot)}}
            for n, g, slot in zip(names, games, slots, strict=True)]},
    }


@pytest.mark.parametrize("fault", ("slot", "game", "terminal", "plan", "stop", "false_exit", "http", "missing_http"))
def test_shared_source_rejects_changed_slot_or_shutdown(fault: str) -> None:
    raw = _sealed_claim()
    validate_shared_testserver_collection(raw)
    group = raw["groups"][0]
    if fault == "slot":
        group["shared_slots"].reverse()
    elif fault == "game":
        group["shared_slots"][1]["game_id"] = group["shared_slots"][0]["game_id"]
    elif fault == "terminal":
        raw["logical_retirement"]["completed_reports"][0]["report"].pop("shared_slot")
    elif fault == "plan":
        group["startup"]["shared_test_server_info"]["plan_digest"] = "0" * 64
    elif fault == "stop":
        group["process"]["shutdown"] = "terminate"
    elif fault == "false_exit":
        group["process"]["exit_code"] = False
    elif fault == "http":
        group["http_diagnostics"] = {"status": "stop_unconfirmed"}
    else:
        raw["config"]["hpo_spec"] = {"storage": {"hpo_diagnostics": {}}}
    with pytest.raises(ContractError, match="[Ss]hared TestServer"):
        validate_shared_testserver_collection(raw)


def test_shared_http_capture_counts_protected_503_without_losing_gameplay_correlation() -> None:
    meta = {"route": "/debug/v1/test-server/shared/slots/{slot_id}", "method": "PUT", "status": 503}
    origin = {"request_id": "r1", "game_id": "g1", "player_id": 1}
    request = {**origin, "kind": "request", "method": "POST", "path": "/v3/games/g1/actions/1"}
    response = {**origin, "kind": "response", "status": 422, "duration_ms": 2}

    def read(*rows):
        return BytesIO("".join(json.dumps(r) + "\n" for r in rows).encode())

    options = {"deadline": float("inf"), "pending_limit": 2, "errors_only": True}
    assert _scan(read(request, meta, response), shared=True, **options) == (2, 2)
    with pytest.raises(KeyError):
        _scan(read(meta), **options)
    with pytest.raises(ValueError, match="protected"):
        _scan(read({**meta, "slot_id": "private"}), shared=True, **options)
    with pytest.raises(ValueError, match="protected"):
        _scan(read({**meta, "route": "/debug/v1/test-server/shared/slots/private"}), shared=True, **options)
    with pytest.raises(ValueError, match="unmatched"):
        _scan(read(meta, response), shared=True, **options)
