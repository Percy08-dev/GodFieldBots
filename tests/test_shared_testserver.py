"""Managed shared startup and private-plan custody without a Simulator fixture."""
import asyncio
import hashlib
import json
import stat
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from gf_common.domain import ContractError
from gf_simulator_client.http_diagnostics import HttpFacts
from gf_simulator_client.process import ManagedServer
from gf_simulator_client.shared_testserver import seed_plan

_SEED = "a166ccaf-5097-4427-ad0a-e14f8a96a9ac"
_OTHER_SEED = "038d5800-5a0a-4d25-86fa-c685256fcd3f"


def managed(tmp_path: Path) -> tuple[ManagedServer, bytes]:
    plan = seed_plan([("episode-a", _SEED), ("episode-b", _OTHER_SEED)], 1)
    server = ManagedServer("gf-test-server", "configs/test-server-startup-v2.toml",
                           None, 2, tmp_path / "server",
                           cleanup_deadline=time.monotonic()+10, strict_cleanup_deadline=True,
                           shared_plan=plan, shared_max_active_games=1, shared_tokio_workers=3)
    return server, plan


def startup(server: ManagedServer, plan: bytes) -> dict:
    return {"base_url": "http://127.0.0.1:23004", "data_dir": str(server.directory / "simulator-data"),
            "http_log_path": str(server.directory / "http" / "http.jsonl"),
            "shared_test_server_info": {"schema_version": 1, "slot_count": 2, "max_active_games": 1,
                "server_instance_id": _SEED, "plan_digest": hashlib.sha256(plan).hexdigest(),
                "effective_config": server.expected}}


def test_shared_plan_is_ordered_and_rejects_slot_reuse():
    bound = [("episode-a", _SEED), ("episode-b", _OTHER_SEED), ("episode-c", _SEED)]
    encoded = seed_plan(bound, 2)
    assert json.loads(encoded) == {"schema_version": 1, "max_active_games": 2,
                                  "slots": [{"slot_id": slot, "seed": seed} for slot, seed in bound]}
    assert encoded != seed_plan(bound[::-1], 2)
    with pytest.raises(ContractError):
        seed_plan([bound[0], ("episode-a", _OTHER_SEED)], 1)


def test_shared_startup_and_early_exit_cannot_claim_a_graceful_stop(tmp_path):
    server, plan = managed(tmp_path)
    server.directory.mkdir()
    args = server._seed_arguments()
    plan_path, token_path = Path(args[1]), Path(args[3])
    assert args[::2] == ("--seed-plan", "--management-token-file")
    assert token_path == server.shared_token_path
    assert plan_path.read_bytes() == plan
    for private_file in (plan_path, token_path):
        assert stat.S_IMODE(private_file.stat().st_mode) == 0o600
    assert len(token_path.read_bytes()) == 64
    data, log = server.directory / "simulator-data", server.directory / "http"
    info = startup(server, plan)
    server._validate_startup(info, data, log)
    with pytest.raises(ContractError, match="admitted plan"):
        server._validate_startup(startup(server, b"wrong seed plan"), data, log)
    with pytest.raises(ContractError, match="URL"):
        server._validate_startup({**info, "base_url": "http://someone@127.0.0.1:23004"}, data, log)

    server.process = SimpleNamespace(returncode=0, stdin=None)
    assert asyncio.run(server.stop())["shutdown"] == "exited_before_stop"
    assert server.stopped and not token_path.exists() and not plan_path.exists()


def test_shared_attestation_checks_wire_without_leaking_credential(tmp_path, monkeypatch):
    server, plan = managed(tmp_path)
    server.directory.mkdir()
    server._seed_arguments()
    original_client = httpx.AsyncClient
    info = startup(server, plan)
    status = 200
    response_info = info["shared_test_server_info"]

    def response(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/debug/v1/test-server/shared/info"
        assert request.headers["Authorization"] == "Bearer " + server.shared_token_path.read_text()
        return httpx.Response(status, json=response_info, headers={"Cache-Control": "no-store"})

    def client(**kwargs):
        assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False
        return original_client(transport=httpx.MockTransport(response), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client)
    facts = HttpFacts()
    asyncio.run(server.attest_shared(info, deadline=time.monotonic()+5, request_seconds=1, facts=facts))
    assert (facts.responses, facts.error_responses, facts.transport_errors) == (1, 0, 0)
    response_info = {**response_info, "server_instance_id": _OTHER_SEED}
    with pytest.raises(ContractError, match="startup and HTTP attestation differ"):
        asyncio.run(server.attest_shared(info, deadline=time.monotonic()+5, request_seconds=1, facts=facts))
    status = 401
    response_info = {"private": server.shared_token_path.read_text()}
    with pytest.raises(ContractError, match="HTTP 200") as caught:
        asyncio.run(server.attest_shared(info, deadline=time.monotonic()+5, request_seconds=1, facts=facts))
    assert response_info["private"] not in str(caught.value)
    assert (facts.responses, facts.error_responses, facts.transport_errors) == (3, 1, 0)
