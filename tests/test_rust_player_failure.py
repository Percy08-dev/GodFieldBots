"""Failure diagnostics keep the real errors and existing progress ownership."""

import asyncio
import errno
import io
import json
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import FunctionType, SimpleNamespace

import pytest

from gf_common.domain import ContractError

_SAFE_MESSAGE = "native training requires healthy natural completion of every game"
_PRIVATE = "/private/session/reference.json with sensitive metadata"
_NONCE = "d" * 32
_RUN = "00000000-0000-4000-8000-000000000017"


def _raise_collection_failure() -> None:
    try:
        raise FileNotFoundError(errno.ENOENT, _PRIVATE, _PRIVATE)
    except OSError as cause:
        error = ContractError(_SAFE_MESSAGE)
        error.add_note(_PRIVATE)
        raise error from cause


def _repo_failure() -> None:
    spec = ModuleSpec("gf_training.rust_player_collection", loader=None)
    FunctionType(_raise_collection_failure.__code__, {**globals(), "__name__": "__main__", "__spec__": spec})()


class _Control:
    def __init__(self) -> None:
        self.root = Path("/unused")
        self._phase = "session"
        self.launch = {"supervision_id": "b" * 32, "private_path": _PRIVATE}
        self._envelope = {"invocation_id": "c" * 32, "nonce": _NONCE}
        self.operation = {"operation_type": "hpo-train", "run_id": _RUN,
                          "operation_id": "a" * 32, "config_path": _PRIVATE}

    def _require(self) -> None:
        pass


def test_host_reports_primary_and_cleanup_without_private_exception_data(monkeypatch, capsys) -> None:
    from gf_cli import rust_player_host

    control = _Control()
    closed = OSError(errno.EIO, _PRIVATE, _PRIVATE)
    original = []

    def dispatch(*args):
        try:
            _repo_failure()
        except ContractError as error:
            error.rust_player_collection_failure = ("batch-000012", 12)
            original.append(error)
            raise

    def close() -> None:
        raise closed

    monkeypatch.setattr(rust_player_host, "HostControl", lambda *args, **kwargs: control)
    monkeypatch.setattr(rust_player_host, "_dispatch", dispatch)
    monkeypatch.setattr(control, "close", close, raising=False)
    monkeypatch.setattr(sys, "argv", ["host", "--control-fd", "1", "--launch-fd", "2", "--phase", "host"])

    assert rust_player_host.main() == 1
    output = capsys.readouterr()
    assert not output.out
    assert _PRIVATE not in output.err and _NONCE not in output.err
    lines = output.err.splitlines()
    assert len(lines) == 4 and lines[0].startswith("Rust-player host failed")
    assert lines[2] == "Rust-player host control cleanup failed"
    primary, cleanup = json.loads(lines[1]), json.loads(lines[3])
    assert primary["stage"] == "primary" and cleanup["stage"] == "control-close"
    assert primary["exception"] == "ContractError" and primary["message"] == _SAFE_MESSAGE
    assert primary["frame"] == {"module": "gf_training.rust_player_collection",
                               "function": "_raise_collection_failure",
                               "line": _raise_collection_failure.__code__.co_firstlineno + 6}
    assert primary["cause"]["exception"] == "FileNotFoundError" and primary["cause"]["errno"] == errno.ENOENT
    assert "message" not in primary["cause"] and "cause" not in primary["cause"]
    assert primary["bootstrap_phase"] == "host" and primary["operation_type"] == "hpo-train"
    assert primary["run_id"] == _RUN and primary["operation_id"] == "a" * 32
    assert primary["supervision_id"] == "b" * 32 and primary["invocation_id"] == "c" * 32
    assert primary["batch_id"] == "batch-000012" and primary["generation"] == 12
    assert cleanup["exception"] == "OSError" and cleanup["errno"] == errno.EIO and "message" not in cleanup
    assert original[0].rust_player_control_cleanup_error is closed
    assert original[0].rust_player_control_owner is control


def test_broken_stderr_keeps_original_host_error_exit_and_cleanup(monkeypatch) -> None:
    from gf_cli import rust_player_host

    calls = []
    original = ContractError(_PRIVATE)

    def dispatch(*args):
        raise original

    def close():
        calls.append("close")
        raise OSError(_PRIVATE)

    def write(_: str) -> None:
        raise BrokenPipeError

    control = SimpleNamespace(close=close)
    monkeypatch.setattr(rust_player_host, "HostControl", lambda *args, **kwargs: control)
    monkeypatch.setattr(rust_player_host, "_dispatch", dispatch)
    monkeypatch.setattr(sys, "argv", ["host", "--control-fd", "1", "--launch-fd", "2", "--phase", "host"])
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stderr", SimpleNamespace(write=write, flush=lambda: None))
        assert rust_player_host.main() == 1
    assert calls == ["close"] and original.rust_player_control_owner is control


@pytest.mark.parametrize("fault", [None, "formatter", "sink"])
def test_campaign_failure_is_available_in_existing_watch_json(tmp_path, monkeypatch, fault) -> None:
    from gf_cli import rust_player_campaign
    from gf_cli.hpo_progress import watch
    from gf_cli.hpo_storage import CampaignStore
    from gf_training import rust_player_supervision

    control = _Control()
    control.root = tmp_path
    control._phase = 'cold'
    control.operation = {"operation_type": "campaign-continue", "run_id": _PRIVATE, "operation_id": "a" * 32}
    control.initial_operation = control.operation
    control.campaign_bootstrap = {"progress": "off", "loaded_campaign_path": _PRIVATE,
                                  "loaded_campaign_sha256": "e" * 64}
    error = ContractError(_PRIVATE)
    error.add_note(_PRIVATE)

    class Store:
        directory = tmp_path
        closed = False

        def get(self, name):
            assert name == "campaign.json"
            control._phase = "session"
            raise error

        def _require_telemetry(self):
            assert not self.closed

        def close(self):
            self.closed = True

    store = Store()
    monkeypatch.setattr(rust_player_supervision, "HostControl", _Control)
    monkeypatch.setattr(rust_player_supervision, "read_control_record", lambda *args: ({}, "e" * 64))
    monkeypatch.setattr(rust_player_campaign, "load_campaign_snapshot", lambda _: SimpleNamespace(
        config=SimpleNamespace(operating=SimpleNamespace(parent_budget_bytes=65536))))
    monkeypatch.setattr(CampaignStore, "borrow", lambda *args, **kwargs: store)
    if fault == "formatter":
        from gf_cli import rust_player_failure

        def fail(*args, **kwargs):
            raise ValueError("diagnostic formatting failed")

        monkeypatch.setattr(rust_player_failure, "failure_detail", fail)
    publications = []
    if fault == "sink":
        from gf_cli import hpo_progress

        def interrupted(facts):
            publications.append(facts)
            raise KeyboardInterrupt

        monkeypatch.setattr(hpo_progress, "campaign_publisher", lambda *args, **kwargs: interrupted)
    with pytest.raises(ContractError) as failed:
        rust_player_campaign.run_campaign(control, control.operation)
    assert failed.value is error and store.closed and error.rust_player_campaign_store is store
    if fault == "sink":
        assert len(publications) == 1 and publications[0]["status"] == "failed"
        return

    stream = io.StringIO()
    assert asyncio.run(watch(tmp_path, once=True, as_json=True, output=stream)) == 0
    raw = stream.getvalue()
    assert _PRIVATE not in raw and _NONCE not in raw
    snapshot = json.loads(raw)["snapshot"]
    assert snapshot["status"] == "failed" and snapshot["phase"] == "cleanup"
    if fault == "formatter":
        assert "failure_detail" not in snapshot
    else:
        detail = snapshot["failure_detail"]
        assert detail["exception"] == "ContractError" and detail["bootstrap_phase"] == "cold"
        assert detail["operation_type"] == "campaign-continue"
        assert "message" not in detail and "run_id" not in detail


def test_unhealthy_terminal_summary_counts_without_original_data() -> None:
    from gf_cli.rust_player_failure import failure_detail
    from gf_training.rust_player_collection import _unhealthy_collection

    def terminal(kind, *, released=True, accepted=True, error=None, cleanup=()):
        return {"report": {"end_kind": kind, "inference_released": released, "storage_accepted": accepted,
                           "error": error, "cleanup_errors": cleanup, "game": _PRIVATE}}

    detail = failure_detail(_unhealthy_collection([
        terminal("natural"),
        terminal("truncated", released=False),
        terminal("aborted", accepted=False, error=_PRIVATE, cleanup=(_PRIVATE,)),
        terminal(_PRIVATE),
    ], {0: {"process": {"shutdown": "stdin_eof", "exit_code": 0}},
        1: {"process": {"shutdown": "kill", "exit_code": -9, "log_error": _PRIVATE}}}))
    assert detail["message"] == _SAFE_MESSAGE
    assert detail["observations"]["terminal"] == {
        "natural": 1, "truncated": 1, "aborted": 1, "cancelled": 0, "incomplete": 0, "other": 1,
        "storage_not_accepted": 1, "inference_not_released": 1, "episode_failures": 1,
        "episode_cleanup_failures": 1, "group_health_failures": 1,
    }
    assert _PRIVATE not in str(detail)


def test_collection_rejection_diagnostics_use_bounded_original_report_facts() -> None:
    from gf_cli.rust_player_failure import failure_detail
    from gf_training.rust_player_collection import _unhealthy_collection

    prefix = "simulator HTTP 422 diagnostic "
    reproduced = prefix + (
        '{"error":{"code":"INVALID_ACTION","details":{"invalid_attempt_count":1,'
        '"max_invalid_attempts_per_decision":3,"rejection_code":"illegal_combination",'
        '"state_revision":97,"status":"active"},"message":"action rejected"}}'
    )
    failed_episode = "b000054-p53-seat1"

    def terminal(episode, reason):
        return {"episode": episode, "report": {"end_kind": "incomplete", "error": reason,
            "storage_accepted": True, "inference_released": True, "cleanup_errors": [], "game": _PRIVATE}}

    reports = [
        terminal("b000054-p0-seat1", prefix + "{"),
        terminal("b000054-p1-seat1", reproduced.replace("INVALID_ACTION", "UNKNOWN_ACTION")),
        terminal("b000054-p2-seat1", reproduced.replace("illegal_combination", "unrecognized_reason")),
        terminal("b000054-p3-seat1", reproduced.replace('"state_revision":97', '"state_revision":true')),
        terminal("b000054-p4-seat1", reproduced + " " * 4096),
        terminal(_PRIVATE, reproduced),
        terminal("b000054-p5-seat1", reproduced.replace("HTTP 422", "HTTP 409")),
        terminal(failed_episode, reproduced),
        terminal("b000054-p54-seat0", reproduced.replace("INVALID_ACTION", "INVALID_ACTION_LIMIT_EXCEEDED").replace(
            '"status":"active"', '"status":"aborted"').replace("action rejected", _PRIVATE)),
        *(terminal(f"b000054-p{pair}-seat1", reproduced) for pair in range(56, 61)),
    ]
    error = _unhealthy_collection(reports, {})
    observed = failure_detail(error)["observations"]
    assert observed["terminal"]["episode_failures"] == observed["terminal"]["incomplete"] == len(reports)
    assert [row["episode_id"] for row in observed["action_rejections"]] == [
        failed_episode, "b000054-p54-seat0", "b000054-p56-seat1", "b000054-p57-seat1",
    ]
    assert observed["action_rejections"][0] == {
        "episode_id": failed_episode, "http_status": 422, "code": "INVALID_ACTION", "rejection_code": "illegal_combination",
        "invalid_attempt_count": 1, "max_invalid_attempts_per_decision": 3, "state_revision": 97,
    }
    assert observed["action_rejections"][1]["code"] == "INVALID_ACTION_LIMIT_EXCEEDED"

    saved = error.rust_player_failure_observations["action_rejections"]
    saved[0]["message"] = _PRIVATE
    saved[1]["episode_id"] = _PRIVATE
    saved[2]["http_status"] = 422.0
    saved[3]["http_status"] = 409
    checked = failure_detail(error)["observations"]
    assert checked["action_rejections"] == [observed["action_rejections"][0]]
    assert _PRIVATE not in str(checked)
