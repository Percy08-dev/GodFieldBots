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
