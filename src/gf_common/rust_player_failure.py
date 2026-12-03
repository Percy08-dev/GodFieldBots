"""Bounded failure facts shared by writer, collection and CLI observers."""

from __future__ import annotations

import re
from importlib.machinery import ModuleSpec
from typing import Any

from gf_common.domain import ContractError, Json

_CLASS = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,79}")
_FUNCTION = re.compile(r"(?:[A-Za-z_][A-Za-z0-9_]{0,79}|<[a-z]+>)")
_MODULE = re.compile(r"gf_[a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+)*")
_HEX_ID = re.compile(r"[0-9a-f]{32}")
_RUN_ID = re.compile(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}")
_OPERATIONS = ("ordinary-train", "hpo-train", "cold-finalize", "campaign-continue")
_SAFE_MESSAGES = frozenset({
    "collection differs from actual current generation/original deadline",
    "grouped search requires the actual actor-owned Journal collection path",
    "staged collection simulator HTTP settlement remains unconfirmed",
    "actual inference consumers remain unsettled",
    "actual native/service policy references remain live",
    "native training requires healthy natural completion of every game",
    "committed training evidence differs from planned game/report",
    "Shared TestServer did not confirm graceful shutdown and durable storage",
    "Shared TestServer HTTP diagnostic custody is incomplete",
    "Shared TestServer report differs from planned slot order",
    "Shared TestServer report differs from accepted terminal GameId",
    "Shared TestServer slots reused one GameId",
    "shared cohort requires one executed runtime receipt",
    "SAME actual physical receipt capability required",
    "global physical receipt differs from SAME cold original",
})


def exception_facts(error: BaseException) -> Json:
    name = type(error).__name__
    facts: Json = {"exception": name if _CLASS.fullmatch(name) else "BaseException"}
    location = error.__traceback__
    while location is not None:
        frame = location.tb_frame
        module = frame.f_globals.get("__name__")
        if module == "__main__":
            spec = frame.f_globals.get("__spec__")
            if type(spec) is ModuleSpec:
                module = spec.name
        function = frame.f_code.co_name
        if (type(module) is str and len(module) <= 128 and _MODULE.fullmatch(module)
                and len(function) <= 80 and _FUNCTION.fullmatch(function)):
            facts["frame"] = {"module": module, "function": function, "line": location.tb_lineno}
        location = location.tb_next

    if isinstance(error, OSError) and type(error.errno) is int and 0 < error.errno <= 65535:
        facts["errno"] = error.errno
    if type(error) is ContractError and len(error.args) == 1:
        message = error.args[0]
        if type(message) is str and message in _SAFE_MESSAGES:
            facts["message"] = message
    return facts


WRITER_STAGES = frozenset({
    "initialization", "encoding", "group-commit", "post-custody", "contexts", "controls", "inventory", "seal", "idle-close",
})
TERMINAL_CLOSURES = ("natural", "truncated", "aborted", "cancelled", "incomplete", "other")
_HTTP_STATUS = frozenset({"archived", "discarded", "capture_failed", "archive_failed", "cleanup_failed",
                          "stop_unconfirmed", "settlement_unconfirmed"})
_SHUTDOWN = frozenset({"stdin_eof", "exited_before_stop", "terminate", "kill"})
MAX_ACTION_REJECTIONS = 4
_EPISODE = re.compile(r"b[0-9]{6}-p(?:0|[1-9][0-9]{0,5})-seat[01]")
_ACTION_REJECTION_PREFIX = "simulator HTTP 422 diagnostic "
_ACTION_REJECTION_BYTES = 2048
_ACTION_ERRORS = frozenset({"INVALID_ACTION", "INVALID_ACTION_LIMIT_EXCEEDED"})
# Pinned Simulator 2e8435ee912bd0bf0587c33e16fb1172ce4737a7, RejectionCode.
_REJECTION_CODES = frozenset({
    "invalid_phase", "empty_sequence", "artifact_not_owned", "duplicate_artifact",
    "unavailable_artifact", "unverified_rule", "illegal_combination", "illegal_order",
    "invalid_target", "insufficient_resource", "invalid_parameter", "invariant_violation",
    "definition_error", "random_error",
})
_ATTEMPT_FIELDS = ("invalid_attempt_count", "max_invalid_attempts_per_decision")
_REVISION_FIELDS = ("state_revision",)
_REJECTION_DETAILS = frozenset((*_ATTEMPT_FIELDS, *_REVISION_FIELDS, "status", "rejection_code"))


def _numbers(value: Json, keys: tuple[str, ...], *, low: int = 0, high: int = 2**63 - 1) -> Json:
    return {key: field for key in keys if type(field := value.get(key)) is int and low <= field <= high}


def _flags(value: Json, keys: tuple[str, ...]) -> Json:
    return {key: field for key in keys if type(field := value.get(key)) is bool}


def _action_rejection_facts(value: Any) -> Json | None:
    if type(value) is not dict:
        return None
    episode, code, reason = value.get("episode_id"), value.get("code"), value.get("rejection_code")
    status = value.get("http_status")
    if (type(status) is not int or status != 422
            or type(episode) is not str or not _EPISODE.fullmatch(episode)
            or type(code) is not str or code not in _ACTION_ERRORS
            or type(reason) is not str or reason not in _REJECTION_CODES):
        return None
    attempts = _numbers(value, _ATTEMPT_FIELDS, low=1, high=2**32 - 1)
    revision = _numbers(value, _REVISION_FIELDS, high=2**64 - 1)
    if any(field in value and field not in attempts and field not in revision
           for field in (*_ATTEMPT_FIELDS, *_REVISION_FIELDS)):
        return None
    return {"episode_id": episode, "http_status": status, "code": code, "rejection_code": reason, **attempts, **revision}


def action_rejection(episode_id: Any, error: Any) -> Json | None:
    """Read only the bounded, pinned HTTP error DTO from a failed terminal."""
    if (type(episode_id) is not str or not _EPISODE.fullmatch(episode_id)
            or type(error) is not str or len(error) > _ACTION_REJECTION_BYTES
            or not error.startswith(_ACTION_REJECTION_PREFIX)):
        return None
    from gf_common.group_pack import parse_json

    try:
        value = parse_json(error[len(_ACTION_REJECTION_PREFIX):].encode("utf-8"),
                           canonical=False, limit=_ACTION_REJECTION_BYTES)
    except (ValueError, RecursionError):
        return None
    if type(value) is not dict or value.keys() != {"error"}:
        return None
    body = value["error"]
    if type(body) is not dict or body.keys() != {"code", "message", "details"} or type(body["message"]) is not str:
        return None
    details = body["details"]
    if type(details) is not dict or not details.keys() <= _REJECTION_DETAILS:
        return None
    if "status" in details and (type(details["status"]) is not str or details["status"] not in ("active", "aborted")):
        return None
    return _action_rejection_facts({"episode_id": episode_id, "http_status": 422, "code": body["code"], **details})

def _writer_facts(value: Any) -> Json | None:
    if type(value) is not dict:
        return None
    stage, exception = value.get("stage"), value.get("exception")
    if (type(stage) is not str or stage not in WRITER_STAGES
            or type(exception) is not str or not _CLASS.fullmatch(exception)):
        return None
    facts = {"stage": stage, "exception": exception, **_numbers(value, ("errno",), low=1, high=65535)}
    frame = value.get("frame")
    if type(frame) is dict:
        module, function = frame.get("module"), frame.get("function")
        line = _numbers(frame, ("line",), low=1, high=2**31 - 1)
        if (line and type(module) is str and len(module) <= 128 and _MODULE.fullmatch(module)
                and type(function) is str and len(function) <= 80 and _FUNCTION.fullmatch(function)):
            facts["frame"] = {"module": module, "function": function, **line}
    return facts


def _observations(value: Any) -> Json:
    if type(value) is not dict:
        return {}
    observations: Json = {}
    terminal = value.get("terminal")
    if type(terminal) is dict:
        observations["terminal"] = _numbers(terminal, TERMINAL_CLOSURES + (
            "storage_not_accepted", "inference_not_released", "episode_failures", "episode_cleanup_failures",
            "group_health_failures",
        ))
    simulator = value.get("simulator")
    if type(simulator) is dict:
        facts = (_numbers(simulator, ("exit_code",), low=-(2**31), high=2**31 - 1)
                 | _flags(simulator, ("stopped", "log_error", "reap_failure", "budget_overrun")))
        shutdown = simulator.get("shutdown")
        if type(shutdown) is str and shutdown in _SHUTDOWN:
            facts["shutdown"] = shutdown
        observations["simulator"] = facts
    http = value.get("http")
    if type(http) is dict:
        facts = (_numbers(http, ("observed_responses", "observed_error_responses", "transport_errors",
                                 "logged_responses", "logged_error_responses", "raw_bytes", "archive_bytes"))
                 | _flags(http, ("capture_error",)))
        status = http.get("status")
        if type(status) is str and status in _HTTP_STATUS:
            facts["status"] = status
        observations["http"] = facts
    rejections = value.get("action_rejections")
    if type(rejections) is list:
        checked = [rejection for row in rejections[:MAX_ACTION_REJECTIONS]
                   if (rejection := _action_rejection_facts(row)) is not None]
        if checked:
            observations["action_rejections"] = checked
    return observations


def attach_failure_observations(error: BaseException, value: Json) -> None:
    """Keep only allowlisted counts and flags from the failed originals."""
    facts = _observations(value)
    if facts:
        vars(error)["rust_player_failure_observations"] = facts

def failure_facts(error: BaseException, *, operation: Any = None, supervision_id: Any = None,
                  invocation_id: Any = None) -> Json:
    """Detach only allowlisted, bounded facts, including at most one explicit cause."""
    facts = {"kind": "rust-player-failure", **exception_facts(error)}
    if error.__cause__ is not None:
        facts["cause"] = exception_facts(error.__cause__)
    operation_id = None
    if type(operation) is dict:
        operation_type = operation.get("operation_type")
        if type(operation_type) is str and operation_type in _OPERATIONS:
            facts["operation_type"] = operation_type
        run_id = operation.get("run_id")
        if type(run_id) is str and _RUN_ID.fullmatch(run_id):
            facts["run_id"] = run_id
        operation_id = operation.get("operation_id")
    for key, value in (("operation_id", operation_id), ("supervision_id", supervision_id),
                       ("invocation_id", invocation_id)):
        if type(value) is str and _HEX_ID.fullmatch(value):
            facts[key] = value

    saved = vars(error)
    batch = saved.get("rust_player_collection_failure")
    if type(batch) is tuple and len(batch) == 2:
        batch_id, generation = batch
        if (type(generation) is int and 0 <= generation <= 999999
                and type(batch_id) is str and batch_id == f"batch-{generation:06d}"):
            facts.update(batch_id=batch_id, generation=generation)
    if (writer := _writer_facts(saved.get("rust_player_writer_failure"))) is not None:
        facts["writer"] = writer
    observations = _observations(saved.get("rust_player_failure_observations"))
    if observations:
        facts["observations"] = observations
    cancellations = []
    for label, key in (("runtime-cancel", "rust_player_runtime_cancel_error"),
                       ("writer-cancel", "rust_player_writer_cancel_error")):
        secondary = saved.get(key)
        if isinstance(secondary, BaseException):
            safe = exception_facts(secondary)
            cancellations.append({"action": label, **{key: safe[key] for key in ("exception", "errno") if key in safe}})
    if cancellations:
        facts["failed_cleanup"] = cancellations
    return facts
