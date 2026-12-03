"""Bounded diagnostic facts for authenticated supervised host failures."""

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
_PHASES = ("host", "cold", "campaign-return")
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


def _exception_facts(error: BaseException) -> Json:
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


def failure_detail(error: BaseException, *, control: Any = None, phase: str | None = None,
                   stage: str = "primary") -> Json:
    """Copy only the diagnostic projection from the caught error and host owner."""
    facts = {"kind": "rust-player-failure", **_exception_facts(error)}
    if type(stage) is str and stage in ("primary", "control-close"):
        facts["stage"] = stage
    if error.__cause__ is not None:
        facts["cause"] = _exception_facts(error.__cause__)

    if type(phase) is str and phase in ("session", "training"):
        phase = "host"
    if type(phase) is str and phase in _PHASES:
        facts["bootstrap_phase"] = phase
    operation = getattr(control, "operation", None)
    if type(operation) is dict:
        operation_type = operation.get("operation_type")
        if type(operation_type) is str and operation_type in _OPERATIONS:
            facts["operation_type"] = operation_type
        run_id = operation.get("run_id")
        if type(run_id) is str and _RUN_ID.fullmatch(run_id):
            facts["run_id"] = run_id
    for record, key in ((operation, "operation_id"), (getattr(control, "launch", None), "supervision_id"),
                        (getattr(control, "_envelope", None), "invocation_id")):
        if type(record) is dict:
            value = record.get(key)
            if type(value) is str and _HEX_ID.fullmatch(value):
                facts[key] = value

    batch = vars(error).get("rust_player_collection_failure")
    if type(batch) is tuple and len(batch) == 2:
        batch_id, generation = batch
        if (type(generation) is int and 0 <= generation <= 999999
                and type(batch_id) is str and batch_id == f"batch-{generation:06d}"):
            facts.update(batch_id=batch_id, generation=generation)
    return facts
