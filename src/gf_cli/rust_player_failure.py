"""Bounded diagnostic facts for authenticated supervised host failures."""

from __future__ import annotations

from typing import Any

from gf_common.domain import Json
from gf_common.rust_player_failure import failure_facts

_PHASES = ("host", "cold", "campaign-return")


def failure_detail(error: BaseException, *, control: Any = None, phase: str | None = None,
                   stage: str = "primary") -> Json:
    """Copy only the diagnostic projection from the caught error and host owner."""
    launch, envelope = getattr(control, "launch", None), getattr(control, "_envelope", None)
    facts = failure_facts(error, operation=getattr(control, "operation", None),
        supervision_id=launch.get("supervision_id") if type(launch) is dict else None,
        invocation_id=envelope.get("invocation_id") if type(envelope) is dict else None)
    if type(stage) is str and stage in ("primary", "control-close"):
        facts["stage"] = stage
    if type(phase) is str and phase in ("session", "training"):
        phase = "host"
    if type(phase) is str and phase in _PHASES:
        facts["bootstrap_phase"] = phase
    return facts
