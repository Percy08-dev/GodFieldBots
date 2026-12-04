"""Closed native evaluation admission, detached child protocol, and artifact custody."""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gf_cli.hpo_evaluation import (
    check_evaluation_execution,
    evaluation_receipt_runtime_fields,
    require_native_evaluation_process,
)
from gf_cli.rust_player_eval_child import _frozen_copy, _require_gpu_admission
from gf_cli.rust_player_native_evaluation import NativeEvaluationProcess
from gf_common.domain import ContractError, canonical, digest
from gf_common.hpo_checkpoint_evaluation import NATIVE_BATCHED_EVALUATION
from gf_common.rust_player import BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE, BUILD_KEYS
from gf_training import hpo_gpu_lease as gpu


def test_eval8_requires_exact_selected_recipe_and_physical_child() -> None:
    link = {"evaluation_id": "eval", "gpu_ticket": "ticket", "game_seeds": ["a", "b"],
            "left_parent": {"inference_sha256": "0" * 64}, "right_parent": None}
    runtime = {"runtime": NATIVE_BATCHED_EVALUATION,
               "inference_recipe": BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE, "formation_wait_ms": 1.0,
               "game_concurrency": 2, "max_batch_size": 2, "evaluation_id": "eval", "gpu_ticket": "ticket",
               "inference_sha256": "0" * 64, "pid": 600, "extension_sha256": "b" * 64,
               "build": {**dict.fromkeys(BUILD_KEYS, "value"), "abi": "cp314-gil", "allocator": "system",
                         "cargo_lock_sha256": "c" * 64, "native_source_sha256": "d" * 64}}
    manifest = {"schema_version": 8, "linkage": link, "config": {"run": {"concurrency": 16},
                "hpo_spec": {"operating": {"checkpoint_evaluation": {"runtime": NATIVE_BATCHED_EVALUATION}},
                             "runtime": {"max_batch_size": 32}}}, "execution_runtime": runtime}
    check_evaluation_execution(manifest, NATIVE_BATCHED_EVALUATION)
    assert evaluation_receipt_runtime_fields(manifest) == {
        "schema_version": 2, "execution_runtime_sha256": digest(runtime),
    }
    with pytest.raises(ContractError):
        check_evaluation_execution(manifest, None)
    with pytest.raises(ContractError):
        check_evaluation_execution(manifest | {"execution_runtime": runtime | {"max_batch_size": 4}},
                                   NATIVE_BATCHED_EVALUATION)

    proof = {"schema_version": 1, "resources": [{"kind": "worker", "outcome": "reaped", "pid": 600}]}
    conditions = {"evaluation_runtime": NATIVE_BATCHED_EVALUATION, "evaluation_native_identity": {
        "extension_sha256": runtime["extension_sha256"], "build": runtime["build"],
    }}
    require_native_evaluation_process(manifest, proof, conditions=conditions)
    with pytest.raises(ContractError, match="extension/build"):
        require_native_evaluation_process(manifest, proof, conditions=conditions | {"evaluation_native_identity": {}})
    with pytest.raises(ContractError, match="reaped"):
        require_native_evaluation_process(manifest, proof | {
            "resources": [proof["resources"][0] | {"pid": 601}],
        }, conditions=conditions)


def test_native_launch_needs_original_locked_open_file_description(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Run the verifier in-process with the same parent PID predicate as after
    # fork. The recorded admission and FLOCK are actual kernel/file effects.
    monkeypatch.setattr(gpu, "_GLOBAL_ROOT", tmp_path / "admission")
    monkeypatch.setattr(os, "getppid", os.getpid)
    with gpu.admit_gpu_job(gpu.JobContext("campaign", "eval", "evaluation", "run", "eval"),
                           global_cuda_bytes=1024**2, max_workers=1) as job:
        assert job._lock.file is not None
        request: dict[str, Any] = {"gpu_lock_fd": job._lock.file.fileno(),
            "gpu_admission_sha256": digest(job._admission), "linkage": {
                "evaluation_id": "eval", "campaign_id": "campaign", "gpu_ticket": job.ticket,
                "left_parent": {"run_id": "run"},
            }}
        _require_gpu_admission(request)
        # Same inode, but a separately opened handle doesn't own FLOCK.
        with ((job._lock.root / "lock").open("rb") as foreign,
                pytest.raises(ContractError, match="inherited GPU job lock")):
            _require_gpu_admission(request | {"gpu_lock_fd": foreign.fileno()})
        with pytest.raises(ContractError, match="admitted evaluation"):
            _require_gpu_admission(request | {"gpu_admission_sha256": "0" * 64})
        job.confirm_termination()


def test_native_child_copies_only_checked_readonly_inference_files(tmp_path: Path) -> None:
    files = {"inference.json": b"manifest", "weights.pt": b"weights"}
    originals = {}
    for name, data in files.items():
        source = tmp_path / name
        source.write_bytes(data)
        originals[name] = {"fd": os.open(source, os.O_RDONLY), "size": len(data),
                           "sha256": hashlib.sha256(data).hexdigest()}
    output = tmp_path / "import"
    _frozen_copy(output, originals, limit=128, deadline=time.monotonic() + 10)
    assert {name: (output / name).read_bytes() for name in files} == files


def test_native_child_rejects_wrong_process_closure() -> None:
    deadline = time.monotonic() + 10
    scope = NativeEvaluationProcess(None, publication_deadline=deadline, retirement_deadline=deadline)
    scope.process = SimpleNamespace(pid=600)  # type: ignore[assignment]
    reply = {"kind": "rust-player-evaluation-child-v1", "request_sha256": "hash", "pid": 601,
             "cleanup_confirmed": True, "manifest_sha256": None, "descriptor_sha256": None,
             "error": "simulator interrupted"}
    with tempfile.TemporaryFile() as file:
        file.write((canonical(reply) + "\n").encode())
        file.flush()
        with pytest.raises(ContractError, match="proof does not match its launch"):
            scope._read(file, 0, progress=None, request_sha256="hash", expected_games=2, archived=0)
    assert not scope._retired


def test_eval_work_deadline_cancels_and_sigterm_during_cleanup_keeps_receipt() -> None:
    import json
    import signal
    import subprocess
    import sys

    # A disposable real child uses the production signal/deadline runner with
    # controlled evaluator work. TERM after the work deadline must not kill
    # the one remaining original cleanup or erase its positive result.
    runner = """
import asyncio
import time
from gf_cli import rust_player_eval_child as module

class BoundedChild:
    def __init__(self, _): pass

    async def collect(self):
        await asyncio.sleep(2)
        raise AssertionError("work outlived its own deadline")

    async def cleanup(self, *, failed):
        print("cleanup:" + str(failed), flush=True)
        await asyncio.sleep(0.25)

module._Child = BoundedChild
now = time.monotonic()
raise SystemExit(asyncio.run(module._run(
    {"publication_deadline": now + 0.05, "cleanup_deadline": now + 1.5})))
"""
    with subprocess.Popen([sys.executable, "-I", "-c", runner],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
        assert process.stdout is not None
        try:
            assert process.stdout.readline().strip() == "cleanup:True"
            process.send_signal(signal.SIGTERM)
            rest, errors = process.communicate(timeout=4)
            assert process.returncode == 1, errors
            reply = json.loads(rest)
            assert reply["cleanup_confirmed"] is True
            assert reply["error"].startswith("TimeoutError")
        finally:
            if process.poll() is None:
                process.kill()


def test_native_report_uses_the_declared_bootstrap_and_marks_unmeasured_metrics() -> None:
    from gf_cli.rust_player_eval_child import _evaluation_report
    from gf_common.domain import EpisodeGroup, EpisodeResult, EpisodeSpec
    from gf_evaluation.evaluation import report

    groups = tuple(EpisodeGroup(f"seed-{pair}", (
        EpisodeSpec(f"{pair}-a", ("mlp", "heuristic"), (19, 20), str(pair), 1),
        EpisodeSpec(f"{pair}-b", ("heuristic", "mlp"), (20, 19), str(pair), 2),
    )) for pair in range(2))
    episodes = [EpisodeResult(spec.episode_id, spec.pair_id, group.seed, spec.policies,
            end_kind="natural", outcome={"win": {"winner": spec.learner_viewer if pair == 0
                else 3 - spec.learner_viewer}}, replay_reconciled=True)
        for pair, group in enumerate(groups) for spec in group.episodes]
    config = {"bootstrap_samples": 3, "bootstrap_seed": 89}
    result = _evaluation_report(episodes, groups, evaluation=config, group_health=[],
        deadline=time.monotonic() + 10, wall_seconds=5.0)
    expected = report(episodes, groups, **config)
    assert result["seed_cluster_ci95"] == expected["seed_cluster_ci95"]
    assert result["seed_cluster_ci95"] != report(episodes, groups)["seed_cluster_ci95"]
    assert all(row["elapsed_seconds"] is None and row["inference_latency_ms"] is None
               for row in result["episodes"])


def test_conditions_identify_native_route_and_original_wheel_without_altering_fresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gf_cli import hpo
    from gf_cli import rust_player_native_evaluation as native
    from gf_cli.hpo_config import campaign_config
    from gf_common import card_instance
    from gf_models import arrays
    from gf_simulator_client.card_instance_runtime import CardInstanceRuntimeEvidence
    from gf_training import ppo_run
    from tests.test_hpo_checkpoint_config import _model5_fresh_evaluation_campaign

    monkeypatch.setattr(CardInstanceRuntimeEvidence, "preflight", lambda self: {
        "schema_version": 2, "binary": {"sha256": "a" * 64}, "source": {"revision": "x", "dirty": False},
    })
    monkeypatch.setattr(card_instance, "reviewed_specs", lambda *args: {})
    monkeypatch.setattr(arrays, "sha256", lambda *args: "b" * 64)
    monkeypatch.setattr(ppo_run, "source_identity", lambda *args: {})
    identity = {"extension_sha256": "c" * 64, "build": {"abi": "cp314-gil"}}
    checked_audit: list[bool] = []

    def binary_identity(*, require_saved_audit: bool = False):
        checked_audit.append(require_saved_audit)
        return identity

    monkeypatch.setattr(native, "native_evaluation_identity", binary_identity)
    raw = _model5_fresh_evaluation_campaign()
    fresh = hpo._conditions(campaign_config(raw, origin=tmp_path))
    assert fresh["evaluation_runtime"] is None
    assert not {"native_identity", "evaluation_native_identity"} & fresh.keys()
    raw["operating"]["checkpoint_evaluation"]["runtime"] = NATIVE_BATCHED_EVALUATION
    selected = hpo._conditions(campaign_config(raw, origin=tmp_path))
    assert selected["evaluation_runtime"] == NATIVE_BATCHED_EVALUATION
    from gf_cli.hpo_evaluation import ParentInspection, _parent_conditions

    inspected = ParentInspection({"identity": selected["producer_identity"] | {
            "integration": selected["integration_identity"], "preprocessing": {"backend": "python"}},
        "execution": {"inference": {"binding": selected["inference_binding"],
                                    "cuda_visible_devices": selected["cuda_visible_devices"]}}},
        (), {})
    _parent_conditions(inspected, {"conditions": selected})
    assert selected["evaluation_native_identity"] == identity and "native_identity" not in selected
    raw["operating"]["checkpoint_evaluation"]["audit_workers"] = 8
    assert hpo._conditions(campaign_config(raw, origin=tmp_path)) == selected
    assert checked_audit == [False, True]


def test_native_child_retirement_attempts_later_independent_owners(tmp_path: Path) -> None:
    import asyncio

    from gf_cli.rust_player_eval_child import _Child

    child = _Child({"cleanup_deadline": time.monotonic() + 10})
    events = []

    async def broken_simulator() -> None:
        events.append("simulator")
        raise OSError("simulator retirement unconfirmed")

    child.matches = SimpleNamespace(servers={0: SimpleNamespace(stopped=False, stop=broken_simulator)},
                                   _pending_http={})
    child.runtime = SimpleNamespace(cancel=lambda _: None, join=lambda: events.append("inference"))
    child.writer = SimpleNamespace(_thread=SimpleNamespace(is_alive=lambda: True), cancel=lambda _: None,
                                   close=lambda: events.append("writer"), close_unclaimed_training=lambda: None,
                                   staging_input_retired=lambda: True)
    child.pending = SimpleNamespace(close=lambda: events.append("pending seal"))
    child.work = tmp_path
    with pytest.raises(OSError, match="simulator retirement unconfirmed"):
        asyncio.run(child.cleanup(failed=True))
    assert events == ["simulator", "inference", "writer", "pending seal"]
    assert tmp_path.is_dir()


def test_native_evaluation_preflight_refuses_wheel_without_pair_scheduler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gf_cli.rust_player_native_evaluation import native_evaluation_identity
    from gf_training import native_backend

    monkeypatch.setattr(native_backend, "load_native", lambda: SimpleNamespace(PlayerRuntime=object))
    with pytest.raises(ContractError, match="lacks the evaluation pair scheduler"):
        native_evaluation_identity()



@pytest.mark.parametrize(('marker', 'callable_audit'), [
    (None, True), ('eval8-pair-audit-v1', False), ('old-audit', True), ('eval8-pair-audit-v1', True),
])
def test_selected_native_evaluation_requires_the_saved_audit_abi(
    monkeypatch: pytest.MonkeyPatch, marker: str | None, callable_audit: bool,
) -> None:
    from gf_cli.rust_player_native_evaluation import native_evaluation_identity
    from gf_training import native_backend

    native = SimpleNamespace(
        PlayerRuntime=SimpleNamespace(_start_evaluation_pairs=lambda: None),
        build_info=lambda: [('card_instance_eval8_audit', marker)],
        audit_eval8_pairs=(lambda: b'[]') if callable_audit else None,
    )
    monkeypatch.setattr(native_backend, 'load_native', lambda: native)
    monkeypatch.setattr(native_backend, 'binary_identity', lambda module: {'same_binary': module is native})
    assert native_evaluation_identity() == {'same_binary': True}
    if marker == 'eval8-pair-audit-v1' and callable_audit:
        assert native_evaluation_identity(require_saved_audit=True) == {'same_binary': True}
    else:
        with pytest.raises(ContractError, match='Eval8 pair audit capability'):
            native_evaluation_identity(require_saved_audit=True)
