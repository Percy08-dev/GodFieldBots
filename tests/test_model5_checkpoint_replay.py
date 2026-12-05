import json
import struct
import time

import numpy as np
import pytest

from gf_common.domain import digest
from tools.model5_checkpoint_trace import collections, cuda_trace, evaluation_handoffs


def test_numeric_replay_uses_owned_inputs_and_ordered_native_settlement():
    import gf_native

    ordinary = gf_native.PlayerInferenceDispatcher(2, 2, 0, "test")
    isolated = gf_native.PlayerInferenceDispatcher._new_numeric_replay(2, 2, 0, "test", True)
    deadline = time.monotonic() + 10
    scope = b'{"phase":"collection"}'
    isolated.measurement_begin(scope)
    first, second = "a" * 64, "b" * 64

    def identity(game, checkpoint):
        return json.dumps({"run": "run", "trial": "trial", "game": game, "player": 1, "epoch": 0,
                           "request": 0, "revision": 1, "checkpoint": checkpoint, "deadline": deadline}).encode()

    kinds = np.array([2], dtype=np.int64)
    row = {"kinds": kinds, "interval_numerics": np.empty((0, 2), dtype=np.float32)}
    with pytest.raises(ValueError, match="isolated replay dispatcher"):
        ordinary._enqueue_numeric_replay(identity("first", first), row, 0, 0, [0, 0], 17)
    tokens = [isolated._enqueue_numeric_replay(identity(game, checkpoint), row, 0, 0, [0, 0], 17)
              for game, checkpoint in (("first", first), ("second", second))]
    kinds[0] = 11
    for checkpoint, token in zip((first, second), tokens, strict=True):
        batch = isolated.next_work(deadline)
        (actual,) = batch["rows"]
        assert json.loads(actual["identity"])["checkpoint"] == checkpoint
        assert actual["inputs"]["kinds"].tolist() == [2]
        assert isolated.submit_rows(batch["batch_id"], [{
            "identity": actual["identity"], "runtime": "test", "logs": np.zeros(1, dtype=np.float32),
            "value": 0.0, "sample": 0, "next_state": b"test",
        }]) == [True]
        assert isolated.wait_result(token, deadline)["sample"] == 0
    metrics = json.loads(isolated.measurement_end(scope))["native_checkpoint_queues"]
    assert metrics["shared_depth_peak"] is None
    assert set(metrics["checkpoints"]) == {first, second}
    assert all(q["depth_peak"] == q["wait"]["count"] == 1 for q in metrics["checkpoints"].values())
    isolated.close()
    ordinary.close()


def test_cuda_trace_counts_physical_kernel_overlap_and_scoped_host_ops(tmp_path):
    def span(category, start, end, *, stream=0):
        return {"ph": "X", "cat": category, "ts": start, "dur": end - start,
                "name": "gf-replay-score-production-w8",
                "args": {"device": 0, "context": 1, "stream": stream}}

    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"traceEvents": [
        span("kernel", 1, 6, stream=5), span("kernel", 3, 8, stream=6),
        span("kernel", 2, 4, stream=5), span("cpu_op", 5, 9), span("user_annotation", 0, 9),
    ]}))
    report = cuda_trace(path)
    assert report["cuda_busy"] == 7
    assert report["cross_stream_kernel_overlap"] == 3
    assert report["cuda_activity_at_aten_host_op"] == 3
    assert report["native_host_annotations"]["gf-replay-score-production-w8"]["cuda_activity_overlap"] == 7


def test_collection_trace_reports_lifecycle_and_leaves_missing_natural_end_unsampled(tmp_path):
    path = tmp_path / "rust-player-phase-metrics-v1-1.json"
    path.write_text(json.dumps({"scope": {"batch_id": "one"}, "complete": True, "collection_sealed_ns": 20,
        "native_game_lifecycle": {
            "first": {"admitted_ns": 1, "joined_ns": 2, "terminal_ns": 5, "terminal_storage_ack_ns": 6},
            "failed": {"admitted_ns": 10, "joined_ns": 11, "play_ended_ns": 12},
        }}))
    (report,) = collections(tmp_path)
    assert report["terminal_to_game_ack"]["samples"] == 1
    assert report["terminal_to_next_join_observed"]["mean_seconds"] == 6e-9
    assert report["game_ack_to_next_admission_observed"]["mean_seconds"] == 4e-9
    assert report["last_terminal_to_seal_seconds"] == 15e-9


def test_evaluation_handoff_uses_same_invocation_after_positive_retirement(tmp_path):
    parked = {"evaluation_id": "here", "run_id": "run", "invocation_id": "original", "generation": 2}
    retired = {"boundary_sha256": digest(parked), "retired_monotonic_bits": struct.pack(">d", 2.).hex(),
        "started_monotonic_bits": struct.pack(">d", 1.).hex(),
        "result": {"error": None, "cleanup_confirmed": True}, "evaluator_retirement": {"descendants_reaped": True}}
    resumed = {"boundary_sha256": digest(parked), "retirement_sha256": digest(retired)}
    for kind, record in (("park", parked), ("evaluation", retired), ("resume", resumed)):
        (tmp_path / f"live-{kind}-here.json").write_text(json.dumps(record))
    rows = [{"collection": {"run_id": "run", "invocation_id": invocation, "batch_id": batch},
             "first_admission_monotonic_ns": timing} for invocation, batch, timing in (
        ("original", "before", 1_999_999_999), ("different", "unrelated", 2_000_000_001),
        ("original", "actual", 2_250_000_000),
    )]
    (report,) = evaluation_handoffs(tmp_path, rows)
    assert report["supervised_evaluation_seconds"] == 1.
    assert report["next_collection_batch_id"] == "actual"
    assert report["retirement_to_next_game_admission_seconds"] == 0.25
