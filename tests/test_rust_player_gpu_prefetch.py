"""GPU input staging shares the original eager packing and admission."""

from __future__ import annotations

import json

import numpy as np
import pytest

from gf_common.domain import ContractError
from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as LAYOUT
from gf_models.rust_player_batch import (
    BatchEstimate,
    BatchGeometry,
    BatchInputs,
    BatchShape,
    pack_native_rows,
)
from tests.test_rust_player_inference import control, native_row


def _rows():
    dispatcher, _, batch = native_row(control(0))
    try:
        return batch["rows"]
    finally:
        dispatcher.close()


def _estimate(shape):
    inputs = BatchInputs.compile(shape, positions=18, layout=LAYOUT)
    return BatchEstimate(inputs, sum(inputs.bank_bytes) + 256, max(inputs.bank_bytes))


def test_pack_directly_into_reusable_bank_clears_short_rows_and_dummies():
    rows = _rows()
    inputs = _estimate(BatchShape(4, 64, 16)).inputs
    baseline = pack_native_rows(rows, inputs, pooling=True)
    backings = {dtype: np.full(size + 5, 97, dtype=dtype) for dtype, size in inputs.sizes.items()}
    views = {dtype: backing[: inputs.sizes[dtype]] for dtype, backing in backings.items()}
    rebuilt = pack_native_rows(rows, inputs, pooling=True, banks=views)
    assert rebuilt.banks is views
    for dtype, bank in baseline.banks.items():
        np.testing.assert_array_equal(rebuilt.banks[dtype], bank)
        assert np.all(backings[dtype][-5:] == dtype.type(97))


def test_stage_reservation_is_optional_and_accounts_for_two_complete_banks():
    from gf_models._rust_player_prefetch import prefetched_bank_sizes

    geometry = BatchGeometry(4, 4096, 32, candidate_floor=64, event_floor=16)
    frequent = geometry.shape(3, 4)
    estimate = _estimate(frequent)
    cost = 2 * estimate.input_bytes
    plans = {"A": (geometry, {frequent: (estimate, 0)})}
    assert prefetched_bank_sizes(plans, cost - 1) is None
    assert prefetched_bank_sizes(plans, cost) == estimate.inputs.sizes
    assert prefetched_bank_sizes({"A": (geometry, {})}, cost) is None


def test_device_budget_counts_residency_once_and_subtracts_only_consumed_bank_bytes():
    from gf_models.rust_player_device import CudaCheckpointProfile, RustPlayerDeviceAccount
    from gf_models.structured_config import InferenceBindingV2, ModelConfigV5

    profile = CudaCheckpointProfile(ModelConfigV5(), InferenceBindingV2(), layout=LAYOUT)
    account = RustPlayerDeviceAccount(
        global_bytes=profile.model.resources.cuda_context_bytes
        + profile.model.resources.workspace_bytes
        + 1500,
        learner_device="cpu",
        serving_device="cuda:0",
        learner_profile=profile,
        admitted_profiles=(profile,),
    )
    account.reserve_sequence_collection(cache_bytes=100, pending_bytes=50, transfer_bytes=400)
    assert account.serving_tensor_allowance() == 950
    with pytest.raises(ContractError, match="residency changed"):
        account.begin_batch(1000, owner=object())
    group = account.begin_batch(1140, owner=object(), resident_input_bytes=190)
    assert group.storage_bytes == 950
    group.complete()
    account.clear_sequence_collection()
    assert account.serving_tensor_allowance() == 1500


class BankRecorder:
    def __init__(self, compatible=True):
        self.staged = None
        self.compatible = lambda _: compatible

    def stage(self, torch, group, estimate, rows):
        self.staged = group, estimate, [row["number"] for row in rows]
        return self.staged


def _group_row(checkpoint, candidates, events, number):
    return {
        "identity": json.dumps({"checkpoint": checkpoint}).encode(),
        "candidate_count": candidates,
        "event_length": events,
        "number": number,
    }


def test_prefetch_preserves_first_group_order_and_declines_scalar_or_partial():
    from gf_models.rust_player import RustPlayerInference

    geometry = BatchGeometry(4, 128, 32, candidate_floor=64, event_floor=16)
    first = geometry.shape(4, 8)
    other = geometry.shape(77, 4)
    first_est, other_est = _estimate(first), _estimate(other)
    service = RustPlayerInference.__new__(RustPlayerInference)
    service._gpu_input_lookahead = BankRecorder()
    service._sequence_groups = {
        "A": (geometry, {first: (first_est, 0)}),
        "B": (geometry, {other: (other_est, 0)}),
    }
    rows = [
        _group_row("A", 3, 4, 1),
        _group_row("B", 77, 4, 2),
        _group_row("A", 5, 8, 3),
        _group_row("A", 7, 9, 4),
    ]
    batch = {"rows": rows}
    service.stage_gpu_prefetch(batch)
    assert service._gpu_input_lookahead.staged == (("A", first), first_est, [1, 3, 4])
    assert batch["_staged_inputs"] == service._gpu_input_lookahead.staged
    service._gpu_input_lookahead = BankRecorder()
    for incomplete in (rows[:-1], [*rows[:-1], _group_row("A", 90, 31, 4)]):
        batch = {"rows": incomplete}
        service.stage_gpu_prefetch(batch)
        assert "_staged_inputs" not in batch
        assert service._gpu_input_lookahead.staged is None


def test_actual_cuda_stage_uses_pinned_inputs_distinct_stream_and_waits_for_copy():
    import torch

    from gf_models._rust_player_prefetch import CudaInputLookahead

    if not torch.cuda.is_available():
        pytest.skip("actual CUDA required")
    shape = BatchShape(4, 64, 16)
    estimate = _estimate(shape)
    rows = _rows()
    owner = CudaInputLookahead(estimate.inputs.sizes, device="cuda:0")
    owner.allocate(torch)
    assert owner.stream != torch.cuda.current_stream("cuda:0")
    assert all(value.is_pinned() for bank in owner.banks for value in bank.host.values())
    stage = owner.stage(torch, ("A", shape), estimate, rows)
    expected = pack_native_rows(rows, estimate.inputs, pooling=True).transfer(
        device="cpu", roots={}
    )
    actual = stage.wait_inputs(torch, device="cuda:0")
    for name, values in expected.items():
        assert torch.equal(actual[name].cpu(), values)
    assert stage.ready()


@pytest.mark.parametrize(
    ("games", "seats", "max_pending_rows"),
    [(6, 12, 6), (16, 6, 6), (16, 18, 8)],
)
def test_live_reply_overlap_reserves_only_extra_rows_without_changing_baseline_geometry(
    monkeypatch, games, seats, max_pending_rows
):
    from gf_models._rust_player_prefetch import CudaInputLookahead
    from gf_models.rust_player_sequence import pending_step_bytes, temporal_scratch
    from tests.test_model5_w8_inference_mode import _service

    service = _service(monkeypatch, "cuda:0", (8,))
    account = service.device_account
    model = service.registry.networks["0"].config
    rows = 4
    scope = {"game_concurrency": games, "max_batch_size": rows, "scheduled_sequence_seats": seats}
    service.bind_collection(("0",), **scope)
    baseline = service._sequence_groups.copy()
    fixed = account.host_fixed_bytes + account._sequence_cache_bytes
    per_pending = pending_step_bytes(model)
    assert account._sequence_pending_bytes == rows * per_pending
    geometry, shapes = baseline["0"]
    group_scratch, _ = temporal_scratch(model, rows=rows, position=0, grouped=True)
    baseline_peak = max(estimate.peak_bytes for estimate, _ in shapes.values()) + group_scratch
    transfer_bytes = 2 * shapes[geometry.shape(64, 16)][0].input_bytes
    stage_only = fixed + baseline_peak + rows * per_pending + transfer_bytes
    with_overlap = fixed + baseline_peak + max_pending_rows * per_pending + transfer_bytes
    service.end_collection()

    allocations = []
    monkeypatch.setattr(
        CudaInputLookahead, "allocate", lambda self, _: allocations.append(self.sizes)
    )
    service.enable_gpu_prefetch()
    for limit, expected_stage, expected_overlap, expected_rows in (
        (stage_only - 1, False, False, rows),
        (with_overlap - 1, True, False, rows),
        (with_overlap, True, True, max_pending_rows),
    ):
        account.global_bytes = limit
        before_allocations = len(allocations)
        service.bind_collection(("0",), **scope)
        assert service._sequence_groups == baseline
        assert (len(allocations) > before_allocations) is expected_stage
        assert service.gpu_reply_overlap_enabled is expected_overlap
        assert account._sequence_pending_bytes == expected_rows * per_pending
        assert account._sequence_transfer_bytes == (transfer_bytes if expected_stage else 0)
        service.end_collection()
        assert not service.gpu_reply_overlap_enabled
        assert not account._sequence_pending_bytes and not account._sequence_transfer_bytes


def test_failed_bank_allocation_keeps_custody_until_a_successful_joined_fence(monkeypatch):
    from types import SimpleNamespace

    import torch

    from gf_models._rust_player_prefetch import CudaInputLookahead
    from tests.test_model5_w8_inference_mode import _service

    service = _service(monkeypatch, "cuda:0", (8,))
    account = service.device_account
    service.enable_gpu_prefetch()

    def partial_allocation(owner, _torch):
        owner.banks[0].host[np.dtype(np.float32)] = object()
        raise RuntimeError("bank allocation failed")

    monkeypatch.setattr(CudaInputLookahead, "allocate", partial_allocation)
    with pytest.raises(RuntimeError, match="bank allocation failed"):
        service.bind_collection(
            ("0",), game_concurrency=8, max_batch_size=4, scheduled_sequence_seats=8
        )
    assert service._gpu_input_lookahead.banks[0].host
    assert account._sequence_transfer_bytes
    assert account._active.state == "FAILED_HELD"
    assert not service.gpu_reply_overlap_enabled

    def failing_fence(_device):
        raise RuntimeError("device fence failed")

    dispatcher = SimpleNamespace(checkpoint_references=dict)
    monkeypatch.setattr(torch.cuda, "synchronize", failing_fence)
    with pytest.raises(RuntimeError, match="device fence failed"):
        service.settle_joined_sequence_service(dispatcher=dispatcher)
    assert service._gpu_input_lookahead.banks[0].host
    assert account._sequence_transfer_bytes

    monkeypatch.setattr(torch.cuda, "synchronize", lambda _: None)
    service.settle_joined_sequence_service(dispatcher=dispatcher)
    assert service._gpu_input_lookahead is None
    assert not account._sequence_transfer_bytes
    assert account._active is None


def test_actual_cuda_prefetched_model5_group_matches_eager_value_sampling_and_history():
    import time
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace

    import gf_native
    import torch

    from gf_common.domain import canonical
    from gf_common.rust_player import BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE
    from gf_models.rust_player import RustPlayerInference
    from gf_models.rust_player_device import CudaCheckpointProfile, RustPlayerDeviceAccount
    from gf_models.structured_config import InferenceBindingV2, ModelConfigV5
    from gf_models.structured_network import make_network
    from tests.test_rust_player_batch_inference import _assert_same

    if not torch.cuda.is_available():
        pytest.skip("actual CUDA required")
    model = ModelConfigV5()
    model = replace(model, event=replace(model.event, max_interval=16))
    binding = InferenceBindingV2(max_candidates=64)
    profile = CudaCheckpointProfile(model, binding, layout=LAYOUT)
    account = RustPlayerDeviceAccount(
        global_bytes=2 * 1024**3,
        learner_device="cpu",
        serving_device="cuda:0",
        learner_profile=profile,
        admitted_profiles=(profile,),
    )
    service = RustPlayerInference(
        device="cuda:0",
        cache_entries=2,
        cache_weight_bytes=64 * 1024**2,
        visibility="0",
        device_account=account,
        inference_recipe=BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE,
    )
    checkpoint = "a" * 64
    service.publish(make_network(model, 17, binding, layout=LAYOUT), checkpoint)
    service.enable_gpu_prefetch()
    service.bind_collection(
        (checkpoint,), game_concurrency=8, max_batch_size=4, scheduled_sequence_seats=8
    )

    dispatcher = gf_native.PlayerInferenceDispatcher(4, 4, 0.0, service.runtime)
    try:
        for index, case in enumerate((0, 2, 0, 3)):
            dispatcher.enqueue(canonical(control(case, game=f"game-{index}", request=0)).encode())
        batch = dispatcher.next_batch(time.monotonic() + 2)
        for row in batch["rows"]:
            row["event_start"], row["event_end"] = 0, row["event_length"]
        expected, original_pending = service.evaluate_sequence(batch)
        del original_pending
        with ThreadPoolExecutor(max_workers=1) as exporter:
            exporter.submit(service.stage_gpu_prefetch, batch).result()
        assert batch["_staged_inputs"].group == (checkpoint, BatchShape(4, 64, 16))
        actual, pending = service.evaluate_sequence(batch)
        for candidate, baseline in zip(actual, expected, strict=True):
            _assert_same(candidate, baseline)
        service.accept_sequence(pending, [True, False, True, False])
        assert {key[2]: seat.position for key, seat in service._sequence.seats.items()} == {
            "game-0": 1,
            "game-2": 1,
        }
        for game in ("game-0", "game-2"):
            service.retire_sequence_game(("run", "trial", game))
        del batch["_staged_inputs"], pending
        service.end_collection()
        assert not account._sequence_transfer_bytes
    finally:
        dispatcher.close()
