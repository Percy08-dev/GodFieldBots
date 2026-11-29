"""The W8 CUDA serving mode stays inside the admitted sequence's Torch scope."""

import json
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest

from gf_common.rust_player import (
    BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE,
    BATCHED_TORCH_SEQUENCE_INFERENCE,
)
from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as LAYOUT
from gf_models import rust_player
from gf_models.rust_player_device import CudaCheckpointProfile, RustPlayerDeviceAccount
from gf_models.rust_player_sequence import grouped_step
from gf_models.structured_config import InferenceBindingV2, ModelConfigV5, temporal_frame_width

torch = pytest.importorskip("torch")


def _service(monkeypatch, device, windows, recipe=BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE):
    profiles = {}
    networks = {}
    default = ModelConfigV5()
    for index, width in enumerate(windows):
        checkpoint = str(index)
        model = replace(
            default,
            event=replace(default.event, max_interval=32),
            temporal=replace(default.temporal, window_size=width),
        )
        binding = InferenceBindingV2(device=device, max_candidates=128)
        profiles[checkpoint] = CudaCheckpointProfile(model, binding, layout=LAYOUT)
        networks[checkpoint] = SimpleNamespace(
            config=model,
            binding=binding,
            frame_projection=SimpleNamespace(weight=torch.empty(1)),
            _mix_temporal_window=lambda window: window.sum(dim=(1, 2)),
        )

    account = None
    if device == "cuda:0":
        account = RustPlayerDeviceAccount(
            global_bytes=2 * 1024**3,
            learner_device="cpu",
            serving_device=device,
            learner_profile=profiles["0"],
            admitted_profiles=tuple(profiles.values()),
        )
        for checkpoint, profile in profiles.items():
            account.observe_cache(checkpoint, profile, {})
    monkeypatch.setattr(
        "gf_models.shared_registry.make_registry", lambda **_: SimpleNamespace(networks=networks),
    )
    monkeypatch.setattr(rust_player, "_preserve_global_rng", nullcontext)
    monkeypatch.setattr(rust_player, "sampling_runtime_identity", lambda: "test-runtime")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _: None)
    return rust_player.RustPlayerInference(
        device=device,
        cache_entries=len(networks),
        cache_weight_bytes=64 * 1024**2,
        inference_recipe=recipe,
        device_account=account,
    )


def _row(*, player=1, request=0):
    return {
        "identity": json.dumps({
            "run": "run", "trial": "trial", "game": "game", "epoch": 0, "player": player,
            "checkpoint": "0", "request": request, "revision": request,
        }),
        "event_start": 0,
        "event_end": 0,
        "event_length": 0,
        "candidate_count": 1,
        "assembly_seconds": 0,
    }


@pytest.mark.parametrize("batch_size", [1, 2])
def test_w8_cuda_scores_and_reuses_accepted_history_in_inference_mode(monkeypatch, batch_size):
    service = _service(monkeypatch, "cuda:0", (8,))
    network = service.registry.networks["0"]
    features = temporal_frame_width(network.config, layout=LAYOUT)
    calls = []

    def score(path, steps):
        assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
        calls.append(path)
        current = torch.stack([
            torch.full((features,), float(step.revision + 1)) for step in steps
        ])
        context = grouped_step(network, current, steps)
        return [{"value": item.item()} for item in context]

    def scalar(row, checkpoint, step):
        return score("scalar", [step])[0]

    def group(rows, checkpoint, estimate, *, steps, temporal_bytes):
        return score("group", steps)

    monkeypatch.setattr(service, "_evaluate_row", scalar)
    monkeypatch.setattr(service, "_evaluate_group", group)
    service.bind_collection(
        ("0",), game_concurrency=2, max_batch_size=batch_size, scheduled_sequence_seats=2,
    )
    rows = [_row(), _row(player=2)][:batch_size]
    with torch.enable_grad():
        answers, pending = service.evaluate_sequence({
            "runtime": service.runtime, "rows": rows,
        })
        assert not torch.is_inference_mode_enabled() and torch.is_grad_enabled()
        assert answers == [{"value": features}] * batch_size
        assert all(step.projected.is_inference() for step in pending)
        service.accept_sequence(pending, [True, False][:batch_size])
        assert len(service._sequence.seats) == 1

        answers, pending = service.evaluate_sequence({
            "runtime": service.runtime, "rows": [_row(request=1)],
        })
        assert not torch.is_inference_mode_enabled() and torch.is_grad_enabled()
        assert answers == [{"value": 3 * features}]
        service.accept_sequence(pending, [True])
    assert calls == ["scalar" if batch_size == 1 else "group"] * 2

    service.retire_sequence_game(("run", "trial", "game"))
    service.end_collection()
    assert not service._sequence_inference_mode


@pytest.mark.parametrize(("device", "windows", "recipe", "checkpoints"), [
    ("cpu", (8,), BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE, ("0",)),
    ("cuda:0", (4,), BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE, ("0",)),
    ("cuda:0", (8, 16), BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE, ("0", "1")),
    ("cuda:0", (8,), BATCHED_TORCH_SEQUENCE_INFERENCE, ("0",)),
    ("cuda:0", (8,), BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE, ()),
    ("cuda:0", (8,), BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE, None),
])
def test_other_sequence_scopes_keep_no_grad(monkeypatch, device, windows, recipe, checkpoints):
    service = _service(monkeypatch, device, windows, recipe)

    def scalar(row, checkpoint, step):
        assert not torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
        return {"scored": True}

    monkeypatch.setattr(service, "_evaluate_row", scalar)
    if checkpoints is not None:
        service.bind_collection(
            checkpoints,
            game_concurrency=2,
            max_batch_size=1,
            scheduled_sequence_seats=2,
        )
    with torch.enable_grad():
        answers, _ = service.evaluate_sequence({"runtime": service.runtime, "rows": [_row()]})
        assert answers == [{"scored": True}]
        assert not torch.is_inference_mode_enabled() and torch.is_grad_enabled()
