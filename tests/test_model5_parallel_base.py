"""Current Model5 selector, bounded history and equivalent packed execution."""

import copy
import os
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from gf_common.domain import ContractError
from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as LAYOUT
from gf_common.structured_tokens import CandidateTokens, FrameTokens
from gf_models.hpo_config import model_config_v5, model_defaults_v5
from gf_models.structured_config import (
    InferenceBindingV2,
    dimensions,
    parameter_shapes,
    recorded_token_signature,
    temporal_window_size,
)

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("width", [1, 4, 8, 16, 32])
def test_only_parallel_model5_provides_window_geometry(width):
    base = model_defaults_v5()
    assert base.temporal.kind == "parallel-window-mlp"
    model = replace(base, temporal=replace(base.temporal, window_size=width))
    assert model_config_v5(asdict(model), layout=LAYOUT) == model
    assert temporal_window_size(model) == width
    assert dimensions(model, layout=LAYOUT)["frame"] == 1539
    assert parameter_shapes(model, layout=LAYOUT)["frame_projection.weight"] == (192, width * 1539)


@pytest.mark.parametrize("kind, event", [
    ("mlp", "position-mlp-pooling"), ("temporal-mlp", "gru"),
    ("temporal-mlp", "position-mlp-pooling"), ("flatten-temporal-mlp", "position-mlp-pooling"),
    ("linear-compressed-temporal-mlp", "position-mlp-pooling"),
    ("packed-feature-mlp", "position-feature-pooling"), ("joint-window-mlp", "position-feature-pooling"),
])
def test_legacy_model5_descriptors_are_rejected(kind, event):
    base = model_defaults_v5()
    model = replace(base, temporal=replace(base.temporal, kind=kind), event=replace(base.event, kind=event))
    with pytest.raises(ContractError, match="parallel-window-mlp"):
        model_config_v5(asdict(model), layout=LAYOUT)


def _dynamic_event_summary(network, operands):
    """The withdrawn T path generated coefficients from each physical E."""
    interval = operands["interval_numerics"]
    count = operands["event_lengths"][:, None].to(interval.dtype)
    if interval.shape[1] == 0:
        return interval.new_zeros((len(interval), 261))
    order = torch.arange(interval.shape[1], device=interval.device, dtype=interval.dtype)
    valid = order < count
    mean = valid.to(interval.dtype) / count.clamp_min(1)
    position = (2 * order / (count - 1).clamp_min(1) - 1).masked_fill(count <= 1, 0)
    coeff = torch.stack((mean, mean * position), dim=1)
    bits = network._packed_category_bits[operands["interval_categories"]].flatten(-2)
    values = torch.cat((interval.asinh(), operands["interval_present"], bits), dim=-1)
    values = values.masked_fill(~valid[..., None], 0)
    return torch.cat((torch.bmm(coeff, values).flatten(1), count.asinh()), dim=-1)


def _raw_inputs(model, event_lengths):
    state_width = len(LAYOUT.state_numeric_fields)
    card_width = len(LAYOUT.card_numeric_fields)
    event_width = len(LAYOUT.event_numeric_fields)
    card_categories = len(LAYOUT.card_categories)
    recipe = recorded_token_signature(model, layout=LAYOUT)
    frames = []
    end = 0
    for i, events in enumerate(event_lengths):
        start, end = end, end + events
        frames.append(FrameTokens(
            frame_hash=f"test-frame-{i}",
            recipe_signature=recipe,
            aggregate_window=model.event.aggregate_window,
            actor=1,
            episode="test-own-window",
            revision=2 * i,
            event_start=start,
            event_end=end,
            state_numerics=(i + 1,) + (0,) * (state_width - 1),
            state_present=(True,) + (False,) * (state_width - 1),
            state_categories=(1,) * len(LAYOUT.state_categories),
            state_category_present=(False,) * len(LAYOUT.state_categories),
            card_numerics=((0,) * card_width,) * 18,
            card_present=((False,) * card_width,) * 18,
            card_categories=((1,) * card_categories,) * 2 + ((0,) * card_categories,) * 16,
            card_mask=(True, True) + (False,) * 16,
            opponent_learned=(0,) * 18,
            interval_numerics=tuple((j,) + (0,) * (event_width - 1) for j in range(events)),
            interval_present=((True,) + (False,) * (event_width - 1),) * events,
            interval_categories=((1,) * len(LAYOUT.event_categories),) * events,
            history=(0,) * LAYOUT.history_width,
        ))
    candidates = CandidateTokens(
        table_hash="test-table",
        frame_hash=frames[-1].frame_hash,
        recipe_signature=recipe,
        kinds=(3, 2, 3),
        targets=(2, 2, 2),
        numerics=((0, 0, 0, 0),) * 3,
        present=((False, False, False, False),) * 3,
        offsets=(0, 2, 2, 4),
        slots=(1, 0, 0, 1),
    )
    return frames, candidates


def _model():
    base = model_defaults_v5()
    return replace(base, temporal=replace(base.temporal, hidden_size=12))


@pytest.mark.parametrize("width", [1, 4, 8, 16, 32])
def test_model5_own_window_boundaries_eviction_and_zero_past(width):
    from gf_models.rust_player_sequence import SequenceState, grouped_step
    from gf_models.structured_network import make_network
    from gf_training.hpo_update_planning import history_window_plan

    base = _model()
    model = replace(base, temporal=replace(base.temporal, window_size=width))
    network = make_network(model, 17, layout=LAYOUT)
    frames, candidates = _raw_inputs(model, (0,) * (width + 1))
    state = SequenceState()
    identity = {"run": "run", "trial": "test", "game": "own-window",
                "player": 1, "epoch": 0, "checkpoint": "f" * 64}
    boundaries = tuple(count for count in (width - 1, width, width + 1) if count)
    if width == 1:
        # Zero decisions has no endpoint or cache. A W1 endpoint still
        # consumes the current frame even though it keeps no past frames.
        assert not state.seats and history_window_plan([], width).indices == ()
    plan = history_window_plan([(frames[:count], candidates) for count in boundaries], width)
    projections = []
    with torch.no_grad():
        for position, frame in enumerate(frames):
            count = position + 1
            encoded, _ = network.encode_frame(frame)
            projections.append(encoded)
            pending = state.stage({"event_start": frame.event_start, "event_end": frame.event_end, "event_length": 0},
                                  identity | {"request": position, "revision": frame.revision}, network)
            actual = grouped_step(network, encoded[None], [pending])[0]

            if count in boundaries:
                start = max(0, count - width)
                expected_revisions = [None] * (width - (count - start)) + list(range(2 * start, 2 * count, 2))
                slots = plan.indices[boundaries.index(count)]
                assert [None if index < 0 else plan.frames[index].revision for index in slots] == expected_revisions
                # Compute the expected padded window directly from independent
                # frame projections, without consulting either cache or plan.
                padded = torch.stack([torch.zeros_like(encoded) for _ in range(width - count + start)]
                                     + projections[start:count])
                expected = network._mix_temporal_window(padded[None])[0]
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
                context, _ = network.encode_history(frames[:count])
                torch.testing.assert_close(context, expected, atol=1e-6, rtol=1e-6)
                if count == width + 1:
                    perturbed = replace(frames[0], state_numerics=(1000, *frames[0].state_numerics[1:]))
                    changed, _ = network.encode_frame(perturbed)
                    assert not torch.equal(changed, projections[0])
                    after_eviction, _ = network.encode_history([perturbed, *frames[1:]])
                    torch.testing.assert_close(after_eviction, expected, atol=1e-6, rtol=1e-6)

            state.accept([pending], [True])
            seat = state.seats[pending.key]
            assert seat.position == count
            expected_past = projections[max(0, count - (width - 1)):count]
            torch.testing.assert_close(seat.projections, tuple(expected_past), atol=0, rtol=0)
            if width == 1:
                assert seat.projections == () and torch.isfinite(actual).all()


def test_all_past_modalities_and_presence_reach_the_first_joint_gemm():
    from gf_models.structured_network import make_network

    model = _model()
    network = make_network(model, 17, layout=LAYOUT)
    frames, _ = _raw_inputs(model, (2, 0, 1))
    older, current = frames[:2]
    with torch.no_grad():
        network.card_encoder.weight.zero_()
        network.card_encoder.bias.zero_()
        network.card_encoder.weight[0, 0] = 1
        network.frame_projection.weight.zero_()
        network.frame_projection.bias.zero_()
        network.temporal_dense[0].weight.copy_(torch.eye(model.temporal.hidden_size))
        network.temporal_dense[0].bias.zero_()
        frame_width = dimensions(model, layout=LAYOUT)["frame"]
        # State, history, event mean, first projected card, frame present.
        for channel, column in enumerate((0, 314, 701, 962, 1538)):
            network.frame_projection.weight[channel, 6 * frame_width + column] = 1
        baseline, cards = network.encode_history([older, current])
        assert baseline[4] == 1
        modified = (
            replace(older, state_numerics=(7, *older.state_numerics[1:])),
            replace(older, history=(7, *older.history[1:])),
            replace(older, interval_numerics=((7, *older.interval_numerics[0][1:]), older.interval_numerics[1])),
            replace(older, card_numerics=((7, *older.card_numerics[0][1:]), *older.card_numerics[1:]),
                    card_present=((True, *older.card_present[0][1:]), *older.card_present[1:])),
        )
        for channel, changed in enumerate(modified):
            observed, current_cards = network.encode_history([changed, current])
            torch.testing.assert_close(current_cards, cards)
            assert observed[channel] > baseline[channel]
        lone, _ = network.encode_history([older])
        assert not lone.any()
        frame_operand, _ = network.encode_frame(older)
        assert frame_operand.shape == (1539,)
        operands = torch.stack([torch.full_like(frame_operand, float("nan"))] * 6 + [frame_operand, frame_operand])
        valid = torch.tensor([[False] * 6 + [True, True]])
        assert torch.isfinite(network._mix_temporal_window(operands[None], valid)).all()
        with pytest.raises(ContractError, match="continuity"):
            network.encode_history([older, replace(current, actor=2)])


@pytest.mark.parametrize("chunk", [8, 2])
def test_early_actor_matches_same_ordered_projection_and_adam(chunk, monkeypatch):
    from gf_models.structured_learning import FrameStagingPlan
    from gf_models.structured_network import make_network
    from gf_training.hpo_config import HPOTrainingConfig
    from gf_training.hpo_update_execution import endpoint_terms, finite_window_forward
    from gf_training.hpo_update_planning import execution_plan

    model = _model()
    binding = InferenceBindingV2(candidate_chunk=chunk)
    network = make_network(model, 17, binding, layout=LAYOUT)
    reference = copy.deepcopy(network)
    frames, table = _raw_inputs(model, (3, 0, 1, 2))
    endpoints = [(frames[:index + 1], replace(table, frame_hash=frames[index].frame_hash)) for index in (2, 0, 2, 3)]
    vectors = [(0, -1., 0., .5, 1.)] * len(endpoints)
    rollout = SimpleNamespace(vector=vectors.__getitem__)
    plan = execution_plan(endpoints, model, binding, 1, layout=LAYOUT,
                          reservation_bytes=1024**3, resident_bytes=0)
    assert plan.history is not None
    assert len(plan.history.frames) == 4
    plan = replace(plan, staging=FrameStagingPlan((), ((2, 0), (3, 1))))
    operations = []
    original_prepare = network._prepare_batched_actor
    original_mix = network._mix_temporal_window

    def track_actor(*args, **kwargs):
        operations.append("actor")
        projected = original_prepare(*args, **kwargs)
        assert (projected[2] is None) == (chunk == 8)
        return projected

    def track_mix(*args):
        operations.append("mix")
        return original_mix(*args)

    monkeypatch.setattr(network, "_prepare_batched_actor", track_actor)
    monkeypatch.setattr(network, "_mix_temporal_window", track_mix)

    def late_actor(*args, **kwargs):
        kwargs["project_single_chunk"] = False
        return original_reference_prepare(*args, **kwargs)

    original_reference_prepare = reference._prepare_batched_actor
    monkeypatch.setattr(reference, "_prepare_batched_actor", late_actor)

    def run(net):
        logs, values, window = finite_window_forward(SimpleNamespace(network=net), rollout,
            tuple(range(len(endpoints))), endpoints, plan, native=False, packed=True)
        raw = window.operands
        loss, _ = endpoint_terms(logs, values, raw["mask"], raw["selected"], *raw["vectors"],
                                 training=HPOTrainingConfig())
        return logs, values, loss

    actual, expected = run(network), run(reference)
    assert operations == ["actor", "mix"]
    for output, target in zip(actual, expected, strict=True):
        torch.testing.assert_close(output, target, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(actual[0].exp().sum(-1), torch.ones(len(endpoints)))
    actual[-1].mean().backward()
    expected[-1].mean().backward()
    optimizer, control = torch.optim.Adam(network.parameters()), torch.optim.Adam(reference.parameters())
    for param, other in zip(network.parameters(), reference.parameters(), strict=True):
        assert param.grad is not None
        torch.testing.assert_close(param.grad, other.grad, atol=1e-6, rtol=1e-6)
    optimizer.step()
    control.step()
    for param, other in zip(network.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(param, other, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(optimizer.state[param], control.state[other], atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("extent", [0, 1, 16, 64, 65])
def test_short_table_is_exact_to_dynamic_coefficients_with_mixed_lengths(extent):
    from gf_models.structured_learning import pack_frames
    from gf_models.structured_network import make_network

    model = _model()
    network = make_network(model, 17, layout=LAYOUT)
    frames, _ = _raw_inputs(model, (0, min(1, extent), max(extent - 1, 0), extent))
    raw = pack_frames(network, frames).operands
    for row, length in enumerate(raw["event_lengths"].tolist()):
        raw["interval_numerics"][row, length:] = float("nan")
    prepared = network._prepare_packed_frame(raw.__getitem__, raw["event_lengths"])
    torch.testing.assert_close(prepared[0][:, -261:], _dynamic_event_summary(network, raw), atol=0, rtol=0)
    assert network._parallel_event_coefficients.shape == (65, 2, 64)
    assert network._parallel_event_coefficients.nbytes == 33_280
    assert not any(tensor.requires_grad for tensor in prepared)
    assert "_parallel_event_coefficients" not in network.state_dict()


def test_parallel_learning_heads_exclude_padding_and_prioritize_actor_errors(monkeypatch):
    from gf_models.structured_network import make_network

    network = make_network(_model(), 17, layout=LAYOUT)
    monkeypatch.setattr(network, "_batched_logits", lambda raw, *args, **options: raw["scores"])
    monkeypatch.setattr(network, "value", lambda context: context)
    scores = torch.tensor([[0.25, -0.5, float("nan")], [float("inf"), -0.25, -float("inf")]])
    mask = torch.tensor([[True, True, False], [False, True, False]])
    values = torch.tensor([0.75, -0.125])

    def heads(logits, critic):
        return network._learning_heads({"mask": mask, "scores": logits}, critic, None,
                                       actor_operands=(None, None, None, None))

    logs, actual_values = heads(scores, values)
    control = scores.masked_fill(~mask, -torch.inf).log_softmax(-1)
    torch.testing.assert_close(logs, control, atol=0, rtol=0)
    assert actual_values is values
    bad_values = values.clone()
    bad_values[0] = float("nan")
    with pytest.raises(ContractError, match="^nonfinite critic output$"):
        heads(scores, bad_values)

    bad_scores = scores.clone()
    for bad_score in (float("nan"), float("inf"), -float("inf")):
        bad_scores[1, 1] = bad_score
        for critic in (values, bad_values):
            with pytest.raises(ContractError, match="^nonfinite actor output$"):
                heads(bad_scores, critic)


@pytest.mark.parametrize(("version", "reads"), [("4", 2), ("5", 1)])
def test_learning_heads_scalar_reads_are_limited_to_one_for_model5(version, reads, monkeypatch):
    from torch.utils._python_dispatch import TorchDispatchMode

    from gf_models.hpo_config import model_defaults_v4
    from gf_models.structured_network import make_network

    model = _model() if version == "5" else model_defaults_v4()
    network = make_network(model, 17, layout=LAYOUT)
    scores = torch.tensor([[0.25, -0.5, 0.125], [0.125, -0.25, 0.5]])
    mask = torch.tensor([[True, True, False], [False, True, True]])
    values = torch.tensor([0.75, -0.125])
    monkeypatch.setattr(network, "_batched_logits", lambda *args, **options: scores)
    monkeypatch.setattr(network, "value", lambda context: context)

    class Calls(TorchDispatchMode):
        def __init__(self):
            self.calls = []

        def __torch_dispatch__(self, op, types, args=(), kwargs=None):
            self.calls.append(op)
            return op(*args, **(kwargs or {}))

    observed = Calls()
    with observed:
        network._learning_heads({"mask": mask}, values, None, actor_operands=(None, None, None, None))
    assert observed.calls.count(torch.ops.aten._local_scalar_dense.default) == reads
    assert (torch.ops.aten.index.Tensor in observed.calls) == (version == "4")


@pytest.mark.parametrize("width", [1, 8])
def test_sentinel_and_short_table_match_masked_dynamic_t_update(width):
    from gf_models.structured_learning import FrameStagingPlan, pack_frames
    from gf_models.structured_network import make_network
    from gf_training.hpo_config import HPOTrainingConfig
    from gf_training.hpo_update_execution import endpoint_terms, finite_window_forward
    from gf_training.hpo_update_planning import execution_plan

    base = _model()
    model = replace(base, temporal=replace(base.temporal, window_size=width))
    network = make_network(model, 17, layout=LAYOUT)
    reference = copy.deepcopy(network)
    frames, table = _raw_inputs(model, (0, 1, 64, 65))
    endpoints = [(frames[:index + 1], replace(table, frame_hash=frame.frame_hash))
                 for index, frame in enumerate(frames)]
    plan = execution_plan(endpoints, model, network.binding, 1, layout=LAYOUT,
                          reservation_bytes=1024**3, resident_bytes=0)
    assert plan.history is not None and len(plan.history.frames) == 4
    chunks = ((0, 1, 2), (3,))
    plan = replace(plan, staging=FrameStagingPlan((), chunks))
    rollout = SimpleNamespace(vector=lambda _: (1, -1., .2, .5, 1.))
    logs, values, window = finite_window_forward(SimpleNamespace(network=network), rollout,
        (0, 1, 2, 3), endpoints, plan, native=False, packed=True)

    encodings, cards = [], []
    for chunk in chunks:
        batch = pack_frames(reference, [plan.history.frames[i] for i in chunk])
        raw = batch.operands
        fixed, inputs, metadata, mask = reference._prepare_packed_frame(raw.__getitem__, raw["event_lengths"])
        fixed = torch.cat((fixed[:, :-261], _dynamic_event_summary(reference, raw)), dim=-1)
        encoding, actor_card = reference._encode_prepared_frame((fixed, inputs, metadata, mask))
        encodings.append(encoding)
        cards.append(actor_card)
    indices = torch.tensor(plan.history.indices)
    context = reference._mix_temporal_window(torch.cat(encodings)[indices.clamp_min(0)], indices >= 0)
    actor_cards = torch.cat(cards)[indices[:, -1]]
    old_inputs = reference._prepare_batched_actor(window.operands, actor_cards,
        _packed_hpo_mlp=True, project_single_chunk=True)
    old_logs, old_values = reference._learning_heads(window.operands, context, actor_cards,
        _packed_hpo_mlp=True, actor_operands=old_inputs)
    torch.testing.assert_close(logs, old_logs, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(values, old_values, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close((logs[:, 1] - old_logs[:, 1]).exp(), torch.ones(4), atol=1e-6, rtol=1e-6)
    raw = window.operands
    for net, probs, out in ((network, logs, values), (reference, old_logs, old_values)):
        loss = endpoint_terms(probs, out, raw["mask"], raw["selected"], *raw["vectors"],
                              training=HPOTrainingConfig())[0].mean()
        loss.backward()
    optimizer, old_optimizer = torch.optim.Adam(network.parameters()), torch.optim.Adam(reference.parameters())
    for param, expected in zip(network.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(param.grad, expected.grad, atol=1e-6, rtol=1e-6)
    optimizer.step()
    old_optimizer.step()
    for param, expected in zip(network.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(param, expected, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(optimizer.state[param], old_optimizer.state[expected], atol=1e-6, rtol=1e-6)


def test_sentinel_is_a_distinct_bounded_root_in_single_and_split_staging():
    from gf_models.structured_learning import FrameStagingPlan
    from gf_training.hpo_update_planning import UpdateCapacityError, _estimate, history_window_plan

    base = _model()
    model = replace(base, temporal=replace(base.temporal, hidden_size=2))
    endpoints = []
    for row in range(4):
        frames, table = _raw_inputs(model, (0,) * 8)
        endpoints.append(([replace(frame, episode=f"episode-{row}") for frame in frames], table))
    history = history_window_plan(endpoints, 8)
    row_bytes = dimensions(model, layout=LAYOUT)["frame"] * 4
    assert len(history.frames) == 32
    binding = InferenceBindingV2(max_candidates=64)
    capped = replace(model, resources=replace(model.resources, max_tensor_bytes=32 * row_bytes))
    for chunks in ((tuple(range(32)),), (tuple(range(16)), tuple(range(16, 32)))):
        options = {"layout": LAYOUT, "shared": False, "staging": FrameStagingPlan((), chunks), "history": history}
        estimate = _estimate(endpoints, model, binding, 1, **options)
        assert estimate["tensor_bytes"]["sentinel_history_frames"] == 33 * row_bytes
        if len(chunks) > 1:
            assert estimate["tensor_bytes"]["joined_history_frames"] == 32 * row_bytes
        with pytest.raises(UpdateCapacityError, match="tensor exceeds"):
            _estimate(endpoints, capped, binding, 1, **options)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda:0", marks=pytest.mark.skipif(
        os.environ.get("GF_RUN_CUDA") != "1", reason="explicit physical CUDA check required")),
])
def test_batched_window_bounds_long_work_and_keeps_all_ordered_candidates(device, monkeypatch):
    from gf_models.rust_player_batch import BatchShape, estimate_batch, pack_native_rows
    from gf_models.rust_player_sequence import score_finite_graph, temporal_scratch
    from gf_models.shared_numeric import numeric_row, tensor_row
    from gf_models.structured_network import make_network

    gpu = device != "cpu"
    if gpu:
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    model = _model()
    binding = InferenceBindingV2(device=device, candidate_chunk=256)
    network = make_network(model, 17, binding, layout=LAYOUT)
    frames, table = _raw_inputs(model, (0, 1, 4096))
    cats = frames[-1].card_categories
    frames[-1] = replace(frames[-1], card_categories=((2, *cats[0][1:]), (3, *cats[1][1:]), *cats[2:]))
    count = 1025
    tables = [replace(table, frame_hash=frame.frame_hash) for frame in frames]
    tables[-1] = replace(tables[-1], kinds=(3,) * count, targets=(2,) * count,
        numerics=((0, 0, 0, 0),) * count, present=((False, False, False, False),) * count,
        offsets=tuple(range(0, 2 * count + 1, 2)), slots=(1, 0, 0, 1) * (count // 2) + (1, 0))
    rows = [{"inputs": {name: value.numpy() for name, value in
                       tensor_row(numeric_row(frame, candidate, model, layout=LAYOUT)).items()}}
            for frame, candidate in zip(frames, tables, strict=True)]
    shape = BatchShape(4, 2048, model.event.max_interval)
    estimate = estimate_batch(model, binding, layout=LAYOUT, shape=shape)
    raw = pack_native_rows(rows, estimate.inputs, pooling=True).transfer(device=device, roots={})
    assert raw["last_event"].tolist() == [-1, 0, 4095, -1]
    prior = torch.zeros((4, 7, 1539), device=device)
    valid = torch.zeros((4, 8), dtype=torch.bool, device=device)
    with torch.no_grad():
        old = torch.stack([network.encode_frame(frame)[0] for frame in frames[:2]])
        for i in range(3):
            prior[i, 7 - i:] = old[:i]
            valid[i, 7 - i:] = True
        raw.update(graph_window_prior=prior, graph_window_mask=valid)
        if gpu:
            score_finite_graph(network, raw)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            resident = torch.cuda.memory_stats(device)["requested_bytes.all.current"]
        logs, probs, values, projected = score_finite_graph(network, raw)
        if gpu:
            torch.cuda.synchronize(device)
            peak = torch.cuda.memory_stats(device)["requested_bytes.all.peak"] - resident
            scratch, _ = temporal_scratch(model, rows=shape.rows, position=0, grouped=True)
            assert peak <= estimate.peak_bytes - estimate.input_bytes + scratch
        expected, value, _ = network(frames, tables[-1], dense=True)
    assert projected.shape == (4, 1539)
    torch.testing.assert_close(logs[2, :count], expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(values[2], value, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(probs.sum(-1), torch.ones(4, device=device))
    assert not probs[2, count:].any() and not probs[3, 1:].any()


def test_max_packed_interval_fits_requested_storage_estimate():
    from weakref import ref

    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves

    from gf_models.rust_player_cuda import NativeMlpRowCudaProfile
    from gf_models.structured_learning import pack_window
    from gf_models.structured_network import make_network

    base = model_defaults_v5()
    events = 65536
    model = replace(base, event=replace(base.event, max_interval=events))
    network = make_network(model, 17, layout=LAYOUT)
    frames, candidate = _raw_inputs(model, (0,))
    raw = pack_window(network, frames, [candidate], [(0, 0., 0., .5, 1.)]).operands
    raw.update(
        interval_numerics=torch.zeros((1, events, len(LAYOUT.event_numeric_fields))),
        interval_present=torch.zeros((1, events, len(LAYOUT.event_numeric_fields))),
        interval_categories=torch.zeros((1, events, len(LAYOUT.event_categories)), dtype=torch.long),
        event_lengths=torch.tensor([events]),
    )
    preexisting = {tensor.untyped_storage()._cdata for tensor in (*raw.values(), *network.buffers())}

    class RequestedStorage(TorchDispatchMode):
        """Observe live distinct output roots at operation boundaries."""

        peak = 0
        operation = None

        def __init__(self):
            self.traces = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            output = func(*args, **(kwargs or {}))
            self.traces = [(pointer, size, owner) for pointer, size, owner in self.traces
                           if owner() is not None]
            for tensor in tree_leaves(output):
                if isinstance(tensor, torch.Tensor):
                    storage = tensor.untyped_storage()
                    if storage._cdata not in preexisting:
                        self.traces.append((storage._cdata, storage.nbytes(), ref(tensor)))
            total = sum({pointer: size for pointer, size, _ in self.traces}.values())
            if total > self.peak:
                self.peak, self.operation = total, func
            return output

    observed = RequestedStorage()
    with torch.no_grad(), observed:
        network._prepare_packed_frame(raw.__getitem__, raw["event_lengths"])
    profile = NativeMlpRowCudaProfile(model, network.binding, layout=LAYOUT)
    estimate = profile.estimate(interval_events=events, candidates=1, input_leaf_bytes=0)
    assert observed.peak <= estimate.additional_phases["frame_packed_features"], observed.operation


def test_temporal_serving_uses_public_bucket_floors_and_unchanged_neighbor_output():
    import json

    from gf_common.rust_player import BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE
    from gf_models.rust_player import RustPlayerInference
    from gf_models.rust_player_batch import BatchShape
    from gf_models.shared_numeric import numeric_row, tensor_row
    from gf_models.structured_network import make_network

    model = replace(_model(), temporal=replace(_model().temporal, window_size=4))
    binding = InferenceBindingV2(max_candidates=128)
    network = make_network(model, 17, binding, layout=LAYOUT)
    service = RustPlayerInference(device="cpu", cache_entries=1, cache_weight_bytes=1 << 24,
                                 inference_recipe=BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE)
    checkpoint = "c" * 64
    service.publish(network, checkpoint)
    service.bind_collection((checkpoint,), game_concurrency=2, max_batch_size=2, scheduled_sequence_seats=4)
    geometry, _ = service._sequence_groups[checkpoint]
    assert geometry.shape(3, 2) == BatchShape(2, 64, 16)
    assert geometry.shape(1, 0) == BatchShape(2, 64, 0)
    first, first_candidates = _raw_inputs(model, (2,))
    other, other_candidates = _raw_inputs(model, (11,))
    one = replace(other_candidates, kinds=(2,), targets=(2,), numerics=((0, 0, 0, 0),),
                  present=((False,) * 4,), offsets=(0, 0), slots=())

    def row(frame, candidates, player):
        tensors = tensor_row(numeric_row(frame, candidates, model, layout=LAYOUT))
        return {
            "identity": json.dumps({"run": "run", "trial": "trial", "game": "game", "epoch": 0,
                                    "player": player, "checkpoint": checkpoint, "request": 0, "revision": 0}),
            "inputs": {key: value.numpy() for key, value in tensors.items()},
            "event_start": 0, "event_end": frame.event_end, "event_length": len(frame.interval_numerics),
            "candidate_count": len(candidates.kinds), "assembly_seconds": 0, "sampling_seed": 19,
            "rng_state": None,
        }

    own = row(first[0], first_candidates, 1)
    neighbors = [row(first[0], first_candidates, 2), row(other[0], one, 2)]
    for index, neighbor in enumerate(neighbors):
        answers, _ = service.evaluate_sequence({"runtime": service.runtime, "rows": [own, neighbor]})
        actual = answers[0]
        if index == 0:
            expected = actual
        else:
            assert actual["sample"] == expected["sample"] and actual["next_state"] == expected["next_state"]
            torch.testing.assert_close(torch.from_numpy(actual["logs"]), torch.from_numpy(expected["logs"]),
                                       rtol=1e-6, atol=1e-6)
            assert actual["value"] == pytest.approx(expected["value"], abs=1e-6)
