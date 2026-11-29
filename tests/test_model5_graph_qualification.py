"""Fixed auxiliary slots and pending cache ownership at diagnostic replay."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from gf_common.domain import ContractError
from gf_models._rust_player_graph import CollectionCudaGraph
from gf_models.rust_player_batch import PackedRows
from gf_models.rust_player_sequence import (
    PendingStep,
    SeatState,
    SequenceState,
    detach_pending_projections,
    history_inputs,
)

torch = pytest.importorskip("torch")


def test_replay_copies_complete_typed_history_and_rejects_missing_or_broadcast_input():
    graph = CollectionCudaGraph("frozen", SimpleNamespace(), "cpu")
    graph.auxiliary = {
        "graph_window_prior": torch.full((2, 3, 2), 7.0),
        "graph_window_mask": torch.ones((2, 4), dtype=torch.bool),
    }
    packed = PackedRows(SimpleNamespace(), {})
    for invalid in (
        None,
        {"graph_window_prior": torch.zeros((2, 3, 2))},
        {"graph_window_prior": torch.zeros((1, 3, 2)),
         "graph_window_mask": torch.zeros((2, 4), dtype=torch.bool)},
    ):
        with pytest.raises(ContractError, match="auxiliary"):
            graph.transfer(torch, packed, auxiliary=invalid)
    complete = {"graph_window_prior": torch.zeros((2, 3, 2)),
                "graph_window_mask": torch.zeros((2, 4), dtype=torch.bool)}
    complete["graph_window_mask"][0, -1] = True
    graph.transfer(torch, packed, auxiliary=complete)
    for name, value in complete.items():
        torch.testing.assert_close(graph.auxiliary[name], value)
        assert graph.auxiliary[name].data_ptr() != value.data_ptr()


def test_static_outputs_are_not_participant_history_and_padding_is_fully_written():
    from gf_models.structured_config import ModelConfigV5

    model = ModelConfigV5(temporal=replace(ModelConfigV5().temporal, window_size=4, hidden_size=2))
    network = SimpleNamespace(config=model, frame_projection=torch.nn.Linear(3, 2))
    features = 1539
    steps = [PendingStep(("r", "t", "g", 1, 0, "checkpoint"),
                         SeatState(projections=(torch.ones(features),)), 1, 0)]
    fields = history_inputs(network, steps, 2)
    torch.testing.assert_close(fields["graph_window_mask"],
                               torch.tensor([[False, False, True, True], [False] * 4]))
    expected_history = torch.zeros((2, 3, features))
    expected_history[0, -1] = 1
    torch.testing.assert_close(fields["graph_window_prior"], expected_history)
    static = torch.arange(float(2 * features)).reshape(2, features)
    detach_pending_projections(static, steps, 4)
    static.fill_(99)
    torch.testing.assert_close(steps[0].projected, torch.arange(float(features)))
    assert steps[0].retain_projections == 3


def test_graph_retains_only_accepted_projection_for_the_exact_own_checkpoint():
    from gf_models.structured_config import ModelConfigV5

    defaults = ModelConfigV5()
    model = replace(defaults, temporal=replace(defaults.temporal, window_size=4, hidden_size=2))
    network = SimpleNamespace(config=model, frame_projection=torch.nn.Linear(3, 2))
    row = {"event_start": 0, "event_end": 0, "event_length": 0}
    identity = {"run": "r", "trial": "t", "game": "g", "player": 1, "epoch": 0,
                "checkpoint": "old", "request": 0, "revision": 1}
    state = SequenceState()
    first = state.stage(row, identity, network)
    pending = state.stage(row, identity | {"player": 2}, network)
    static = torch.stack((torch.full((1539,), 2.), torch.full((1539,), 5.)))
    detach_pending_projections(static, [first, pending], 4)
    state.accept([first, pending], [True, False])
    static.fill_(99)
    after = identity | {"request": 1, "revision": 2}
    own = state.stage(row, after, network)
    for override in ({"player": 2}, {"checkpoint": "new"}, {"epoch": 1}):
        with pytest.raises(ContractError, match="continuity"):
            state.stage(row, after | override, network)
    fresh = state.stage(row, identity | {"checkpoint": "new"}, network)
    banks = history_inputs(network, [own, fresh], 2)
    torch.testing.assert_close(banks["graph_window_prior"][0, -1], torch.full((1539,), 2.))
    assert torch.count_nonzero(banks["graph_window_prior"][1]) == 0


def test_only_measured_graph_profiles_are_eligible():
    from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
    from gf_models._rust_player_graph import _MODEL4, expected_collection_pool
    from gf_models.rust_player_device import CudaCheckpointProfile
    from gf_models.structured_config import InferenceBindingV2, ModelConfigV5

    runtime = SimpleNamespace(__version__="2.14.1+cu132", version=SimpleNamespace(cuda="13.2"),
        cuda=SimpleNamespace(get_allocator_backend=lambda: "native",
                             get_device_capability=lambda _: (12, 0),
                             get_device_name=lambda _: "NVIDIA GeForce RTX 5070 Ti"))
    model = ModelConfigV5()

    def pool(config, *, chunk=256):
        profile = CudaCheckpointProfile(config, InferenceBindingV2(device="cuda:0", candidate_chunk=chunk),
                                        layout=layout)
        return expected_collection_pool(profile, torch=runtime, device="cuda:0")

    assert pool(model) is None
    assert pool(_MODEL4) == 54 * 1024**2
    assert pool(_MODEL4, chunk=32) is None
    runtime.cuda.get_device_name = lambda _: "another device"
    assert pool(model) is None
    assert pool(_MODEL4) == 54 * 1024**2


def test_parallel_window_stays_eager_with_explicit_raw_history_graph_operands():
    from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
    from gf_models._rust_player_graph import (
        COLLECTION_GRAPH_SHAPE,
        expected_collection_pool,
    )
    from gf_models.rust_player_batch import BatchInputs
    from gf_models.rust_player_device import CudaCheckpointProfile
    from gf_models.rust_player_sequence import finite_graph_history_bytes
    from gf_models.structured_config import InferenceBindingV2, ModelConfigV5, temporal_frame_width

    runtime = SimpleNamespace(__version__="2.14.1+cu132", version=SimpleNamespace(cuda="13.2"),
        cuda=SimpleNamespace(get_allocator_backend=lambda: "native",
                             get_device_capability=lambda _: (12, 0),
                             get_device_name=lambda _: "NVIDIA GeForce RTX 5070 Ti"))
    model = ModelConfigV5()
    profile = CudaCheckpointProfile(model, InferenceBindingV2(device="cuda:0"), layout=layout)
    assert expected_collection_pool(profile, torch=runtime, device="cuda:0") is None
    rows = COLLECTION_GRAPH_SHAPE.rows
    static_history, _ = finite_graph_history_bytes(model, rows, model.temporal.window_size)
    banks = BatchInputs.compile(COLLECTION_GRAPH_SHAPE, positions=model.max_positions, layout=layout)
    assert sum(banks.bank_bytes) + static_history == 2_150_720

    # Diagnostics may still use the shared graph owner and copy typed history.
    features = temporal_frame_width(model, layout=layout)
    network = SimpleNamespace(config=model, frame_projection=torch.nn.Linear(1, 1))
    graph = CollectionCudaGraph("diagnostic", SimpleNamespace(), "cpu")
    graph.auxiliary = history_inputs(network, [], rows)
    assert sum(tensor.nbytes for tensor in graph.auxiliary.values()) == static_history
    step = PendingStep(("r", "t", "g", 1, 0, "checkpoint"),
                       SeatState(projections=(torch.ones(features),)), 1, 0)
    staged = history_inputs(network, [step], rows)
    graph.transfer(torch, PackedRows(SimpleNamespace(), {}), auxiliary=staged)
    assert graph.auxiliary["graph_window_prior"].shape == (32, 7, 1539)
    torch.testing.assert_close(graph.auxiliary["graph_window_prior"][0, -1], torch.ones(features))
    assert torch.count_nonzero(graph.auxiliary["graph_window_mask"]) == 2


def _collection_service():
    from gf_common.rust_player import BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE
    from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
    from gf_models.rust_player import RustPlayerInference
    from gf_models.rust_player_device import CudaCheckpointProfile, RustPlayerDeviceAccount
    from gf_models.rust_player_sequence import SequenceState
    from gf_models.structured_config import InferenceBindingV2, ModelConfigV5

    default = ModelConfigV5()
    model = replace(default, event=replace(default.event, max_interval=32))
    binding = InferenceBindingV2(device="cuda:0", max_candidates=128)
    profile = CudaCheckpointProfile(model, binding, layout=layout)
    account = RustPlayerDeviceAccount(global_bytes=2 * 1024**3, learner_device="cpu",
        serving_device="cuda:0", learner_profile=profile, admitted_profiles=(profile,))
    account.observe_cache("checkpoint", profile, {})
    service = RustPlayerInference.__new__(RustPlayerInference)
    service.device = "cuda:0"
    service.device_account = account
    service.inference_recipe = BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE
    service._sequence = SequenceState()
    service._sequence_groups = {}
    service._collection = {}
    service._collection_graph = None
    service.references = {"checkpoint": 0}
    service.registry = SimpleNamespace(networks={"checkpoint": SimpleNamespace(config=model)})
    return service, account


def test_parallel_window_reserves_ack_history_without_stock_graph(monkeypatch):
    from gf_models import _rust_player_graph as graphs

    service, account = _collection_service()

    def capture(*_, **__):
        pytest.fail("parallel window collection must stay eager")

    monkeypatch.setattr(CollectionCudaGraph, "capture", capture)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _: None)
    service.bind_collection(("checkpoint",), game_concurrency=32, max_batch_size=32,
                            learner_checkpoint="checkpoint", scheduled_sequence_seats=64)
    assert not service.collection_graph_active
    assert not account._collection_graph_bytes
    assert account._sequence_cache_bytes and account._sequence_pending_bytes
    assert graphs.COLLECTION_GRAPH_SHAPE in service._sequence_groups["checkpoint"][1]
    service.end_collection()
    assert not account._sequence_cache_bytes and account._active is None
