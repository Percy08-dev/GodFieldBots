"""Automatic Model4 route and preplanned practical capacity; no Source authority."""
import gc
import weakref
from dataclasses import replace
from types import SimpleNamespace

import pytest

torch=pytest.importorskip('torch')

from gf_common.domain import ContractError
from gf_common.structured_tokens import validate_candidate_tokens, validate_frame_tokens
from gf_training.hpo_config import HPOTrainingConfig
from gf_training.hpo_training_execution import TrainingExecutionSpec
from tests.test_card_instance_learning import ACTIONS, RESUME, RULES
from tests.test_hpo_numeric import learner_for, rollout_for


@pytest.mark.parametrize('kind,variant',[('mlp','microbatch'),('gru','shared-prefix'),('transformer','shared-prefix')])
def test_normal_model4_selects_optimized_route_without_experimental_authority(kind,variant):
    learner=learner_for(kind,recipe=replace(HPOTrainingConfig(),epochs=1))
    assert learner._training_execution is None
    assert learner._training_reservation_bytes>0
    rollout=rollout_for(learner,count=3)
    result=learner._update_numeric(rollout,{},0.,learner.network)
    assert learner._training_update_diagnostics['variant']==variant
    assert learner._training_execution is None and result['optimizer_step_delta']==1


def test_private_reference_still_selects_original_loop(monkeypatch):
    learner=learner_for(recipe=replace(HPOTrainingConfig(),epochs=1))
    learner._training_execution=TrainingExecutionSpec(variant='baseline')
    rollout=rollout_for(learner,count=3)
    monkeypatch.setattr(learner,'_update_experimental',lambda *args:pytest.fail('reference entered optimized loop'))
    result=learner._update_numeric(rollout,{},0.,learner.network)
    assert result['endpoint_evaluations']==3 and not hasattr(learner,'_training_update_diagnostics')


def controlled_endpoint(learner,length=1024,burst=0,burst_at=None):
    # Preserve all original token shape/category/missingness validators and own
    # sequence continuity, while keeping the controlled observation state fixed.
    frames,table=rollout_for(learner,count=1).endpoint(0)
    base=frames[0]
    history=[]
    event_end=0
    for index in range(length):
        events=burst if index==(length//2 if burst_at is None else burst_at) else 0
        start=event_end
        event_end+=events
        current=replace(base,revision=index,event_start=start,event_end=event_end,
            interval_numerics=tuple(base.interval_numerics[0] for _ in range(events)),
            interval_present=tuple(base.interval_present[0] for _ in range(events)),
            interval_categories=tuple(base.interval_categories[0] for _ in range(events)),
            history=(0,)*len(base.history))
        validate_frame_tokens(current,layout=learner.network.layout)
        history.append(current)
    validate_candidate_tokens(table,history[-1],learner.model.max_positions,layout=learner.network.layout)
    return tuple(history),table


@pytest.mark.parametrize('kind',['gru','transformer'])
def test_default32_long1024_prefix_is_streamed_before_allocation(kind):
    from gf_training.hpo_numeric import HpoLearner
    from gf_training.hpo_update_planning import execution_plan
    tiny=learner_for(kind)
    model=replace(tiny.model,hand=replace(tiny.model.hand,attention_feedforward=1024))
    learner=HpoLearner(model,replace(HPOTrainingConfig(),epochs=1),17,tiny.binding,RESUME,actions=ACTIONS,rules=RULES)
    endpoint=controlled_endpoint(learner)
    plan=execution_plan([endpoint],model,learner.binding,32,layout=learner.network.layout,
        reservation_bytes=learner._training_reservation_bytes,resident_bytes=0)
    assert plan.staging is not None
    assert max(plan.estimate['tensor_bytes'].values())<=model.resources.max_tensor_bytes
    assert len(plan.staging.prefix_chunks)>1
    assert sum(len(rows) for rows in plan.staging.prefix_chunks)==992
    assert sum(len(rows) for rows in plan.staging.suffix_chunks)==32


def test_ragged_events_have_bounded_real_length_windows_and_no_full_slab():
    from gf_training.hpo_numeric import HpoLearner
    from gf_training.hpo_update_planning import execution_plan
    tiny=learner_for('gru')
    model=replace(tiny.model,event=replace(tiny.model.event,max_interval=256,max_episode=2048))
    learner=HpoLearner(model,replace(HPOTrainingConfig(),epochs=1),17,tiny.binding,RESUME,actions=ACTIONS,rules=RULES)
    endpoint=controlled_endpoint(learner,burst=128)
    plan=execution_plan([endpoint],model,learner.binding,32,layout=learner.network.layout,
        reservation_bytes=learner._training_reservation_bytes,resident_bytes=0)
    assert plan.staging is not None
    frames=endpoint[0]
    assert all(len({len(frames[index].interval_numerics) for index in chunk})==1
        for chunk in (*plan.staging.prefix_chunks,*plan.staging.suffix_chunks))
    assert max(plan.estimate['tensor_bytes'].values())<=model.resources.max_tensor_bytes


def test_extreme_retained_graph_rejects_before_operand_allocation(monkeypatch):
    from gf_training.hpo_numeric import HpoLearner
    from gf_training.hpo_update_planning import UpdateCapacityError, execution_plan
    tiny=learner_for('gru')
    model=replace(tiny.model,hand=replace(tiny.model.hand,attention_feedforward=1024,attention_heads=1,attention_layers=1))
    learner=HpoLearner(model,replace(HPOTrainingConfig(),epochs=1,tbptt_length=1024),17,tiny.binding,RESUME,actions=ACTIONS,rules=RULES)
    endpoint=controlled_endpoint(learner)
    with pytest.raises(UpdateCapacityError,match='retained|reservation|capacity'):
        execution_plan([endpoint],model,learner.binding,1024,layout=learner.network.layout,
            reservation_bytes=learner._training_reservation_bytes,resident_bytes=0)
    assert learner.steps==0 and not learner.optimizer.state


@pytest.mark.parametrize('kind',['gru','transformer'])
@pytest.mark.parametrize('burst',[0,128])
def test_real_streamed_long_prefix_outputs_gradients_and_input_lifetime(kind,burst,monkeypatch):
    import weakref

    from gf_models import structured_learning
    from gf_training.hpo_numeric import HpoLearner
    from gf_training.hpo_update_execution import group_forward
    from gf_training.hpo_update_planning import UpdateGroup, execution_plan
    tiny=learner_for(kind)
    model=replace(tiny.model,hand=replace(tiny.model.hand,attention_feedforward=1024),
        event=replace(tiny.model.event,max_interval=256,max_episode=2048))
    recipe=replace(HPOTrainingConfig(),epochs=1)
    reference=HpoLearner(model,recipe,17,tiny.binding,RESUME,actions=ACTIONS,rules=RULES)
    candidate=HpoLearner(model,recipe,17,tiny.binding,RESUME,actions=ACTIONS,rules=RULES)
    endpoint=controlled_endpoint(reference,burst=burst,burst_at=1000)
    class Input:
        resident_bytes=0
        def endpoint(self,index):
            return endpoint
        def vector(self,index):
            return (0,-.5,0.,1.,.1)
    plan=execution_plan([endpoint],model,candidate.binding,32,layout=candidate.network.layout,
        reservation_bytes=candidate._training_reservation_bytes,resident_bytes=0)
    assert plan.staging is not None
    saved=[]
    original=structured_learning.pack_frames
    def capture(*args,**kwargs):
        window=original(*args,**kwargs)
        saved.append((torch.is_grad_enabled(),weakref.ref(window)))
        return window
    monkeypatch.setattr(structured_learning,'pack_frames',capture)
    logs,value,_=reference.network(*endpoint,suffix_length=32)
    from gf_training.hpo_update_execution import endpoint_terms
    expected,_=endpoint_terms(logs[None],value[None],torch.ones(1,len(logs),dtype=torch.bool),
        torch.tensor([0]),torch.tensor([-.5]),torch.tensor([1.]),torch.tensor([.1]),training=recipe)
    expected.mean().backward()
    loss,_metrics,window,_extra,encoded,copies=group_forward(candidate,Input(),UpdateGroup((0,),False,plan),
        TrainingExecutionSpec(variant='microbatch'),candidate.network)
    torch.testing.assert_close(loss,expected)
    assert encoded==1024 and copies>0
    assert all(ref() is None for gradient,ref in saved if not gradient)
    assert all(ref() is not None for gradient,ref in saved if gradient)
    snapshots=[tensor.clone() for retained in window.retained for tensor in retained.storage]
    loss.mean().backward()
    assert all(torch.equal(left,right) for left,right in zip(snapshots,
        (tensor for retained in window.retained for tensor in retained.storage),strict=True))
    for left,right in zip(reference.network.parameters(),candidate.network.parameters(),strict=True):
        assert (left.grad is None)==(right.grad is None)
        if left.grad is not None:
            torch.testing.assert_close(left.grad,right.grad)


def test_capacity_planner_does_not_retry_dead_or_domain_inputs():
    from gf_training.hpo_update_planning import plan_groups
    learner=learner_for()
    class Dead:
        resident_bytes=0
        def endpoint(self,index):
            raise ContractError('actual dead input')
    with pytest.raises(ContractError,match='actual dead'):
        plan_groups(Dead(),[0],learner.model,learner.binding,32,variant='microbatch',
            reservation_bytes=learner._training_reservation_bytes,layout=learner.network.layout)


@pytest.mark.parametrize('finite', [False, True])
def test_native_capacity_split_retires_endpoint_owners_without_gc(finite):
    from gf_models.hpo_config import model_defaults_v5
    from gf_training.hpo_update_planning import plan_groups

    learner = learner_for()
    frames, candidate = rollout_for(learner, count=1).endpoint(0)
    model = model_defaults_v5() if finite else learner.model
    refs = []
    calls = []

    class RawOwner:
        pass

    def endpoint(_):
        owner = RawOwner()
        refs.append(weakref.ref(owner))
        return frames, SimpleNamespace(**vars(candidate), native_owner=owner)

    def fits(indices, staging, **kwargs):
        calls.append(indices)
        return len(indices) <= 2

    logical = [6, 4, 2, 5, 3, 1, 0]
    rollout = SimpleNamespace(endpoint=endpoint, resident_bytes=0)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        groups = plan_groups(rollout, logical, model, learner.binding, 32, variant='microbatch',
            reservation_bytes=learner.binding.managed_budget_bytes, layout=learner.network.layout,
            _native_pack_fits=fits)
        assert [group.indices for group in groups] == [(6,), (4, 2), (5, 3), (1, 0)]
        expected = [tuple(logical)] if finite else [tuple(logical)] * 2
        assert calls == [*expected, (6, 4, 2), (6,), (4, 2), (5, 3, 1, 0), (5, 3), (1, 0)]
        assert len(refs) == len(logical) and all(ref() is None for ref in refs)
    finally:
        if was_enabled:
            gc.enable()


def test_fast_packed_phase_trims_global_event_padding_before_any_gather(monkeypatch):
    from gf_models.structured_learning import pack_window
    from gf_training.hpo_numeric import HpoLearner
    from gf_training.hpo_update_planning import execution_plan
    tiny=learner_for('gru')
    model=replace(tiny.model,event=replace(tiny.model.event,max_interval=4096,max_episode=8192))
    learner=HpoLearner(model,replace(HPOTrainingConfig(),epochs=1),17,tiny.binding,RESUME,actions=ACTIONS,rules=RULES)
    source,table=rollout_for(learner,count=1).endpoint(0)
    base=source[0]
    frames=[]
    end=0
    for index in range(33):
        count=4096 if index==0 else 1
        frame=replace(base,revision=index,event_start=end,event_end=end+count,
            interval_numerics=(base.interval_numerics[0],)*count,
            interval_present=(base.interval_present[0],)*count,
            interval_categories=(base.interval_categories[0],)*count)
        validate_frame_tokens(frame,layout=learner.network.layout)
        frames.append(frame)
        end+=count
    validate_candidate_tokens(table,frames[-1],model.max_positions,layout=learner.network.layout)
    plan=execution_plan([(tuple(frames),table)],model,learner.binding,32,layout=learner.network.layout,
        reservation_bytes=learner._training_reservation_bytes,resident_bytes=0)
    assert plan.staging is None  # Exercise the admitted fast path, not avoidance.
    packed=pack_window(learner.network,frames,[table],[(0,-.5,0.,1.,.1)])
    observed=[]
    def inspect(tokens,raw,*,batch_lengths):
        for name in ('interval_numerics','interval_present','interval_categories'):
            actual=tuple(raw(name).shape)
            assert actual[:2]==(len(batch_lengths),max(batch_lengths))
            observed.append(actual)
        # This is a pure shape check: never allocate the old212/322MiB tensors.
        extent=len(batch_lengths)*max(batch_lengths)
        assert extent*learner.network.layout.event_width*4<=model.resources.max_tensor_bytes
        assert extent*max(len(v)+2 for v in learner.network.layout.event_categories)*8<=model.resources.max_tensor_bytes
        return torch.zeros(len(batch_lengths),model.temporal.hidden_size),torch.zeros(len(batch_lengths),18,1)
    monkeypatch.setattr(learner.network,'_encode_frame_operands',inspect)
    learner.network._learning_frames(packed,[0])
    learner.network._learning_frames(packed,list(range(1,33)))
    assert observed[0][:2]==(1,4096) and observed[-1][:2]==(32,1)


def test_full_packed_mlp_uses_frame_views_with_exact_loss_and_gradients(monkeypatch):
    from gf_models.structured_learning import pack_window
    from gf_training.hpo_update_execution import endpoint_terms

    learner = learner_for()
    network = learner.network
    frames, table = controlled_endpoint(learner, length=3, burst=4)
    window = pack_window(network, list(frames), [table] * len(frames),
                         [(0, -.5, 0., 1., .1)] * len(frames))
    assert window.event_lengths == (0, 4, 0)
    raw = window.operands
    lengths = [1] * len(frames)
    parameters = tuple(network.parameters())

    def loss_and_gradients(logs, values):
        loss, metrics = endpoint_terms(logs, values, raw['mask'], raw['selected'],
                                      *raw['vectors'], training=learner.training)
        return loss, metrics, torch.autograd.grad(loss.mean(), parameters, allow_unused=True)

    context, cards = network._learning_frames(window, list(range(len(frames))))
    expected = network._learning_heads(raw, context, cards)
    expected_loss, expected_metrics, expected_gradients = loss_and_gradients(*expected)
    original = network._encode_frame_operands
    observed = set()

    def inspect(tokens, operand, *, batch_lengths, _packed_hpo_mlp=False):
        assert not _packed_hpo_mlp

        def check_operand(name):
            tensor = operand(name)
            assert tensor is raw[name]
            observed.add(name)
            return tensor

        return original(tokens, check_operand, batch_lengths=batch_lengths)

    monkeypatch.setattr(network, '_encode_frame_operands', inspect)
    actual = network._learning_forward(window, lengths, 1)
    assert 'interval_numerics' in observed
    loss, metrics, grads = loss_and_gradients(*actual)
    for left, right in zip((*actual, loss, metrics), (*expected, expected_loss, expected_metrics), strict=True):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    for left, right in zip(grads, expected_gradients, strict=True):
        assert (left is None) == (right is None)
        if left is not None:
            torch.testing.assert_close(left, right, atol=0, rtol=0)


def test_packed_hpo_mlp_scatter_one_hot_has_exact_fp32_rows():
    network = learner_for().network
    indices = torch.tensor([[0, 4, 4], [4, 0, 0]], dtype=torch.int64).T
    expected = torch.nn.functional.one_hot(indices, 5).float()
    actual = network._one_hot_float(indices, 5, _packed_hpo_mlp=True)
    assert actual.dtype == torch.float32 and actual.is_contiguous()
    assert actual.numpy().tobytes() == expected.numpy().tobytes()


def test_packed_hpo_category_scatter_preserves_strided_columns_and_retires_on_failure(monkeypatch):
    network = learner_for().network
    categories = network.layout.card_categories[2:]
    widths = [len(vocabulary) + 2 for vocabulary in categories]
    # The first row includes PAD, the second the highest ID of each vocabulary.
    indices = torch.tensor([[0, width - 1] for width in widths], dtype=torch.int64).T
    expected = network._onehot_tensor(indices, categories, _packed_hpo_mlp=True)
    original = network._one_hot_float
    scalar_calls = []

    def record(raw, width, **options):
        scalar_calls.append(width)
        return original(raw, width, **options)

    monkeypatch.setattr(network, '_one_hot_float', record)
    with pytest.raises(RuntimeError, match='interrupted update'), network._packed_hpo_categories():
        actual = network._onehot_tensor(indices, categories, _packed_hpo_mlp=True)
        assert actual.dtype == torch.float32 and actual.is_contiguous()
        assert actual.numpy().tobytes() == expected.numpy().tobytes()
        assert scalar_calls == []
        raise RuntimeError('interrupted update')
    assert network._onehot_tensor(indices, categories, _packed_hpo_mlp=True).equal(expected)
    assert scalar_calls == widths


@pytest.mark.parametrize('chunk_size,expected_chunks', [(2, [2]), (1, [1, 1])])
def test_packed_hpo_mlp_preserves_exact_gradients_and_rng(
        monkeypatch, chunk_size, expected_chunks):
    from torch.utils import checkpoint

    from gf_models.structured_config import InferenceBindingV2
    from gf_models.structured_learning import pack_window
    from gf_training.hpo_numeric import HpoLearner
    from gf_training.hpo_update_execution import endpoint_terms
    from tests.test_hpo_network import small_model4

    binding = InferenceBindingV2(device='cpu', max_candidates=64, candidate_chunk=chunk_size)
    learner = HpoLearner(small_model4(), HPOTrainingConfig(), 17, binding, RESUME,
                        actions=ACTIONS, rules=RULES)
    network = learner.network
    frames, table = controlled_endpoint(learner, length=3, burst=4)
    window = pack_window(network, list(frames), [table] * len(frames),
                         [(0, -.5, 0., 1., .1)] * len(frames))
    raw = window.operands
    assert raw['mask'].shape == (3, 2)
    parameters = tuple(network.parameters())
    original_checkpoint = checkpoint.checkpoint
    calls = []

    def track(function, *args, **kwargs):
        calls.append(args[2].shape[1])
        return original_checkpoint(function, *args, **kwargs)

    monkeypatch.setattr(checkpoint, 'checkpoint', track)
    rng = torch.get_rng_state()

    def evaluate(**options):
        logs, values = network._learning_forward(window, [1] * len(frames), 1, **options)
        loss, metrics = endpoint_terms(logs, values, raw['mask'], raw['selected'],
                                      *raw['vectors'], training=learner.training)
        grads = torch.autograd.grad(loss.mean(), parameters, allow_unused=True)
        assert torch.equal(rng, torch.get_rng_state())
        return tuple(tensor.detach().numpy().tobytes() if tensor is not None else None
                     for tensor in (logs, values, loss, metrics, *grads))

    expected = evaluate()
    assert calls == expected_chunks
    calls.clear()
    monkeypatch.setattr(torch.nn.functional, 'one_hot',
                        lambda *_: pytest.fail('packed HPO MLP constructed integer one-hot tensors'))
    with network._packed_hpo_categories():
        assert evaluate(_packed_hpo_mlp=True) == expected
    assert calls == ([] if chunk_size == 2 else expected_chunks)


def test_default32_refines_suffix_temporaries_without_dropping_retained_graphs():
    from math import prod

    from gf_models.structured_learning import frame_operand_shapes
    from gf_training.hpo_numeric import HpoLearner
    from gf_training.hpo_update_planning import execution_plan
    tiny=learner_for('gru')
    model=replace(tiny.model,hand=replace(tiny.model.hand,attention_feedforward=512,attention_layers=2))
    learner=HpoLearner(model,replace(HPOTrainingConfig(),epochs=1),17,tiny.binding,RESUME,actions=ACTIONS,rules=RULES)
    endpoint=controlled_endpoint(learner)
    resident=256*1024**2
    plan=execution_plan([endpoint],model,learner.binding,32,layout=learner.network.layout,
        reservation_bytes=learner._training_reservation_bytes,resident_bytes=resident)
    assert plan.staging is not None and len(plan.staging.suffix_chunks)>1
    assert sorted(index for chunk in plan.staging.suffix_chunks for index in chunk)==list(range(992,1024))
    retained=sum(sum(prod(shape)*width for shape,width in frame_operand_shapes(
        [endpoint[0][index] for index in chunk],learner.network.layout).values())
        for chunk in plan.staging.suffix_chunks)
    assert plan.estimate['retained_input_bytes']>=retained
    assert plan.estimate['total_bytes']+resident<=learner._training_reservation_bytes


def test_resolved_route_fact_is_successful_actual_branch_and_clears_on_failure(monkeypatch):
    learner=learner_for(recipe=replace(HPOTrainingConfig(),epochs=1))
    rollout=rollout_for(learner,count=3)
    learner._update_numeric(rollout,{},0.,learner.network)
    assert learner._last_update_execution=='microbatch'
    def fail(*args,**kwargs):
        raise ContractError('actual numerical failure')
    monkeypatch.setattr(learner,'_update_experimental',fail)
    with pytest.raises(ContractError,match='actual numerical'):
        learner._update_numeric(rollout,{},0.,learner.network)
    assert learner._last_update_execution is None


def test_extreme_rejection_precedes_shuffle_gradient_and_operand_mutation(monkeypatch):
    import copy

    from gf_common.domain import canonical
    from gf_models import structured_learning
    from gf_training import hpo_update_execution
    from gf_training.hpo_numeric import HpoLearner
    from gf_training.hpo_update_planning import UpdateCapacityError
    tiny=learner_for('gru')
    model=replace(tiny.model,hand=replace(tiny.model.hand,attention_feedforward=1024,attention_heads=1,attention_layers=1))
    learner=HpoLearner(model,replace(HPOTrainingConfig(),epochs=1,tbptt_length=1024),17,tiny.binding,RESUME,actions=ACTIONS,rules=RULES)
    endpoint=controlled_endpoint(learner)
    class Input:
        resident_bytes=0
        used_decisions=collected_decisions=1
        def __len__(self):
            return 1
        def endpoint(self,index):
            return endpoint
        def vector(self,index):
            pytest.fail('loss operands before capacity preflight')
    def forbidden(*args,**kwargs):
        pytest.fail('operand allocation before explicit capacity refusal')
    monkeypatch.setattr(hpo_update_execution,'pack_window',forbidden)
    monkeypatch.setattr(hpo_update_execution,'pack_candidates',forbidden)
    monkeypatch.setattr(structured_learning,'pack_frames',forbidden)
    before=copy.deepcopy(learner.shuffle.bit_generator.state)
    weights={name:value.clone() for name,value in learner.network.state_dict().items()}
    with pytest.raises(UpdateCapacityError,match='capacity|reservation|retained'):
        learner._update_numeric(Input(),{},0.,learner.network)
    assert canonical(before)==canonical(learner.shuffle.bit_generator.state)
    assert learner.steps==0 and not learner.optimizer.state
    assert all(parameter.grad is None for parameter in learner.network.parameters())
    assert all(torch.equal(value,weights[name]) for name,value in learner.network.state_dict().items())


def test_frame_graph_capacity_fallback_retires_before_eager_group(monkeypatch):
    from types import SimpleNamespace

    from gf_training import _packed_hpo_frame_graph as graphs

    events = []

    class Cuda:
        reserved = True

        def synchronize(self, device):
            events.append(("fence", device))

        def memory_snapshot(self, *, mempool_id, include_traces):
            assert mempool_id == (1, 2)
            return [{"total_size": 24 * 1024**2}] if self.reserved else []

        def empty_cache(self):
            events.append("release")
            self.reserved = False

    monkeypatch.setattr(graphs.gc, "collect", lambda: events.append("collect"))
    network = SimpleNamespace(_packed_hpo_category_offsets=None, **{
        name: SimpleNamespace(parameters=lambda: ()) for name in graphs._PREFIX_MODULES
    })
    graph = graphs.PackedHpoFrameGraph(network, SimpleNamespace(cuda=Cuda()), "cuda:0")
    graph.prepare(16, packed=True, fits=True)
    assert graph.ready
    graph._call = object()
    graph._pool = (1, 2)
    assert graph.needs_admission(3, packed=False)

    graph.prepare(3, packed=False, fits=False)

    assert events == [("fence", "cuda:0"), "collect", "release"]
    assert not graph.retained and not graph.ready
    assert not graph.needs_admission(16, packed=True)


def test_packed_frame_graph_accepts_only_measured_model4_on_rtx():
    from dataclasses import replace
    from types import SimpleNamespace

    from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
    from gf_models._rust_player_graph import _MODEL4
    from gf_models.structured_config import ModelConfigV5
    from gf_training import _packed_hpo_frame_graph as graphs

    runtime = SimpleNamespace(__version__="2.14.1+cu132", version=SimpleNamespace(cuda="13.2"),
        cuda=SimpleNamespace(get_allocator_backend=lambda: "native",
                             get_device_capability=lambda _: (12, 0),
                             get_device_name=lambda _: "NVIDIA GeForce RTX 5070 Ti"))
    network = SimpleNamespace(layout=layout, _packed_hpo_category_offsets=None, **{
        name: SimpleNamespace(parameters=lambda: ()) for name in graphs._PREFIX_MODULES
    })
    select = graphs.PackedHpoFrameGraph.for_update
    assert select(network, _MODEL4, runtime, "cuda:0", 1024**3) is not None
    assert select(network, _MODEL4, runtime, "cuda:0", None) is None
    unlike = replace(_MODEL4, hand=replace(_MODEL4.hand, latent_size=128))
    assert select(network, unlike, runtime, "cuda:0", 1024**3) is None
    assert select(network, ModelConfigV5(), runtime, "cuda:0", 1024**3) is None
    runtime.cuda.get_device_name = lambda _: "another device"
    assert select(network, _MODEL4, runtime, "cuda:0", 1024**3) is None


def test_frame_graph_replay_count_only_tracks_completed_captured_calls():
    from types import SimpleNamespace

    from gf_training import _packed_hpo_frame_graph as graphs

    network = SimpleNamespace(_packed_hpo_category_offsets=None, **{
        name: SimpleNamespace(parameters=lambda: ()) for name in graphs._PREFIX_MODULES
    })
    graph = graphs.PackedHpoFrameGraph(network, SimpleNamespace(), "cuda:0")
    graph._call = lambda *args: args
    assert graph.replays is None
    assert graph.run(network, lambda name: name) == graphs._FIELDS
    assert graph.replays is None
    graph.replays = 0
    graph.run(network, lambda name: name)

    def fail(*_):
        raise RuntimeError("stopped replay")

    graph._call = fail
    with pytest.raises(RuntimeError, match="stopped replay"):
        graph.run(network, lambda name: name)
    assert graph.replays == 1
