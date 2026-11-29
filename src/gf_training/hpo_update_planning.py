"""Pure bounded grouping and lifetime-aware structured execution admission."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import prod
from typing import Any

from gf_common.domain import ContractError, integer
from gf_models.learner_cuda import learner_group_fixed_bytes, learner_group_metadata_bytes
from gf_models.structured_config import (
    dimensions,
    packed_frame_tensor_bytes,
    position_buffer_bytes,
    temporal_frame_width,
    temporal_window_size,
    uses_parallel_window,
)
from gf_models.structured_learning import (
    FrameStagingPlan,
    LearningCapacityError,
    candidate_operand_shapes,
    frame_operand_shapes,
    operand_shapes,
    slab_plan,
)

UpdateCapacityError=LearningCapacityError
_NativePackFit = Callable[..., bool]


@dataclass(frozen=True)
class HistoryWindowPlan:
    frames: tuple[Any, ...]
    # (endpoint ordinal, offset from its endpoint), stable across staging.
    frame_refs: tuple[tuple[int, int], ...]
    indices: tuple[tuple[int, ...], ...]  # left padding uses -1

    def locations(self, endpoints: list[tuple[int, int]], chunk: tuple[int, ...]) -> list[tuple[int, int]]:
        output = []
        for index in chunk:
            endpoint, offset = self.frame_refs[index]
            episode, position = endpoints[endpoint]
            output.append((episode, position + offset))
        return output


@dataclass(frozen=True)
class ExecutionPlan:
    staging: FrameStagingPlan | None
    estimate: dict[str,Any]
    history: HistoryWindowPlan | None = None


@dataclass(frozen=True)
class UpdateGroup:
    indices: tuple[int,...]
    shared: bool=False
    plan: ExecutionPlan | None=None


def frame_identity(frame: Any) -> Any:
    if hasattr(frame,'_banks'):
        return (id(frame._banks),tuple(sorted(frame._keys.items())),tuple(sorted(frame._scalars.items())))
    return id(frame)


def history_window_plan(endpoints: list[Any], width: int) -> HistoryWindowPlan:
    unique: dict[Any, int] = {}
    rows: list[Any] = []
    refs, indices = [], []
    for endpoint, (frames, _) in enumerate(endpoints):
        history = frames[-width:]
        selected = [-1] * (width - len(history))
        for offset, frame in enumerate(history, start=1 - len(history)):
            key = (frame.actor, frame.episode, frame_identity(frame))
            index = unique.get(key)
            if index is None:
                index = unique[key] = len(rows)
                rows.append(frame)
                refs.append((endpoint, offset))
            selected.append(index)
        indices.append(tuple(selected))
    return HistoryWindowPlan(tuple(rows), tuple(refs), tuple(indices))


def group_frames(endpoints: list[Any],model: Any,shared: bool) -> list[Any]:
    if (width := temporal_window_size(model)) is not None:
        return list(history_window_plan(endpoints, width).frames)
    if shared:
        longest: Any=endpoints[0][0]
        for history,_ in endpoints:
            if len(history)>len(longest):
                longest=history
        return list(longest)
    return [frame for frames,_ in endpoints for frame in (frames[-1:] if model.model_id=='mlp' else frames)]


def _check(tensors: dict[str,int],model: Any) -> None:
    if any(size>model.resources.max_tensor_bytes for size in tensors.values()):
        raise UpdateCapacityError('effective tensor exceeds configured64MiB capacity')


def _raw(shapes: Any,model: Any,*,split: bool) -> tuple[dict[str,int],int]:
    tensors={name:prod(shape)*size for name,(shape,size) in shapes.items()}
    _check(tensors,model)
    segments=slab_plan(shapes,model.resources.max_tensor_bytes,split=split)
    tensors.update({f'slab_{index}':sum(tensors[name] for name in segment) for index,segment in enumerate(segments)})
    return tensors,sum(prod(shape)*size for shape,size in shapes.values())


def _frame_geometry(frames: list[Any],model: Any,layout: Any) -> tuple[dict[str,int],int,int,int]:
    raw,packed=_raw(frame_operand_shapes(frames,layout),model,split=True)
    count=len(frames)
    events=max(len(frame.interval_numerics) for frame in frames)
    if uses_parallel_window(model):
        frame_tensors = packed_frame_tensor_bytes(model, layout, count, events)
        _check(frame_tensors, model)
        # Only inputs to differentiable linears, masks and layer activations
        # survive preparation. Pooling and binary feature construction are fixed.
        saved = sum(frame_tensors[name] for name in (
            "packed_card_input", "packed_card_mask", "packed_card_projection",
            "packed_actor_cards", "packed_frame_input",
        ))
        return raw | frame_tensors, sum(raw.values()) + sum(frame_tensors.values()), saved, packed
    positive=sum(bool(len(frame.interval_numerics)) for frame in frames)
    event_rows = positive
    d=dimensions(model,layout=layout)
    projected = count * model.temporal.hidden_size * 4
    tensors=dict(raw)
    tensors.update(state_input=count*layout.state_width*4,card_input=count*18*d['card_input']*4,
        card_output=count*18*model.card.output_size*4,actor_cards=count*18*d['card_actor']*4,
        frame_features=count*d['frame']*4,projected=projected,
        hand_latent=count*18*model.hand.latent_size*4,
        definition_embedding=count*18*model.card.definition_embedding*4,
        ability_embedding=count*18*model.card.ability_embedding*4,
        event_input=event_rows*events*layout.event_width*4,
        event_output=event_rows*events*model.event.hidden_size*4)
    tensors['event_gates'] = positive*events*model.event.hidden_size*3*4
    event_saved = tensors['event_input'] + tensors['event_output']*model.event.num_layers*16
    for name,widths,multiplier in (('state',model.state.hidden_sizes,1),('hand',model.hand.hidden_sizes,18),
            ('dense_temporal',(model.temporal.hidden_size,)*(model.temporal.num_layers-1)
             if model.model_id=='mlp' and temporal_window_size(model) is None else (),1)):
        for index,width in enumerate(widths):
            tensors[f'{name}_layer_{index}']=count*multiplier*width*4
    def onehot(name: str,size: int) -> None:
        tensors[name+'_int64']=size*8
        tensors[name+'_float32']=size*4
    for index,vocabulary in enumerate(layout.state_categories):
        onehot(f'state_onehot_{index}',count*(len(vocabulary)+2))
    onehot('opponent_onehot',count*18*(len(layout.card_categories[0])+2))
    for index,vocabulary in enumerate(layout.card_categories):
        if index>=2 or model.hand.kind=='direct':
            onehot(f'card_onehot_{index}',count*18*(len(vocabulary)+2))
    for index,vocabulary in enumerate(layout.event_categories):
        onehot(f'event_onehot_{index}',event_rows*events*(len(vocabulary)+2))
    hand_attention=0
    if model.hand.kind=='attention':
        tensors['hand_attention_scores']=count*model.hand.attention_heads*18*18*4
        tensors['hand_attention_feedforward']=count*18*model.hand.attention_feedforward*4
        hand_attention=model.hand.attention_layers*(2*tensors['hand_attention_scores']
            +2*tensors['hand_attention_feedforward']+8*tensors['card_output'])
    if model.hand.kind=='direct':
        tensors['hand_direct']=count*18*layout.card_direct_width*4
    _check(tensors,model)
    # Constant one-hot construction is temporary. Autograd retains concatenated
    # encoder inputs and actual differentiable layer/GRU/attention intermediates.
    saved=(tensors['state_input']+tensors['card_input']+2*tensors['card_output']
        +tensors['actor_cards']+tensors['frame_features']+2*tensors['projected']
        +tensors['hand_latent']+sum(size for name,size in tensors.items() if '_layer_' in name)
        +hand_attention+event_saved)
    return tensors,sum(tensors.values()),saved,packed


def _temporal_geometry(endpoints: list[Any],model: Any,tbptt: int,shared: bool,*,layout: Any) -> tuple[dict[str,int],int]:
    if (window := temporal_window_size(model)) is not None:
        rows = len(endpoints) * window
        features = rows * dimensions(model, layout=layout)["frame"] * 4
        hidden = len(endpoints) * model.temporal.hidden_size * 4
        tensors = {"projected_window": features, "window_indices": rows * 8, "temporal_hidden": hidden}
        _check(tensors, model)
        return tensors, features + 2 * model.temporal.num_layers * hidden + tensors["window_indices"]
    if model.model_id=='mlp':
        return {},0
    batch=1 if shared else len(endpoints)
    length=max(len(frames) for frames,_ in endpoints)
    suffix=length if shared else min(length,tbptt)
    prefix=length-suffix
    hidden=model.temporal.hidden_size
    tensors={'prefix_projected':batch*prefix*hidden*4,'suffix_projected':batch*suffix*hidden*4,
        'temporal_hidden':batch*length*hidden*4,'temporal_gates':batch*length*hidden*3*4}
    if model.model_id=='gru':
        envelope=model.temporal.num_layers*(tensors['prefix_projected']*8+tensors['suffix_projected']*20)
    else:
        heads=model.temporal.num_heads
        tensors.update(prefix_scores=batch*heads*prefix*prefix*4,
            suffix_scores=batch*heads*suffix*length*4,
            prefix_mask=batch*prefix*prefix,suffix_mask=batch*suffix*length,
            prefix_feedforward=batch*prefix*model.temporal.feedforward_size*4,
            suffix_feedforward=batch*suffix*model.temporal.feedforward_size*4,
            temporal_kv=batch*length*hidden*4)
        envelope=(2*tensors['prefix_scores']+2*tensors['prefix_feedforward']+tensors['prefix_projected']*8
            +model.temporal.num_layers*(2*tensors['suffix_scores']+2*tensors['suffix_feedforward']
                +tensors['suffix_projected']*8+4*tensors['temporal_kv']))
    _check(tensors,model)
    return tensors,envelope+2*tensors['prefix_projected']+2*tensors['suffix_projected']


def _candidate_geometry(candidates: list[Any],model: Any,binding: Any,layout: Any,*,split: bool) -> tuple[dict[str,int],int,int]:
    tensors,packed=_raw(candidate_operand_shapes(candidates,model),model,split=split)
    batch=len(candidates)
    width=max(len(tokens.kinds) for tokens in candidates)
    chunk=min(width,binding.candidate_chunk)
    first=model.heads.actor_hidden_sizes[0]
    tensors.update(candidate_features=batch*width*layout.candidate_width*4,
        candidate_gather=batch*chunk*model.max_positions*first*4,
        candidate_projection=batch*model.max_positions*19*first*4,
        global_logits=batch*width*4,
        candidate_kind_onehot_int64=batch*width*(len(layout.action_kinds)+2)*8,
        candidate_target_onehot_int64=batch*width*(len(layout.targets)+2)*8)
    for index,size in enumerate(model.heads.actor_hidden_sizes):
        tensors[f'actor_layer_{index}']=batch*chunk*size*4
    for index,size in enumerate(model.heads.critic_hidden_sizes):
        tensors[f'critic_layer_{index}']=batch*size*4
    early_projection = batch * width * first * 4 if uses_parallel_window(model) and width <= chunk else 0
    if early_projection:
        tensors['early_candidate_projection'] = early_projection
    _check(tensors,model)
    replay=sum(size for name,size in tensors.items() if name.startswith(('actor_layer_','critic_layer_')))
    envelope=(4*replay+2*tensors['candidate_gather']+2*tensors['candidate_projection']
        +2*tensors['candidate_features']+8*tensors['global_logits']
        +tensors['candidate_kind_onehot_int64']*2+tensors['candidate_target_onehot_int64']*2+early_projection)
    return tensors,envelope,packed


def _estimate(endpoints: list[Any],model: Any,binding: Any,tbptt: int,*,layout: Any,
              shared: bool,staging: FrameStagingPlan | None, mlp_width: int = 16,
              history: HistoryWindowPlan | None = None) -> dict[str,Any]:
    width = mlp_width if model.model_id == 'mlp' else 16
    if not endpoints or len(endpoints) > width:
        raise UpdateCapacityError(f'nonempty group of at most{width} endpoints required')
    fixed_bytes=learner_group_fixed_bytes(model,binding,layout=layout)
    frames=list(history.frames) if history is not None else group_frames(endpoints,model,shared)
    candidate=[tokens for _,tokens in endpoints]
    tensors,temporal=_temporal_geometry(endpoints,model,tbptt,shared,layout=layout)
    candidate_tensors,candidate_activation,candidate_packed=_candidate_geometry(candidate,model,binding,layout,split=staging is not None)
    tensors.update({'candidate.'+name:size for name,size in candidate_tensors.items()})
    prefix_indices=[]
    if model.model_id!='mlp' and not shared:
        length=len(endpoints[0][0])
        prefix=length-min(length,tbptt)
        prefix_indices=[row*length+pos for row in range(len(endpoints)) for pos in range(prefix)]
    prefix_set=set(prefix_indices)
    prefix_chunks: tuple[tuple[int,...],...]
    suffix_chunks: tuple[tuple[int,...],...]
    if staging is None:
        raw,packed=_raw(operand_shapes(frames,candidate,model,layout),model,split=False)
        tensors.update({'packed.'+name:size for name,size in raw.items()})
        prefix_chunks=(tuple(prefix_indices),) if prefix_indices else ()
        suffix_chunks=(tuple(index for index in range(len(frames)) if index not in prefix_set),)
        retained_packed=packed
    else:
        prefix_chunks,suffix_chunks=staging.prefix_chunks,staging.suffix_chunks
        retained_packed=candidate_packed
    if history is not None:
        endpoint_cards = len(endpoints) * 18 * dimensions(model, layout=layout)['card_actor'] * 4
        endpoint_indices = len(endpoints) * 8
        tensors.update(endpoint_actor_cards=endpoint_cards, endpoint_actor_indices=endpoint_indices)
        temporal += endpoint_cards + endpoint_indices
        frame_row_bytes = temporal_frame_width(model, layout=layout) * 4
        if (window_size := temporal_window_size(model)) is not None and window_size > 1:
            # The saved chunk bank (or its joined root) remains live while
            # pad materializes the extra leading zero sentinel.
            sentinel = (len(frames) + 1) * frame_row_bytes
            tensors["sentinel_history_frames"] = sentinel
            temporal += sentinel
            if len(suffix_chunks) == 1:
                # Current-card indices share the transferred window index bank.
                tensors["window_indices"] += endpoint_indices
                temporal += endpoint_indices
        if len(suffix_chunks) > 1:
            joined_frames = len(frames) * frame_row_bytes
            tensors['joined_history_frames'] = joined_frames
            # Per-chunk endpoint slices coexist with their join, or the join
            # coexists with the reordered endpoint rows. Gather indices are
            # retained for backward, including a possible final permutation.
            temporal += joined_frames + endpoint_cards + endpoint_indices
        _check(tensors, model)
    prefix_peak=prefix_packed=temporary_peak=0
    retained_activation=0
    for gradient,chunks in ((False,prefix_chunks),(True,suffix_chunks)):
        for ordinal,indices in enumerate(chunks):
            geometry,temporary,saved,packed=_frame_geometry([frames[index] for index in indices],model,layout)
            tensors.update({f'{"grad" if gradient else "prefix"}.{ordinal}.{name}':size for name,size in geometry.items()})
            if gradient:
                retained_activation+=saved
                temporary_peak=max(temporary_peak,temporary)
                if staging is not None:
                    retained_packed+=packed
            else:
                prefix_peak=max(prefix_peak,temporary)
                if staging is not None:
                    prefix_packed=max(prefix_packed,packed)
    activation=4*(retained_activation+candidate_activation+temporal+max(prefix_peak,temporary_peak))
    packed_bytes=4*(retained_packed+prefix_packed)
    metadata=learner_group_metadata_bytes(len(frames),len(endpoints))
    return {'fixed_bytes':fixed_bytes,'activation_bytes':activation,'packed_bytes':packed_bytes,
        'retained_input_bytes':retained_packed,'prefix_temporary_bytes':prefix_packed,
        'retained_frame_activation_bytes':4*retained_activation,
        'total_bytes':fixed_bytes+activation+packed_bytes+metadata,'metadata_bytes':metadata,
        'tensor_bytes':tensors,'frame_count':len(frames),'streamed':staging is not None}


def joint_estimate(endpoints: list[Any], model: Any, binding: Any, tbptt: int, *,
                   layout: Any, shared: bool = False, mlp_width: int = 16) -> dict[str, Any]:
    window = temporal_window_size(model)
    history = None if window is None else history_window_plan(endpoints, window)
    staging = None if history is None else FrameStagingPlan((), (tuple(range(len(history.frames))),))
    return _estimate(endpoints, model, binding, tbptt, layout=layout, shared=shared,
        staging=staging, mlp_width=mlp_width, history=history)


def _within(estimate: dict[str,Any],cap: int,resident: int, *,
            device_bytes: int | None = None, position_bytes: int = 0) -> None:
    if estimate['total_bytes']+resident>cap:
        raise UpdateCapacityError('retained graph/input capacity exceeds SAME learner reservation')
    if device_bytes is not None:
        integer(device_bytes,1,2**63-1)
        if estimate['total_bytes']+position_bytes>device_bytes:
            raise UpdateCapacityError('group exceeds owned learner device allowance: '
                f'resource=cuda phase=update required={estimate["total_bytes"]+position_bytes} limit={device_bytes}')


def admit_execution_plan(plan: ExecutionPlan,model: Any,binding: Any,*,reservation_bytes: int,
                         resident_bytes: int,device_bytes: int | None = None) -> None:
    """Last allocation boundary uses both original logical and independent device caps."""
    _within(plan.estimate,min(reservation_bytes,model.resources.max_owned_bytes,binding.managed_budget_bytes),
        resident_bytes,device_bytes=device_bytes,
        position_bytes=position_buffer_bytes(model))


def admit_group(rollout: Any,indices: Any,model: Any,binding: Any,tbptt: int,*,layout: Any,reservation_bytes: int,shared: bool=False,device_bytes: int | None=None) -> dict[str,Any]:
    estimate=joint_estimate([rollout.endpoint(index) for index in indices],model,binding,tbptt,layout=layout,shared=shared)
    admit_execution_plan(ExecutionPlan(None,estimate),model,binding,reservation_bytes=reservation_bytes,
        resident_bytes=rollout.resident_bytes,device_bytes=device_bytes)
    return estimate


def execution_plan(endpoints: list[Any],model: Any,binding: Any,tbptt: int,*,layout: Any,
                   reservation_bytes: int,resident_bytes: int,shared: bool=False,
                   device_bytes: int | None=None, mlp_width: int=16) -> ExecutionPlan:
    cap=min(reservation_bytes,model.resources.max_owned_bytes,binding.managed_budget_bytes)
    positions=position_buffer_bytes(model)
    window = temporal_window_size(model)
    history = None if window is None else history_window_plan(endpoints, window)
    staging = None if history is None else FrameStagingPlan((), (tuple(range(len(history.frames))),))
    try:
        estimate=_estimate(endpoints,model,binding,tbptt,layout=layout,shared=shared,
            staging=staging,mlp_width=mlp_width,history=history)
        _within(estimate,cap,resident_bytes,device_bytes=device_bytes,position_bytes=positions)
        return ExecutionPlan(staging,estimate,history)
    except UpdateCapacityError:
        pass  # Pure preallocation capacity refinement; no operation has run.
    frames=list(history.frames) if history is not None else group_frames(endpoints,model,shared)
    length=len(endpoints[0][0])
    prefix=0 if shared or model.model_id=='mlp' else length-min(length,tbptt)
    prefixes={row*length+pos for row in range(len(endpoints)) for pos in range(prefix)}
    def chunks(indices: list[int],maximum: int) -> tuple[tuple[int,...],...]:
        bins: dict[int,list[int]]={}
        for index in indices:
            bins.setdefault(len(frames[index].interval_numerics),[]).append(index)
        groups=[]
        for rows in bins.values():
            current: list[int]=[]
            for index in rows:
                trial=[*current,index]
                fits=len(trial)<=maximum
                if fits:
                    try:
                        _frame_geometry([frames[i] for i in trial],model,layout)
                    except UpdateCapacityError:
                        fits=False
                if not fits and current:
                    groups.append(tuple(current))
                    current=[]
                _frame_geometry([frames[index]],model,layout)
                current.append(index)
            if current:
                groups.append(tuple(current))
        return tuple(groups)
    suffix_indices=[index for index in range(len(frames)) if index not in prefixes]
    maximum=64
    while True:
        # Finer grad chunks reduce only live construction/gather temporaries.
        # Every chunk's graph and input storage remains in the retained sum.
        staging=FrameStagingPlan(chunks(sorted(prefixes),maximum),chunks(suffix_indices,maximum))
        estimate=_estimate(endpoints,model,binding,tbptt,layout=layout,shared=shared,
            staging=staging,mlp_width=mlp_width,history=history)
        try:
            _within(estimate,cap,resident_bytes,device_bytes=device_bytes,position_bytes=positions)
            return ExecutionPlan(staging,estimate,history)
        except UpdateCapacityError:
            if maximum==1:
                raise
            maximum=max(1,maximum//2)


def _packed_mlp_groups(endpoints: dict[int, Any], model: Any, binding: Any, tbptt: int, *,
                       layout: Any, resident_bytes: int, reservation_bytes: int, device_bytes: int | None,
                       width: int, headroom: int | None, native_pack_fits: _NativePackFit | None,
                       split_on_capacity: bool = True) -> list[UpdateGroup]:
    """Check whole padding bins once, subdividing in order on preallocation failure."""
    accepted: list[UpdateGroup] = []
    finite = temporal_window_size(model) is not None

    def admit_bin(indices: list[int]) -> None:
        pending = [indices]
        while pending:
            indices = pending.pop()
            try:
                group = [endpoints[index] for index in indices]
                if finite:
                    plan = execution_plan(group, model, binding, tbptt, layout=layout,
                        reservation_bytes=reservation_bytes, resident_bytes=resident_bytes,
                        device_bytes=device_bytes, mlp_width=width)
                    estimate = plan.estimate
                else:
                    estimate = joint_estimate(group, model, binding, tbptt, layout=layout, mlp_width=width)
                    plan = ExecutionPlan(None, estimate)
                    admit_execution_plan(plan, model, binding, reservation_bytes=reservation_bytes,
                        resident_bytes=resident_bytes, device_bytes=device_bytes)
                incremental = estimate['packed_bytes'] + estimate['activation_bytes']
                if headroom is not None and incremental > headroom:
                    raise UpdateCapacityError('packed MLP group exceeds measured CUDA headroom: '
                        f'resource=cuda phase=update required={incremental} limit={headroom}')
                if native_pack_fits is not None:
                    history_options = {'history': plan.history} if finite else {}
                    if not native_pack_fits(tuple(indices), plan.staging, **history_options):
                        raise UpdateCapacityError('native PPO padding exceeds storage/numeric reservation')
            except UpdateCapacityError:
                if not split_on_capacity or len(indices) == 1:
                    raise
                midpoint = len(indices) // 2
                pending.extend((indices[midpoint:], indices[:midpoint]))
            else:
                accepted.append(UpdateGroup(tuple(indices), plan=plan))

    lengths = {index: len(tokens.kinds) for index, (_, tokens) in endpoints.items()}
    current: list[int] = []
    total = 0
    for index in sorted(lengths, key=lengths.__getitem__):
        candidates = lengths[index]
        if current and (len(current) == width or (len(current) + 1) * candidates > 2 * (total + candidates)):
            admit_bin(current)
            current = []
            total = 0
        current.append(index)
        total += candidates
    if current:
        admit_bin(current)
    return accepted


def plan_groups(rollout: Any, logical: list[int], model: Any, binding: Any, tbptt: int, *,
                variant: str, reservation_bytes: int, layout: Any, device_bytes: int | None = None,
                mlp_width: int = 16, packed_device_headroom: int | None = None,
                _native_pack_fits: _NativePackFit | None = None) -> list[UpdateGroup]:
    if variant=='shared-prefix' and model.model_id=='mlp':
        raise ContractError('shared-prefix is sequence-only')
    if _native_pack_fits is not None and model.model_id != 'mlp':
        raise ContractError('native PPO padding requires MLP endpoints')
    endpoints={index:rollout.endpoint(index) for index in logical}
    if temporal_window_size(model) is not None:
        return _packed_mlp_groups(endpoints, model, binding, tbptt, layout=layout,
            resident_bytes=rollout.resident_bytes, reservation_bytes=reservation_bytes,
            device_bytes=device_bytes, width=mlp_width, headroom=packed_device_headroom,
            native_pack_fits=_native_pack_fits)
    if packed_device_headroom is not None or mlp_width != 16:
        if model.model_id != 'mlp' or variant != 'microbatch':
            raise ContractError('custom packed width and headroom require MLP microbatching')
        integer(mlp_width, 1)
        return _packed_mlp_groups(endpoints, model, binding, tbptt, layout=layout,
            resident_bytes=rollout.resident_bytes, reservation_bytes=reservation_bytes,
            device_bytes=device_bytes, width=mlp_width, headroom=packed_device_headroom,
            native_pack_fits=_native_pack_fits)
    if _native_pack_fits is not None and variant == 'microbatch' and len(endpoints) == len(logical):
        try:
            # For typed native MLP inputs, packed tensor and activation sizes
            # grow monotonically with a padding bin's prefixes. A fitting bin
            # therefore needs only its final estimate.
            return _packed_mlp_groups(endpoints, model, binding, tbptt, layout=layout,
                resident_bytes=rollout.resident_bytes, reservation_bytes=reservation_bytes,
                device_bytes=device_bytes, width=mlp_width, headroom=None,
                native_pack_fits=_native_pack_fits, split_on_capacity=False)
        except UpdateCapacityError:
            pass  # Use the same ordered prefix and staged refinement as before.
    bins: dict[Any,list[int]]={}
    shared_bins: dict[Any,list[int]]={}
    for index in logical:
        frames,_=endpoints[index]
        cut=max(0,len(frames)-tbptt)
        if variant=='shared-prefix' and cut==0:
            key=(frame_identity(frames[0]),frames[0].actor,frames[0].episode,cut)
            shared_bins.setdefault(key,[]).append(index)
        else:
            bins.setdefault((0,1) if model.model_id=='mlp' else (cut,min(len(frames),tbptt)),[]).append(index)
    accepted: list[UpdateGroup]=[]
    def planned(indices: list[int],shared: bool) -> UpdateGroup:
        plan=execution_plan([endpoints[i] for i in indices],model,binding,tbptt,layout=layout,
            reservation_bytes=reservation_bytes,resident_bytes=rollout.resident_bytes,shared=shared,device_bytes=device_bytes)
        return UpdateGroup(tuple(indices),shared,plan)
    def emit(indices: list[int], shared: bool) -> None:
        current: list[int]=[]
        for index in sorted(indices,key=lambda i:len(endpoints[i][1].kinds)):
            trial=[*current,index]
            width=max(len(endpoints[i][1].kinds) for i in trial)
            fits=len(trial)<=16 and len(trial)*width<=2*sum(len(endpoints[i][1].kinds) for i in trial)
            if fits:
                try:
                    execution_plan([endpoints[i] for i in trial],model,binding,tbptt,layout=layout,
                        reservation_bytes=reservation_bytes,resident_bytes=rollout.resident_bytes,shared=shared,device_bytes=device_bytes)
                except UpdateCapacityError:
                    fits=False
            if not fits:
                if current:
                    accepted.append(planned(current,shared and len(current)>1))
                current=[index]
                planned(current,False)
            else:
                current=trial
        if current:
            accepted.append(planned(current,shared and len(current)>1))
    for indices in shared_bins.values():
        longest=max((endpoints[i][0] for i in indices),key=len)
        matching=all(all(frame_identity(frame)==frame_identity(longest[pos]) for pos,frame in enumerate(endpoints[i][0])) for i in indices)
        if len(indices)>=2 and matching:
            emit(indices,True)
        else:
            for index in indices:
                length=len(endpoints[index][0])
                bins.setdefault((0,length),[]).append(index)
    for indices in bins.values():
        emit(indices,False)
    if _native_pack_fits is None:
        return accepted

    refined: list[UpdateGroup] = []
    pending: list[UpdateGroup | tuple[int, ...]] = list(reversed(accepted))
    while pending:
        item = pending.pop()
        group = item if isinstance(item, UpdateGroup) else planned(list(item), False)
        assert group.plan is not None
        if _native_pack_fits(group.indices, group.plan.staging):
            refined.append(group)
            continue
        if len(group.indices) == 1:
            raise UpdateCapacityError('native PPO padding exceeds storage/numeric reservation')
        midpoint = len(group.indices) // 2
        # Plan the right child only after accepting or rejecting the left one.
        pending.extend((group.indices[midpoint:], group.indices[:midpoint]))
    return refined
