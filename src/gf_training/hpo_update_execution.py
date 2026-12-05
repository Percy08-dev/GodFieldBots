"""Private mechanisms used by the one HPO trainer's experimental loop."""
from __future__ import annotations

from typing import Any

from gf_common.domain import ContractError, Json
from gf_common.hpo_owned_tokens import _OwnedFrameTokens, _require_owned_endpoint
from gf_models.structured_config import temporal_window_size
from gf_models.structured_learning import (
    StreamedLearningWindow,
    pack_candidates,
    pack_frames,
    pack_window,
)
from gf_training.hpo_training_execution import TrainingExecutionSpec
from gf_training.hpo_update_planning import (
    ExecutionPlan,
    UpdateGroup,
    execution_plan,
    group_frames,
    plan_groups,
)

METRICS = ('policy_loss','value_mse','entropy','approx_kl','total_loss')


def endpoint_terms(logprobs: Any, values: Any, mask: Any, selected: Any,
                   old: Any, advantage: Any, target: Any, *, training: Any) -> tuple[Any,Any]:
    import torch

    from gf_training.hpo_numeric import hpo_losses
    loss,measured = hpo_losses(logprobs,values,mask,selected,old,advantage,target,
        training=training,_endpoint_terms=True)
    if not torch.isfinite(loss).all():
        raise ContractError('nonfinite HPO PPO endpoint loss')
    return loss,measured


def execution_groups(learner: Any, rollout: Any, logical: list[int], spec: TrainingExecutionSpec, *,
                     _device_bytes: int | None = None) -> list[UpdateGroup]:
    from gf_training.rust_ppo_rollout import _RustTrainingRollout

    native = type(rollout) is _RustTrainingRollout
    if spec.variant in ('metrics','packed') or (native and learner.binding.device == 'cpu'):
        return [UpdateGroup((index,)) for index in logical]
    native_options: Json = {'_native_pack_fits': rollout.pack_fits} if native else {}
    return plan_groups(rollout,logical,learner.model,learner.binding,learner.training.tbptt_length,
        variant=spec.variant,reservation_bytes=learner._training_reservation_bytes,layout=learner.network.layout,
        device_bytes=learner._training_device_bytes if _device_bytes is None else _device_bytes, **native_options)


def finite_window_forward(learner: Any, rollout: Any, indices: tuple[int, ...], endpoints: list[Any],
                          plan: ExecutionPlan, *, native: bool, packed: bool) -> tuple[Any, Any, Any]:
    history = plan.history
    assert history is not None and plan.staging is not None
    if native:
        candidates = rollout.pack(learner.network, indices, 'candidates')
    else:
        candidates = pack_candidates(learner.network, [tokens for _, tokens in endpoints],
                                     [rollout.vector(index) for index in indices])
    window = StreamedLearningWindow(candidates, history.frames, plan.staging, [],
                                    len(history.frames), candidates.transfer_count)

    def pack_history(chunk: tuple[int, ...]) -> Any:
        if native:
            return rollout.pack_history_frames(learner.network, indices, history, chunk)
        return pack_frames(learner.network, [history.frames[index] for index in chunk])

    logs, values = learner.network._learning_finite_window(
        window, history.indices, pack_history, _packed_hpo_mlp=packed,
    )
    return logs, values, window


def group_forward(learner: Any, rollout: Any, group: UpdateGroup, spec: TrainingExecutionSpec,
                  forward: Any, *, _device_bytes: int | None = None) -> tuple[Any, Any, Any, Any, int, int]:
    logs, values, raw, window, frames, copies = _group_operands(
        learner, rollout, group, spec, forward, _device_bytes=_device_bytes)
    loss, metrics = endpoint_terms(logs, values, raw['mask'], raw['selected'], *raw['vectors'],
        training=learner.training)
    return loss, metrics, window, None, frames, copies


def final_policy_change(learner: Any, rollout: Any, spec: TrainingExecutionSpec, forward: Any, *,
                        _device_bytes: int | None) -> Any:
    """Re-score every selected endpoint with the post-Adam policy."""
    torch = learner.torch
    device = learner.binding.device
    cuda_devices = [] if device == 'cpu' else [torch.device(device).index]
    network = learner.network
    training = network.training
    graph = network._packed_hpo_frame_graph
    try:
        with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
            network.eval()
            network._packed_hpo_frame_graph = None
            network._hpo_final_probe = True
            result = torch.zeros(2, dtype=torch.float64, device=device)
            width = learner.training.minibatch_size
            for start in range(0, len(rollout), width):
                logical = list(range(start, min(start + width, len(rollout))))
                for group in execution_groups(learner, rollout, logical, spec, _device_bytes=_device_bytes):
                    logs, values, raw, window, _, _ = _group_operands(
                        learner, rollout, group, spec, forward, _device_bytes=_device_bytes)
                    chosen = logs.gather(1, raw['selected'][:, None]).squeeze(1)
                    kl = (raw['vectors'][0] - chosen).masked_fill(~torch.isfinite(values), torch.nan)
                    clip = ((-kl).exp() - 1).abs() > learner.training.clip_range
                    result += torch.stack((kl.sum(dtype=torch.float64), clip.sum(dtype=torch.float64)))
                    del logs, values, raw, window
            return result
    finally:
        network._hpo_final_probe = False
        network.train(training)
        network._packed_hpo_frame_graph = graph


def _group_operands(learner: Any, rollout: Any, group: UpdateGroup, spec: TrainingExecutionSpec,
                    forward: Any, *, _device_bytes: int | None) -> tuple[Any, Any, Any, Any, int, int]:
    from gf_training.rust_ppo_rollout import _RustTrainingRollout

    torch = learner.torch
    native = type(rollout) is _RustTrainingRollout
    device_bytes = learner._training_device_bytes if _device_bytes is None else _device_bytes
    endpoints = [rollout.endpoint(index) for index in group.indices]
    for frames,candidates in endpoints:
        if type(frames[0]) is _OwnedFrameTokens:
            _require_owned_endpoint(frames,candidates)
    lengths=[len(frames) for frames,_ in endpoints]
    suffix = learner._suffix_length(lengths[0])
    if spec.variant=='metrics' and not native:
        frames,candidates = endpoints[0]
        logs,value,_ = forward(frames,candidates,suffix_length=suffix)
        mask = torch.ones((1,len(candidates.kinds)),dtype=torch.bool,device=learner.binding.device)
        selected,old,_,advantage,target=rollout.vector(group.indices[0])
        selected_t = learner.network._tensor([selected], dtype=torch.int64)
        targets = [learner.network._tensor([number], dtype=torch.float32) for number in (old, advantage, target)]
        window_size = temporal_window_size(learner.model)
        frames_encoded = (min(lengths[0], window_size) if window_size is not None else
                          1 if learner.model.model_id == 'mlp' else lengths[0])
        raw = {'mask': mask, 'selected': selected_t, 'vectors': targets}
        return logs[None], value[None], raw, None, frames_encoded, 4
    plan=group.plan or execution_plan(endpoints,learner.model,learner.binding,learner.training.tbptt_length,
        layout=learner.network.layout,reservation_bytes=learner._training_reservation_bytes,
        resident_bytes=rollout.resident_bytes,shared=group.shared,device_bytes=device_bytes)
    if device_bytes is not None:
        from gf_training.hpo_update_planning import admit_execution_plan
        admit_execution_plan(plan,learner.model,learner.binding,reservation_bytes=learner._training_reservation_bytes,
            resident_bytes=rollout.resident_bytes,device_bytes=device_bytes)
    if plan.history is not None:
        logs, values, finite_window = finite_window_forward(
            learner, rollout, group.indices, endpoints, plan, native=native,
            packed=native and learner.binding.device != 'cpu' and spec.variant == 'microbatch',
        )
        raw = finite_window.operands
        return logs, values, raw, finite_window, finite_window.frame_count, finite_window.transfer_count
    frames=group_frames(endpoints,learner.model,group.shared)
    window: Any
    if native:
        scalar = learner.binding.device == 'cpu' or spec.variant in ('metrics', 'packed')
        graph = getattr(learner.network, '_packed_hpo_frame_graph', None)
        if graph is not None:
            packed = not scalar and plan.staging is None
            rows = len(group.indices)
            fits = False
            if graph.needs_admission(rows, packed=packed):
                from gf_training.hpo_update_planning import UpdateCapacityError

                assert device_bytes is not None
                charge = graph.charge_bytes
                if device_bytes > charge:
                    limit = min(learner._training_reservation_bytes,
                                learner.model.resources.max_owned_bytes, learner.binding.managed_budget_bytes)
                    try:
                        admit_execution_plan(plan, learner.model, learner.binding,
                            reservation_bytes=limit - charge, resident_bytes=rollout.resident_bytes,
                            device_bytes=device_bytes - charge)
                    except UpdateCapacityError:
                        pass  # The original eager plan has already been admitted.
                    else:
                        fits = True
            graph.prepare(rows, packed=packed, fits=fits)
        if plan.staging is not None and not scalar:
            candidates = rollout.pack(learner.network, group.indices, 'candidates')
            window = StreamedLearningWindow(candidates, tuple(frames), plan.staging, [], len(frames), candidates.transfer_count)
            def pack_native_frames(indices: tuple[int, ...]) -> Any:
                return rollout.pack(learner.network, tuple(group.indices[index] for index in indices), 'frames')
            logs, values = learner.network._learning_streamed(window, lengths, suffix, _pack_frames=pack_native_frames)
        else:
            if plan.staging is not None:
                from gf_training.hpo_update_planning import admit_group
                admit_group(rollout, group.indices, learner.model, learner.binding, learner.training.tbptt_length,
                    layout=learner.network.layout, reservation_bytes=learner._training_reservation_bytes,
                    device_bytes=device_bytes)
            window = rollout.pack(learner.network, group.indices)
            if scalar:
                logs, values = learner.network._learning_serial(window, *endpoints[0], suffix)
            else:
                # The packed MLP plan covers FP32 one-hot tensors and one retained candidate chunk.
                logs, values = learner.network._learning_forward(
                    window, lengths, suffix, _packed_hpo_mlp=learner.model.model_id == 'mlp',
                )
    elif plan.staging is not None and spec.variant!='packed':
        vectors = [rollout.vector(index) for index in group.indices]
        candidates=pack_candidates(learner.network,[tokens for _,tokens in endpoints],vectors)
        window=StreamedLearningWindow(candidates,tuple(frames),plan.staging,[],len(frames),candidates.transfer_count)
        logs,values=learner.network._learning_streamed(window,lengths,suffix,shared=group.shared)
    else:
        vectors = [rollout.vector(index) for index in group.indices]
        if plan.staging is not None:
            from gf_training.hpo_update_planning import admit_group
            admit_group(rollout,group.indices,learner.model,learner.binding,learner.training.tbptt_length,
                layout=learner.network.layout,reservation_bytes=learner._training_reservation_bytes,shared=group.shared,
                device_bytes=device_bytes)
        window=pack_window(learner.network,frames,[tokens for _,tokens in endpoints],vectors)
        if spec.variant=='packed':
            logs,values=learner.network._learning_serial(window,*endpoints[0],suffix)
        else:
            logs,values=learner.network._learning_forward(window,lengths,suffix,shared=group.shared)
    raw=window.operands
    return logs, values, raw, window, len(frames), window.transfer_count
