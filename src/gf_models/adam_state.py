"""Raw Adam and RNG checkpoint state shared by all PPO learners."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from gf_common.domain import ContractError, Json, canonical, closed, integer
from gf_models.arrays import MAX_ARRAY_BYTES
from gf_models.pt import cpu_tensor


def _cpu(value: Any) -> Any:
    import torch

    if isinstance(value, torch.Tensor):
        return cpu_tensor(value)
    if type(value) is dict:
        return {key: _cpu(item) for key, item in value.items()}
    if type(value) is list:
        return [_cpu(item) for item in value]
    return value


def _parameter_order(network: Any, optimizer: Any) -> dict[str, Any]:
    parameters = dict(network.named_parameters())
    if (len(optimizer.param_groups) != 1
            or len(optimizer.param_groups[0]['params']) != len(parameters)
            or any(actual is not expected for actual, expected in zip(
                optimizer.param_groups[0]['params'], parameters.values(), strict=True))):
        raise ContractError('Adam parameter ownership/order mismatch')
    return parameters


def capture_adam(network: Any, optimizer: Any, shuffle: Any, steps: int, device: str) -> Json:
    import torch

    names = list(_parameter_order(network, optimizer))
    if type(optimizer) is not torch.optim.Adam or type(shuffle) is not np.random.Generator or type(shuffle.bit_generator) is not np.random.PCG64:
        raise ContractError('checkpoint requires standard Adam and PCG64 shuffle')
    return {'optimizer': _cpu(optimizer.state_dict()), 'parameter_names': names,
        'optimizer_steps': integer(steps, 0, 2**31 - 1),
        'torch_cpu_rng': torch.get_rng_state(),
        'torch_cuda_rng': torch.cuda.get_rng_state_all() if device != 'cpu' else [],
        'shuffle_rng': shuffle.bit_generator.state}


def _checked_rng(tensor: Any) -> None:
    import torch

    if (type(tensor) is not torch.Tensor or tensor.device.type != 'cpu' or tensor.dtype != torch.uint8
            or tensor.ndim != 1 or not tensor.is_contiguous() or not 0 < tensor.numel() <= MAX_ARRAY_BYTES):
        raise ContractError('invalid Torch RNG byte vector')


def _checked_shuffle(payload: Any) -> None:
    shuffle = closed(payload, {'bit_generator', 'state', 'has_uint32', 'uinteger'})
    nested = closed(shuffle['state'], {'state', 'inc'})
    if shuffle['bit_generator'] != 'PCG64' or integer(nested['inc'], 1, 2**128 - 1) % 2 != 1:
        raise ContractError('invalid PCG64 shuffle stream')
    integer(nested['state'], 0, 2**128 - 1)
    integer(shuffle['has_uint32'], 0, 1)
    integer(shuffle['uinteger'], 0, 2**32 - 1)


def validate_adam(payload: Json, shapes: dict[str, tuple[int, ...]], *, steps: int, cuda_count: int,
                  options: dict[str, Any], parameter_order: list[str] | None = None,
                  exact_steps: bool = False) -> None:
    """Check the raw state against the saved model and actual execution recipe."""
    import torch

    closed(payload, {'optimizer', 'parameter_names', 'optimizer_steps', 'torch_cpu_rng', 'torch_cuda_rng', 'shuffle_rng'})
    integer(payload['optimizer_steps'], steps, steps)
    names = payload['parameter_names']
    if (type(names) is not list or len(names) != len(shapes)
            or any(type(name) is not str for name in names) or set(names) != set(shapes)
            or parameter_order is not None and names != parameter_order):
        raise ContractError('Adam named parameter order differs')
    optimizer = closed(payload['optimizer'], {'state', 'param_groups'})
    groups = optimizer['param_groups']
    if type(groups) is not list or len(groups) != 1:
        raise ContractError('single canonical Adam group required')
    group = closed(groups[0], {'params', *options})
    ids = group['params']
    if type(ids) is not list or len(ids) != len(names) or any(type(i) is not int or i != j for j, i in enumerate(ids)):
        raise ContractError('Adam parameter order differs')
    if canonical({k: v for k, v in group.items() if k != 'params'}) != canonical(options):
        raise ContractError('Adam execution options differ')
    states = optimizer['state']
    if type(states) is not dict or any(type(idx) is not int or not 0 <= idx < len(ids) for idx in states):
        raise ContractError('Adam state references a foreign parameter')
    if exact_steps and steps and len(states) != len(ids):
        raise ContractError('legacy Adam requires state for each parameter')
    for idx, state in states.items():
        closed(state, {'step', 'exp_avg', 'exp_avg_sq'})
        step = state['step']
        if type(step) is not torch.Tensor or step.device.type != 'cpu' or step.dtype != torch.float32 or step.shape:
            raise ContractError('invalid Adam step tensor')
        count = float(step)
        if not count.is_integer() or not 1 <= count <= steps or exact_steps and count != steps:
            raise ContractError('invalid Adam step count')
        for key in ('exp_avg', 'exp_avg_sq'):
            moment = state[key]
            if (type(moment) is not torch.Tensor or moment.device.type != 'cpu' or moment.dtype != torch.float32
                    or moment.shape != shapes[names[idx]] or moment.requires_grad or not moment.is_contiguous()):
                raise ContractError('Adam moment shape or type mismatch')
            array = moment.numpy()
            if not np.isfinite(array).all() or key == 'exp_avg_sq' and np.any(array < 0):
                raise ContractError('invalid Adam moment or variance')
    _checked_rng(payload['torch_cpu_rng'])
    try:
        torch.Generator(device='cpu').set_state(payload['torch_cpu_rng'])
    except RuntimeError as exc:
        raise ContractError('invalid CPU RNG state') from exc
    cuda = payload['torch_cuda_rng']
    if type(cuda) is not list or len(cuda) != cuda_count:
        raise ContractError('CUDA RNG count differs')
    for tensor in cuda:
        _checked_rng(tensor)
    _checked_shuffle(payload['shuffle_rng'])


def restore_adam(network: Any, optimizer: Any, shuffle: Any, payload: Json, device: str, *,
                 steps: int, exact_steps: bool = False) -> int:
    import torch

    parameters = _parameter_order(network, optimizer)
    declared = optimizer.state_dict()['param_groups'][0]
    shapes = {name: tuple(parameter.shape) for name, parameter in parameters.items()}
    cuda_count = torch.cuda.device_count() if device != 'cpu' else 0
    validate_adam(payload, shapes, steps=steps, cuda_count=cuda_count, parameter_order=list(parameters),
        options={key: value for key, value in declared.items() if key != 'params'}, exact_steps=exact_steps)
    for index, state in enumerate(payload['torch_cuda_rng']):
        torch.Generator(device=f'cuda:{index}').set_state(state)
    # Optimizer.load_state_dict can keep a reference to CPU tensors; copies
    # here keep a cold/shared checkpoint owner independent of live training.
    checkpoint = payload['optimizer']
    if device == 'cpu':
        checkpoint = _cpu(checkpoint)
    else:
        # Adam moves its moments to the parameter device. The standard
        # non-capturable recipe keeps each step tensor on the CPU.
        checkpoint = {**checkpoint, 'state': {index: {**state, 'step': state['step'].clone()}
            for index, state in checkpoint['state'].items()}}
    optimizer.load_state_dict(checkpoint)
    shuffle.bit_generator.state = payload['shuffle_rng']
    torch.set_rng_state(payload['torch_cpu_rng'])
    if cuda_count:
        torch.cuda.set_rng_state_all(payload['torch_cuda_rng'])
    return steps


def weight_shapes(tensors: Any, expected: dict[str, tuple[int, ...]]) -> None:
    import torch

    if not isinstance(tensors, dict) or set(tensors) != set(expected):
        raise ContractError('PPO weight keys mismatch')
    for name, shape in expected.items():
        value = tensors[name]
        if (type(value) is not torch.Tensor or value.device.type != 'cpu' or value.dtype != torch.float32
                or value.shape != shape or value.requires_grad or not value.is_contiguous()
                or not np.isfinite(value.numpy()).all()):
            raise ContractError('PPO weight shape/type mismatch')


def capture_weights(network: Any) -> dict[str, Any]:
    source = network.state_dict()
    tensors = {name: cpu_tensor(value) for name, value in source.items()}
    weight_shapes(tensors, {name: tuple(value.shape) for name, value in source.items()})
    return tensors


def restore_pt_weights(network: Any, tensors: Any) -> None:
    weight_shapes(tensors, {name: tuple(value.shape) for name, value in network.state_dict().items()})
    network.load_state_dict(tensors, strict=True)


def stat_identities(directory: Path, files: Json) -> dict[str, tuple[int, ...]]:
    """Capture file identity at the producer's successful publication boundary."""
    import stat

    from gf_models.pt import file_identity
    result = {}
    for name in files:
        path = directory / name
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise ContractError('original saved checkpoint requires regular files')
        result[name] = file_identity(info)
    return result
