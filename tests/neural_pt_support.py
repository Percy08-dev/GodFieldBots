"""Numerical comparisons for the actual neural PT files used in tests."""

from pathlib import Path
from typing import Any

import numpy as np

from gf_models.pt import pack_rollout, read_pt, save_pt, unpack_rollout


def read_rollout_arrays(directory: Path, descriptor: dict[str, Any]) -> dict[str, Any]:
    return unpack_rollout(read_pt(directory, 'rollout', descriptor))


def write_rollout_arrays(directory: Path, arrays: dict[str, Any]) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'rollout.pt').unlink(missing_ok=True)
    return save_pt(directory, 'rollout', pack_rollout(arrays))


def rewrite_checkpoint_payload(directory: Path, prefix: str, payload: Any) -> dict[str, Any]:
    (directory / (prefix + '.pt')).unlink()
    return save_pt(directory, prefix, payload)


def snapshot_tensors(directory: Path, descriptor: dict[str, Any]) -> dict[str, Any]:
    """Flatten only for equal-value assertions across saved generations."""
    prefix = Path(descriptor['file']).stem
    payload = read_pt(directory, prefix, descriptor)
    if prefix == 'weights':
        return {key: value.numpy() for key, value in payload.items()}
    result = {'rng.torch_cpu': payload['torch_cpu_rng'].numpy()}
    result.update({f'rng.torch_cuda.{index}': value.numpy()
        for index, value in enumerate(payload['torch_cuda_rng'])})
    for index, state in payload['optimizer']['state'].items():
        name = payload['parameter_names'][index]
        result.update({f'adam.{name}.{key}': value.numpy() for key, value in state.items()})
    return result


def describe_arrays(arrays: dict[str, Any]) -> dict[str, Any]:
    return {name: {'dtype': str(np.asarray(value).dtype), 'shape': list(value.shape), 'bytes': value.nbytes}
        for name, value in arrays.items()}
