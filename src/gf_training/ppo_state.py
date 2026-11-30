"""Bound Adam/RNG persistence for legacy numerical workers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from gf_common.domain import ContractError, Json, canonical, closed, integer
from gf_models.adam_state import capture_adam, restore_adam
from gf_models.arrays import atomic_json, sha256
from gf_models.pt import pt_descriptor, read_pt, save_pt


def save_resume(directory: Path, network: Any, optimizer: Any, shuffle: Any, steps: int, device: str,
                *, schema_version: int = 1, identity: Json | None = None) -> Json:
    identity = {} if identity is None else identity
    state = capture_adam(network, optimizer, shuffle, steps, device)
    metadata = save_pt(directory, 'resume', state)
    resume = {'schema_version': schema_version, 'state': metadata,
              'inference_digest': sha256(directory / 'inference.json'),
              'optimizer_steps': steps, 'device': device, **identity}
    atomic_json(directory / 'resume.json', resume)
    return metadata


def restore_resume(directory: Path, network: Any, optimizer: Any, shuffle: Any, device: str,
                   *, schema_version: int = 1, identity: Json | None = None) -> int:
    identity = {} if identity is None else identity
    resume = json.loads((directory / 'resume.json').read_text())
    pt_descriptor(resume.get('state'), 'resume')
    closed(resume, {'schema_version', 'state', 'inference_digest', 'optimizer_steps', 'device'} | set(identity))
    if (type(resume['schema_version']) is not int or resume['schema_version'] != schema_version
            or resume['device'] != device or any(canonical(resume[key]) != canonical(value) for key, value in identity.items())
            or resume['inference_digest'] != sha256(directory / 'inference.json')):
        raise ContractError('resume inference/device/schema mismatch')
    state = read_pt(directory, 'resume', resume['state'])
    return restore_adam(network, optimizer, shuffle, state, device, steps=integer(resume['optimizer_steps'], 0, 2**31 - 1), exact_steps=True)
