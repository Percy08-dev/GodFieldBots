"""Versioned training data and saved verification for Rust-player PPO."""

from __future__ import annotations

from typing import Any

from gf_common.domain import ContractError, Json, closed

TRAINING_DATA = 'rust-ppo-training-v1'
PACK_AUDIT = 'sealed-pack-custody-v2'
NATIVE_ROLLOUT_SCHEMA = 9
NATIVE_HPO_ROLLOUT_SCHEMA = 10


def validate_source_mode(value: Any) -> Json:
    mode = closed(value, {'training_data', 'audit'})
    if mode['training_data'] != TRAINING_DATA or mode['audit'] != PACK_AUDIT:
        raise ContractError('unsupported Rust PPO source recipe')
    return mode


def native_rollout_schema(manifest: Json, *, hpo: bool, expected_source: Json | None = None) -> int:
    """Validate the exact ordinary/HPO Native schema and its Source recipe."""
    schema = manifest.get('schema_version')
    supported = (8, NATIVE_HPO_ROLLOUT_SCHEMA) if hpo else (7, NATIVE_ROLLOUT_SCHEMA)
    if type(schema) is not int or schema not in supported:
        raise ContractError('unsupported Native PPO rollout schema')
    mode = validate_source_mode(manifest.get('ppo_source'))
    if expected_source is not None and mode != validate_source_mode(expected_source):
        raise ContractError('rollout source recipe differs from saved operation')
    return schema


def source_mode(effective: Json) -> Json | None:
    run = effective.get('run', {})
    return validate_source_mode(run['ppo_source']) if 'ppo_source' in run else None


def source_encoder(effective: Json) -> str:
    return 'canonical-rust' if source_mode(effective) is not None else 'canonical-python'
