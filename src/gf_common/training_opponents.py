"""Closed opt-in training curriculum identity, never an inference architecture."""
from __future__ import annotations

import re
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any

from gf_common.card_instance import ActionConfigV3
from gf_common.card_instance_rules import card_instance_rules
from gf_common.domain import ContractError, Json, RuntimePolicyBinding, closed, integer
from gf_common.refresh_heuristic import RefreshOptions, parse_refresh_options, refresh_policy_label

LEGACY_HPO_RECIPE = 'hpo-ppo-v1'
CURRICULUM_HPO_RECIPE = 'hpo-ppo-v2'
_BASELINES = ('heuristic', 'heuristic_refresh', 'self')
_GENERATION = re.compile(r'gen-([1-9][0-9]*)')
_CANONICAL_WEIGHT = re.compile(r'0|1|0\.[0-9]*[1-9]')


def _opponent_order(name: Any) -> tuple[int, int, str]:
    if type(name) is str:
        if name in _BASELINES:
            return _BASELINES.index(name), 0, ''
        match = _GENERATION.fullmatch(name)
        if match is not None:
            distance = match[1]
            return len(_BASELINES), len(distance), distance
    raise ContractError('unsupported training opponent weight name')


def _weight(value: Any) -> Decimal:
    if type(value) is str:
        if _CANONICAL_WEIGHT.fullmatch(value) is None:
            raise ContractError('training opponent weight requires a canonical decimal')
    elif type(value) not in (Decimal, int, float):
        raise ContractError('training opponent weight must be numeric')
    try:
        weight = value if type(value) is Decimal else Decimal(str(value) if type(value) is float else value)
    except InvalidOperation as error:
        raise ContractError('invalid training opponent weight') from error
    if not weight.is_finite() or not 0 <= weight <= 1:
        raise ContractError('training opponent weight must be finite and between 0 and 1')
    return weight


def _generation_interval(value: Any) -> int:
    if type(value) is not int or value < 1:
        raise ContractError('generation_interval_updates requires a positive integer')
    return value


def _curriculum_descriptor(value: Json) -> Json:
    raw = closed(value, {'version', 'generation_interval_updates', 'weights'})
    interval = _generation_interval(raw['generation_interval_updates'])
    weights = raw['weights']
    if type(weights) is not dict or not weights:
        raise ContractError('training opponent weights require a nonempty table')
    parsed = {name: _weight(weights[name]) for name in sorted(weights, key=_opponent_order)}
    # For an exact sum of one, every decimal place down to the last nonzero
    # digit must generate a carry. Each carry consumes nine unit digits, so
    # the deepest place cannot exceed the number of supplied digits. This
    # rejects tiny unmatched exponents before constructing huge denominators.
    places, supplied = 0, 0
    for weight in parsed.values():
        if weight == 0:
            continue
        _, digits, exponent = weight.as_tuple()
        assert isinstance(exponent, int)
        supplied += len(digits)
        trailing_zeroes = len(digits) - len(bytes(digits).rstrip(b'\0'))
        places = max(places, -exponent - trailing_zeroes)
    if places > supplied or sum(map(Fraction, parsed.values())) != 1:
        raise ContractError('training opponent weights must sum exactly to 1')
    return {'version': '2', 'generation_interval_updates': interval,
        'weights': {name: '0' if weight == 0 else '1' if weight == 1 else format(weight, 'f').rstrip('0')
                    for name, weight in parsed.items()}}


def parse_training_opponents(value: Json, *, hpo6: bool = False) -> Json:
    if type(value) is dict and value.get('version') == '2':
        if not hpo6:
            raise ContractError('training_opponents version 2 requires HPO6')
        return _curriculum_descriptor(value)
    raw = closed(value, {'version', 'preset', 'refresh'})
    if raw['version'] != '1' or raw['preset'] != 'mixed-refresh-16-v1':
        raise ContractError('unsupported training_opponents descriptor')
    return {'version': '1', 'preset': 'mixed-refresh-16-v1',
        'refresh': asdict(parse_refresh_options(raw['refresh']))}


def training_opponents(config: Json) -> Json | None:
    """Read the declared curriculum from its owning effective settings."""
    if 'hpo_spec' in config:
        if 'training_opponents' in config:
            raise ContractError('HPO training_opponents belongs exclusively to hpo_spec')
        spec = config['hpo_spec']
        if type(spec) is not dict or type(spec.get('schema_version')) is not int:
            raise ContractError('explicit HPO spec required')
        if spec['schema_version'] == 1:
            if 'training_opponents' in spec:
                raise ContractError('HPO spec1 forbids training_opponents')
            return None
        if spec['schema_version'] in (3,4,5,6) and 'training_opponents' not in spec:
            return None
        if spec['schema_version'] not in (2, 3, 4, 5, 6) or 'training_opponents' not in spec:
            raise ContractError('HPO spec2 requires training_opponents')
        hpo6 = spec['schema_version'] == 6
        result = parse_training_opponents(spec['training_opponents'], hpo6=hpo6)
        if result['version'] == '2':
            if config['hpo_spec']['training_opponents'] != result:
                raise ContractError('HPO6 training opponent weights must use canonical decimal strings')
        elif spec.get('training_recipe', {}).get('collection_games') != 16:
            raise ContractError('mixed-refresh-16-v1 requires collection_games=16')
        return result
    return parse_training_opponents(config['training_opponents']) if 'training_opponents' in config else None


def refresh_opponent(actions: ActionConfigV3, descriptor: Json) -> tuple[str, RuntimePolicyBinding]:
    parsed = parse_training_opponents(descriptor, hpo6=True)
    options = RefreshOptions() if parsed['version'] == '2' else parse_refresh_options(parsed['refresh'])
    label = refresh_policy_label(actions, card_instance_rules(), options)
    return label, RuntimePolicyBinding('heuristic_refresh', asdict(options))


def opponent_generation_update(name: str, *, completed_updates: int,
                               generation_interval_updates: int) -> int | None:
    _, _, distance = _opponent_order(name)
    if not distance:
        raise ContractError('expected a historical training opponent')
    interval = _generation_interval(generation_interval_updates)
    elapsed = integer(completed_updates, 0, 2**63 - 1) // interval
    limit = str(elapsed)
    if (len(distance), distance) > (len(limit), limit):
        return None
    return (elapsed - int(distance) + 1) * interval


def resolved_training_opponent_weights(descriptor: Json, *, completed_updates: int) -> dict[str, Fraction]:
    """Normalize eligible configured roles before rounding to whole games."""
    completed = integer(completed_updates, 0, 2**63 - 1)
    parsed = parse_training_opponents(descriptor, hpo6=True)
    if parsed['version'] != '2':
        raise ContractError('exact allocation requires training opponents version 2')
    interval = parsed['generation_interval_updates']
    active = {name: Fraction(Decimal(weight)) for name, weight in parsed['weights'].items()
              if weight != '0' and (name in _BASELINES or opponent_generation_update(name,
                  completed_updates=completed, generation_interval_updates=interval) is not None)}
    if not active:
        raise ContractError('no eligible positive training opponent weights at this update')
    total = sum(active.values(), start=Fraction(0))
    return {name: weight / total for name, weight in active.items()}


def allocate_training_opponents(descriptor: Json, *, collection_games: int,
                                completed_updates: int) -> tuple[tuple[str, int], ...]:
    """Split games using exact ratios and the curriculum's stable tie order."""
    games = integer(collection_games, 1, 65536)
    weights = resolved_training_opponent_weights(descriptor, completed_updates=completed_updates)
    counts = {name: games * weight // 1 for name, weight in weights.items()}
    largest = max(weights, key=weights.__getitem__)
    counts[largest] += games - sum(counts.values())
    return tuple((name, count) for name, count in counts.items() if count)
