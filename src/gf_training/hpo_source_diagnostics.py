"""Observations from selected PPO inputs and sealed game reports."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from itertools import groupby
from operator import itemgetter
from typing import Any

import numpy as np

from gf_common.domain import Json
from gf_common.schedule import episode_seats, scheduled_seats
from gf_common.training_opponents import resolved_training_opponent_weights, training_opponents
from gf_training.ppo import gae


def learner_terminal_reward(outcome: Any, viewer: int) -> int:
    return 0 if outcome == 'draw' else 1 if outcome['win']['winner'] == viewer else -1


def collection_diagnostics(manifest: Json, episodes: Sequence[tuple[str, int, int]],
                           locations: Sequence[tuple[int, int]], completed_updates: int) -> tuple[tuple[str, ...], Json]:
    """Join the sealed per-game result to the schedule and learner-seat selection."""
    schema = manifest.get('schedule_schema_version', 4)
    specs = {spec['episode_id']: spec for group in manifest['schedule'] for spec in group['episodes']}
    episode_roles: dict[str, str] = {}
    players = Counter((episode, viewer) for episode, viewer, _ in episodes)
    decision_counts = {(episode, viewer): count for episode, viewer, count in episodes}
    lengths: dict[str, list[int]] = defaultdict(list)
    outcomes: dict[str, Counter[int]] = defaultdict(Counter)
    learner_players: Counter[str] = Counter()
    inference: Counter[str] = Counter()
    usage = manifest.get('service_usage')
    neural = usage['bindings'] if usage is not None else {}
    results = manifest['episodes']
    game_actions = 0
    for result in results:
        episode = result['episode_id']
        spec = specs[episode]
        labels = spec['policies']
        seats = scheduled_seats(episode_seats(spec, schema=schema), explicit=schema == 5)
        role = spec['opponent_role'] if schema == 5 else labels[2 - seats[0]]
        episode_roles[episode] = role
        length = result['decisions']
        lengths[role].append(length)
        game_actions += length
        for viewer in seats:
            learner_players[role] += players[episode, viewer]
            if result['end_kind'] == 'natural':
                outcomes[role][learner_terminal_reward(result['outcome'], viewer)] += 1
        if all(label in neural for label in labels):
            inference[role] += length
        else:
            inference[role] += sum(decision_counts.get((episode, viewer), 0)
                                   for viewer in seats if labels[viewer - 1] in neural)

    roles = tuple(episode_roles[episode] for episode, _, _ in episodes)
    selected = Counter(roles[episode] for episode, _ in locations)
    descriptor = training_opponents(manifest['config'])
    configured = descriptor['weights'] if descriptor is not None and descriptor['version'] == '2' else {}
    resolved = (resolved_training_opponent_weights(descriptor, completed_updates=completed_updates)
                if descriptor is not None and configured else {})
    update: Json = {'progress/game_actions': game_actions}
    inference_reconciled = False
    if usage is not None:
        count = usage['end']['accepted'] - usage['start']['accepted']
        update['progress/inference_decisions'] = count
        inference_reconciled = sum(inference.values()) == count
    opponents = {}
    for role in sorted(configured.keys() | lengths.keys()):
        games = lengths[role]
        actual = len(games)
        wins, losses, draws = (outcomes[role][value] for value in (1, -1, 0))
        measured = wins + losses + draws
        row = {'actual_games': actual, 'actual_game_ratio': actual / len(results),
            'learner_player_count': learner_players[role], 'used_decisions': selected[role],
            'used_decision_ratio': selected[role] / len(locations), 'wins': wins, 'losses': losses, 'draws': draws}
        if role in configured:
            row.update(configured_weight=float(configured[role]), resolved_weight=float(resolved.get(role, 0)))
        if inference_reconciled:
            row['inference_decisions'] = inference[role]
        if measured:
            row.update(win_rate=wins / measured, score_rate=(wins + .5 * draws) / measured)
        if actual:
            p50, p95 = np.percentile(games, (50, 95))
            row.update(game_length_mean=sum(games) / actual, game_length_p50=float(p50), game_length_p95=float(p95))
        opponents[role] = row
    return roles, {'update': update, 'opponents': opponents}


def _rollout_statistics(rows: np.ndarray, *, percentiles: bool) -> Json:
    predictions, targets, raw = rows.T[:3]
    means, stds = rows.mean(axis=0), rows.std(axis=0)
    names = ('value_prediction', 'value_target', 'advantage_raw', 'advantage_normalized', 'reward')
    result = {f'{name}_mean': float(mean) for name, mean in zip(names, means, strict=True)}
    result.update({f'{name}_std': float(std) for name, std in zip(names, stds, strict=True)})
    residuals = targets - predictions
    result['value_mse'] = float(np.mean(residuals ** 2))
    target_variance = stds[1] ** 2
    if target_variance > 1e-12:
        result['explained_variance'] = float(1 - residuals.var() / target_variance)
    if percentiles:
        numbers = np.percentile(raw, (0, 5, 50, 95, 100))
        result.update({f'advantage_raw_{name}': float(number)
                       for name, number in zip(('min', 'p05', 'p50', 'p95', 'max'), numbers, strict=True)})
    return result


def rollout_diagnostics(locations: Sequence[tuple[int, int]],
                        columns: Callable[[int], tuple[Any, Any, Any, int, Any]],
                        gae_lambda: float, roles: Sequence[str] = ()) -> Json:
    """Reduce only actual selected endpoints and discard temporary scalar columns.

    The callback provides full-trajectory prediction, normalized advantage,
    target, terminal reward and optionally original raw advantage columns.
    """
    rows = np.empty((len(locations), 5), dtype=np.float64)
    role_rows: dict[str, list[np.ndarray]] = defaultdict(list)
    cursor = 0
    for episode, items in groupby(locations, key=itemgetter(0)):
        positions = np.fromiter((position for _, position in items), dtype=np.intp)
        predictions, normalized, targets, reward, raw = columns(episode)
        if raw is None:
            raw, _ = gae(predictions, reward, lam=gae_lambda)
        selected = rows[cursor:cursor + len(positions)]
        selected[:, 0] = np.asarray(predictions)[positions]
        selected[:, 1] = np.asarray(targets)[positions]
        selected[:, 2] = raw[positions]
        selected[:, 3] = np.asarray(normalized)[positions]
        selected[:, 4] = (positions == len(predictions) - 1) * reward
        if roles:
            role_rows[roles[episode]].append(selected)
        cursor += len(positions)
    update = {}
    for name, value in _rollout_statistics(rows, percentiles=True).items():
        prefix = name.split('_', 1)[0]
        category = prefix if prefix in ('advantage', 'reward') else 'critic'
        update[f'{category}/{name}'] = value
    opponents = {}
    for role, parts in role_rows.items():
        statistics = _rollout_statistics(np.concatenate(parts) if len(parts) > 1 else parts[0], percentiles=False)
        statistics['rollout_value_mse'] = statistics.pop('value_mse')
        opponents[role] = statistics
    return {'update': update, 'opponents': opponents}
