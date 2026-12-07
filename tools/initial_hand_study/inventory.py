"""Inventory the extracted initial-hand population in game units."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

Json = dict[str, Any]
OUTCOME = {-1: 'losses', 0: 'draws', 1: 'wins'}
TABLES = {
    'updates': ('dataset', 'update', 'generation', 'split', 'role', 'games', 'wins', 'draws',
                'losses', 'critic_first_available'),
    'generations': ('dataset', 'generation', 'split', 'role', 'games', 'wins', 'draws',
                    'losses', 'critic_first_available'),
    'cards': ('dataset', 'seat', 'card', 'kind', 'state', 'count'),
    'policies': ('dataset', 'role', 'seat', 'policy_id', 'checkpoint_update', 'model', 'count'),
    'initial-fields': ('dataset', 'scope', 'field', 'value', 'count'),
    'failed': ('update', 'episode_id', 'role', 'end_kind', 'reason'),
}
SPLIT_NAMES = ('train', 'validation', 'test')


def read_games(path: Path) -> Iterator[Json]:
    files = sorted(path.glob('*.jsonl.gz')) if path.is_dir() else [path]
    for file in files:
        with gzip.open(file, 'rt') as reader:
            for line in reader:
                yield json.loads(line)


def count_rows(counts: Counter, table: str) -> list[Json]:
    return [
        dict(zip(TABLES[table], (*key, value), strict=True))
        for key, value in sorted(counts.items())
    ]


def groups_summary(groups: dict[str, tuple[int, int, int, bool]]) -> tuple[Counter, int, int]:
    sizes: Counter = Counter()
    cross_split = cross_generation = 0
    for count, mask, _, different_generation in groups.values():
        sizes[count] += 1
        cross_split += mask.bit_count() > 1
        cross_generation += different_generation
    return sizes, cross_split, cross_generation


def summarize(rows: Iterable[Json]) -> tuple[Json, dict[str, list[Json]]]:
    datasets = ('D1', 'D2', 'D3', 'D4')
    by_dataset = {dataset: Counter[str]() for dataset in datasets}
    ids: dict[str, set[str]] = {dataset: set() for dataset in datasets}
    seeds: dict[str, dict[str, tuple[int, int, int, bool]]] = {dataset: {} for dataset in datasets}
    pairs: dict[str, dict[str, tuple[int, int, int, bool]]] = {dataset: {} for dataset in datasets}
    cards: Counter = Counter()
    fields: Counter = Counter()
    policies: Counter = Counter()
    updates: dict[tuple, Counter] = defaultdict(Counter)
    generations: dict[tuple, Counter] = defaultdict(Counter)
    for row in rows:
        update, generation, role = row['update'], row['generation'], row['role']
        reward = row['reward_p1'] if row['learner'] == 1 else -row['reward_p1']
        outcome = OUTCOME[reward]
        has_critic = row['critic_first'] is not None
        split = 0 if update <= 800 else 1 if update <= 900 else 2
        split_name = SPLIT_NAMES[split]
        for dataset in (row['dataset'], 'D4'):
            target = by_dataset[dataset]
            if row['game_id'] in ids[dataset]:
                target['duplicate_game_ids'] += 1
            ids[dataset].add(row['game_id'])
            target[f'first_p{row["first"]}'] += 1
            target[f'perspective_p{row["learner"]}'] += 1
            for collection, field in ((seeds, 'seed'), (pairs, 'pair_id')):
                members = collection[dataset]
                count, mask, earliest, different_generation = members.get(
                    row[field], (0, 0, generation, False),
                )
                members[row[field]] = (
                    count + 1, mask | (1 << split), earliest,
                    different_generation or generation != earliest,
                )
            for counts in (
                target, updates[(dataset, update, generation, split_name, role)],
                generations[(dataset, generation, split_name, role)],
            ):
                counts['games'] += 1
                counts[outcome] += 1
                counts['critic_first_available'] += has_critic
            for seat, hand in enumerate(row['hands'], start=1):
                target['missing_hands'] += len(hand) != 9
                for card in hand:
                    cards[dataset, seat, card['definition_id'], card['kind'], card.get('state') or ''] += 1
                for name, value in row['status'][seat - 1].items():
                    fields[dataset, f'P{seat}', name, json.dumps(value, sort_keys=True)] += 1
                idx = seat - 1
                checkpoint = row['policy_updates'][idx]
                policies[dataset, role, seat, row['policy_ids'][idx], -1 if checkpoint is None else checkpoint,
                         row['policy_models'][idx]] += 1
            for name, value in row['global'].items():
                fields[dataset, 'game', name, json.dumps(value, sort_keys=True)] += 1

    reports = {}
    for dataset in datasets:
        seed_sizes, split_seeds, cross_gen_seeds = groups_summary(seeds[dataset])
        pair_sizes, split_pairs, cross_gen_pairs = groups_summary(pairs[dataset])
        count = by_dataset[dataset]
        reports[dataset] = {
            **{name: count[name] for name in ('games', 'wins', 'draws', 'losses', 'missing_hands',
                                              'critic_first_available', 'duplicate_game_ids')},
            'first_player_counts': {seat: count[f'first_p{seat}'] for seat in (1, 2)},
            'evaluation_seat_counts': {seat: count[f'perspective_p{seat}'] for seat in (1, 2)},
            'distinct_game_ids': len(ids[dataset]), 'distinct_seeds': len(seeds[dataset]),
            'seed_size_counts': dict(sorted(seed_sizes.items())),
            'extra_games_with_repeated_seed': count['games'] - len(seeds[dataset]),
            'cross_split_seeds': split_seeds, 'cross_generation_seeds': cross_gen_seeds,
            'distinct_pair_ids': len(pairs[dataset]), 'pair_size_counts': dict(sorted(pair_sizes.items())),
            'cross_split_pair_ids': split_pairs, 'cross_generation_pair_ids': cross_gen_pairs,
        }

    tables = {}
    for name, counts in (('updates', updates), ('generations', generations)):
        headings = TABLES[name]
        tables[name] = [
            dict(zip(headings, (*key, *(value[field] for field in headings[len(key):])), strict=True))
            for key, value in sorted(counts.items())
        ]
    tables['cards'] = count_rows(cards, 'cards')
    tables['policies'] = count_rows(policies, 'policies')
    for row in tables['policies']:
        if row['checkpoint_update'] == -1:
            row['checkpoint_update'] = ''
    tables['initial-fields'] = count_rows(fields, 'initial-fields')
    return {'datasets': reports, 'outcome_perspective': 'P1 for D1; learner seat for D2/D3; D4 union'}, tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games', type=Path, default=Path('runs/initial-hand-v9/games.jsonl.gz'))
    parser.add_argument('--audit', type=Path, default=Path('runs/initial-hand-v9/extraction-audit.json'))
    parser.add_argument('--output', type=Path, default=Path('runs/initial-hand-v9'))
    args = parser.parse_args()
    summary, tables = summarize(read_games(args.games))
    audit = json.loads(args.audit.read_bytes())
    if summary['datasets']['D4']['games'] != audit['verified']:
        raise ValueError('Extracted population differs from extraction audit')
    failures = [
        {'update': batch['update'], **row}
        for batch in audit['batches'] for row in batch['failure_records']
    ]
    if len(failures) != audit['attempted'] - audit['verified']:
        raise ValueError('Extraction audit has unaccounted missing games')
    tables['failed'] = failures
    summary['extraction'] = {
        'attempted': audit['attempted'],
        'verified': audit['verified'],
        'failed': len(failures),
        'failed_by_nominal_role': dict(Counter(row['role'] for row in failures)),
        'failed_by_reason': dict(Counter(row['reason'] for row in failures)),
        'first_update': audit['first_update'], 'last_update': audit['last_update'],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        path = args.output / f'inventory-{name}.csv'
        with path.open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=TABLES[name])
            writer.writeheader()
            writer.writerows(rows)
    (args.output / 'inventory.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
