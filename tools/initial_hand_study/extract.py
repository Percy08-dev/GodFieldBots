"""Project sealed v9 training originals into a private offline study dataset."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import multiprocessing
import shutil
import sqlite3
import struct
import time
from collections import Counter
from compression import zstd
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gf_common.group_pack import MAGIC, unpack_raw
from gf_training.hpo_source_diagnostics import learner_terminal_reward

ROOT = Path('/mnt/gf_data/ppo-hpo/model5-w8-grouped-v7-compact-eager-v9')
RUN_ID = 'e4722f83-60c4-4dd6-8922-0ea624a2f7c6'
SIMULATOR = '2e8435ee912bd0bf0587c33e16fb1172ce4737a7'
RULES = 'true-match-1v1-v3'
CARD_REFS = 'aes256-card-ref-v1'
DEFAULT_OUTPUT = Path('runs/initial-hand-v9')
STATUS = {'dark_cloud': False, 'disease': None, 'dream': False, 'flash': False, 'fog': False}
SHARED = ('hp', 'mp', 'money', 'status', 'learned_miracles', 'ascended', 'player_id')
Json = dict[str, Any]


def check(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def sha(data: bytes | memoryview) -> str:
    return hashlib.sha256(data).hexdigest()


def replay_initial(
    raw: bytes, start: int, end: int, viewer: int, game: str, outcome: Any,
) -> Json:
    """Read the sealed canonical prefix and the first Observation object.

    The stored native writer sorts object keys. Use the first decision's
    observation and check its revision rather than searching for a later match.
    The rest of the Replay is authenticated by the caller but not parsed here.
    """
    turns = raw.index(b',"turns":[', start, end)
    root = json.loads(raw[start:turns] + b'}')
    check(
        root['game_id'] == game
        and root['episode_end'] == {'type': 'terminal', 'result': outcome}
        and root['requested_turn'] is None
        and root['observation_schema_version'] == '2'
        and root['public_event_schema_version'] == '3'
        and root['rule_set_version'] == RULES
        and root['card_ref_scheme'] == CARD_REFS
        and raw.endswith(f',"viewer_player_id":{viewer}}}'.encode(), start, end),
        'Replay provenance or terminal result mismatch',
    )
    prefix = b',"turns":[{"active_player":'
    check(raw.startswith(prefix, turns, end), 'Unexpected first Replay turn encoding')
    observation_label = b'"observation":'
    label = raw.index(observation_label, turns, end)
    actor_prefix = f',"actor":{int(raw[turns + len(prefix):turns + len(prefix) + 1])},'.encode()
    check(raw.endswith(actor_prefix, turns, label), 'First Replay decision actor mismatch')
    top = label + len(observation_label)
    bottom = raw.index(b',"visible_action":', top, end)
    obs = json.loads(raw[top:bottom])
    first = obs['first_player']
    check(
        first in (1, 2) and actor_prefix == f',"actor":{first},'.encode()
        and obs['active_player'] == obs['current_player'] == first
        and obs['state_revision'] == 0 and obs['turn'] == 1
        and obs['phase'] == 'awaiting_action' and obs['required_choice'] == 'turn_action'
        and obs['actionable'] is (viewer == first) and obs['viewer_player_id'] == viewer
        and obs['observation_schema_version'] == '2' and obs['rule_set_version'] == RULES
        and obs['card_ref_scheme'] == CARD_REFS and obs['result'] is None,
        'Replay is missing a valid revision-zero observation',
    )
    return obs


def initial_state(observation: Json, viewer: int) -> tuple[list[Json], Json]:
    own = observation['own']
    cards = own['cards']
    check(
        own['player_id'] == viewer
        and (own['hp'], own['mp'], own['money']) == (40, 10, 20)
        and own['status'] == STATUS and own['guardian'] is None
        and own['ascended'] is False,
        'Unexpected initial player state or perceived-hand masking',
    )
    check(
        len(cards) == 9 and len({card['card_ref'] for card in cards}) == 9
        and all(isinstance(card.get('definition_id'), str) and card.get('kind')
                in ('artifact', 'miracle') and card.get('state') in (None, 'unused')
                for card in cards),
        'Missing or invalid revision-zero hand',
    )
    hand = [{key: value for key, value in card.items() if key != 'card_ref'} for card in cards]
    status = {key: value for key, value in own.items() if key != 'cards'}
    status['learned_miracles'] = []  # Every held miracle was checked as unused.
    return hand, status


def journal_endpoints(raw: bytes, start: int, end: int) -> tuple[Json, Json, int]:
    newline = raw.index(b'\n', start, end)
    last = raw.rindex(b'\n', newline, end - 1)
    return json.loads(raw[start:newline]), json.loads(raw[last + 1:end]), newline + 1


def critic_initial(
    raw: bytes, start: int, end: int, expected: Json, policy: str,
) -> float:
    cursor = start
    while cursor < end:
        newline = raw.index(b'\n', cursor, end)
        row = json.loads(raw[cursor:newline])
        cursor = newline + 1
        if row['kind'] != 'decision':
            check(row['kind'] == 'events', 'Journal missing initial decision')
            continue
        frame = row['frame']
        selection = row['selection']
        check(
            row['decision'] == frame['revision'] == 0
            and frame['actor'] == expected['viewer_player_id']
            and row['command']['expected_revision'] == 0
            and frame['payload']['observation'] == expected
            and selection['policy_version'] == policy and math.isfinite(selection['value']),
            'Critic value is not verified at the initial Replay observation',
        )
        return float(selection['value'])
    raise ValueError('Journal missing initial decision')


def controls(db: sqlite3.Connection, name: str, expected: str | None = None) -> Json:
    data, digest = db.execute('SELECT data, sha256 FROM controls WHERE name = ?', (name,)).fetchone()
    check(digest == sha(data) and (expected is None or digest == expected),
          'Collection control digest mismatch: ' + name)
    return json.loads(data)


@dataclass(frozen=True)
class Policy:
    model: str
    update: int | None
    files: dict[str, str]


def read_policies(manifest: Json, generations: list[Json], current: int) -> dict[str, Policy]:
    result = {}
    for label, binding in manifest['policy_bindings'].items():
        model = binding['model_id']
        if model in ('heuristic', 'heuristic_refresh'):
            result[label] = Policy(model, None, {})
            continue
        check(model == 'mlp', 'Unsupported training opponent model')
        idx = int(Path(binding['policy_options']['checkpoint']).name)
        check(0 <= idx <= current, 'Scheduled checkpoint is from the future')
        registered = generations[idx]['artifact_files']
        files = {row['path']: row['sha256']
                 for row in manifest['neural_inputs']['policies'][label]['files']}
        check(
            files == {name: registered[name] for name in ('inference.json', 'weights.pt')}
            and manifest['service_usage']['bindings'][label]['checkpoint'] == files['inference.json'],
            'Schedule/runtime/lineage checkpoint mismatch',
        )
        result[label] = Policy(model, idx, files)
    return result


def group_buffer(
    compressed: bytes, digest: str, raw_size: int, member_info: dict[str, tuple],
) -> tuple[bytes, int]:
    check(sha(compressed) == digest, 'Group Pack compressed digest mismatch')
    raw = unpack_raw(compressed, raw_size)
    check(len(raw) == raw_size and raw.startswith(MAGIC), 'Group Pack header/length mismatch')
    boundary = 16 + struct.unpack_from('<Q', raw, 8)[0]
    index = json.loads(raw[16:boundary])
    check(index['format'] == 'group-pack-v1', 'Unsupported Group Pack index format')
    for item in index['files']:
        member = member_info.get(item['name'])
        if member is not None:
            check(
                member == (item['offset'], item['length'], item['sha256']),
                'Group Pack member index and database mismatch',
            )
    return raw, boundary


def read_game(
    raw: bytes, boundary: int, member_info: dict[str, tuple], file_hashes: dict[str, tuple],
    result: Json, episode: Json, group: Json, policies: dict[str, Policy], update: int,
    generation_interval: int, audit: Counter,
) -> Json:
    episode_id = episode['episode_id']
    game = result['game_id']
    outcome = result['outcome']
    labels = episode['policies']
    check(
        result['episode_id'] == episode_id and result['pair_id'] == episode['pair_id']
        and result['seed'] == group['seed'] and result['policies'] == labels,
        'Per-game result and schedule mismatch',
    )
    check(result['end_kind'] == 'natural', 'Non-natural result')
    check(
        outcome == 'draw' or isinstance(outcome, dict) and outcome.get('win', {}).get('winner') in (1, 2),
        'Malformed terminal outcome',
    )

    def member(name: str) -> tuple[int, int]:
        absolute = f'{episode_id}/{name}'
        offset, length, digest = member_info[absolute]
        start, end = boundary + offset, boundary + offset + length
        check(
            file_hashes[absolute] == (length, digest)
            and boundary <= start < end <= len(raw)
            and sha(memoryview(raw)[start:end]) == digest,
            'Selected member digest mismatch: ' + name,
        )
        return start, end

    start, end = member('native-terminal.json')
    native = json.loads(raw[start:end])['report']
    check(
        native['end_kind'] == 'natural' and native['outcome'] == outcome
        and native['episode'] == episode_id and native['game'] == game,
        'Native terminal and sealed result mismatch',
    )
    hands, statuses, observations = [], [], []
    actual_ids = []
    critic = None
    for viewer in (1, 2):
        observation = replay_initial(raw, *member(f'replay-player-{viewer}.json'), viewer, game, outcome)
        hand, status = initial_state(observation, viewer)
        observations.append(observation)
        hands.append(hand)
        statuses.append(status)
        start, end = member(f'player-{viewer}.jsonl')
        header, terminal, body = journal_endpoints(raw, start, end)
        actual = header['policy']
        actual_ids.append(actual)
        label = labels[viewer - 1]
        policy = policies[label]
        check(
            header['kind'] == 'header' and header['run_id'] == RUN_ID
            and header['game_id'] == game and header['episode_id'] == episode_id
            and header['viewer'] == viewer
            and header['schema_version'] == 6 and header['reward_version'] == 'natural-terminal-v1'
            and header['sampling_seed'] == episode['sampling_seeds'][viewer - 1]
            and header['model_id'] == policy.model
            and terminal['kind'] == 'end' and terminal['end_kind'] == 'natural'
            and terminal['outcome'] == outcome
            and terminal['terminal_reward'] == learner_terminal_reward(outcome, viewer),
            'Journal provenance or terminal result mismatch',
        )
        if policy.model == 'mlp':
            journal_files = {row['path']: row['sha256'] for row in header['neural']['files']}
            check(
                journal_files == policy.files
                and actual.startswith('mlp-ppo-v5-' + journal_files['inference.json'] + '-'),
                'Actual neural journal checkpoint differs from registered runtime binding',
            )
            if viewer == observation['first_player']:
                try:
                    critic = critic_initial(raw, body, end, observation, actual)
                except (ValueError, KeyError, TypeError) as error:
                    audit[f'critic_unavailable:{error}'] += 1
        else:
            check(actual == label, 'Actual baseline journal version differs from scheduled binding')

    check(
        observations[0]['first_player'] == observations[1]['first_player']
        and observations[0]['turns_until_end_of_world'] == observations[1]['turns_until_end_of_world'] == 149
        and observations[0]['end_times'] is observations[1]['end_times'] is False
        and all(
            all(obs['opponent'][key] == statuses[1 - i][key] for key in SHARED)
            for i, obs in enumerate(observations)
        ),
        'Seat-reversed initial public state mismatch',
    )
    left, right = (policies[label] for label in labels)
    learner = episode['learner_viewers'][0]
    if left.model == right.model == 'mlp' and actual_ids[0] == actual_ids[1]:
        check(left.files == right.files, 'Identical neural policy versions have different checkpoint files')
        dataset, learner = 'D1', 1
    elif left.model == right.model == 'mlp':
        seat_updates = (left.update, right.update)
        check(
            seat_updates[learner - 1] == update - 1 and seat_updates[2 - learner] < update - 1,
            'Different neural policies are not the current policy and a past checkpoint',
        )
        dataset = 'D3'
    else:
        check((left, right)[learner - 1].model == 'mlp', 'Missing neural learner')
        dataset = 'D2'
    return {
        'update': update, 'generation': (update - 1) // generation_interval,
        'episode_id': episode_id, 'game_id': game, 'seed': group['seed'], 'pair_id': episode['pair_id'],
        'dataset': dataset, 'role': episode['opponent_role'], 'learner': learner,
        'scheduled_learners': episode['learner_viewers'], 'first': observations[0]['first_player'],
        'reward_p1': learner_terminal_reward(outcome, 1), 'end_kind': result['end_kind'],
        'hands': hands, 'status': statuses, 'global': {
            'end_times': observations[0]['end_times'],
            'turns_until_end_of_world': observations[0]['turns_until_end_of_world'],
        }, 'critic_first': critic, 'policy_ids': actual_ids,
        'scheduled_policy_ids': labels, 'policy_updates': [left.update, right.update],
        'policy_models': [left.model, right.model],
    }


@dataclass(frozen=True)
class Source:
    root: Path
    generation_interval: int
    generations: list[Json]

    @property
    def parent(self) -> Path:
        return self.root / 'parents' / RUN_ID


def source_lineage(root: Path) -> Source:
    parent = root / 'parents' / RUN_ID
    run = json.loads((parent / 'run.json').read_bytes())
    latest = json.loads((parent / 'latest.json').read_bytes())
    settings = json.loads((root / 'parents/campaign/campaign.json').read_bytes())
    interval = settings['effective_config']['training_opponents']['generation_interval_updates']
    check(run['action_contract']['simulator_revision'] == SIMULATOR, 'Unexpected historical simulator spec')
    check(latest['generation'] == run['updates'] == 1000, 'Expected the 1,000-update parent')
    records = []
    expect = latest['sha256']
    for idx in range(latest['generation'], -1, -1):
        raw = (parent / f'generations/{idx:06}.json').read_bytes()
        rec = json.loads(raw)
        check(
            sha(raw) == expect and rec['generation'] == idx and rec['run_id'] == RUN_ID
            and rec['schema_version'] == 6,
            'Generation chain mismatch',
        )
        records.append(rec)
        expect = rec['parent_sha256']
    return Source(root, interval, records[::-1])


def project_batch(source: Source, update: int, out: Path) -> Json:
    started = time.monotonic()
    collection = f'batch-{update - 1:06}'
    path = source.root / f'originals/{RUN_ID}/collections/{collection}/collection.sqlite3'
    record = source.generations[update]
    data = (source.parent / f'updates/{update:06}.json.zst').read_bytes()
    check(sha(data) == record['update_sha256'], 'Committed update digest mismatch')
    committed = json.loads(zstd.decompress(data))
    check(
        committed['schema_version'] == 8 and committed['status'] == 'complete'
        and committed['generation'] == update and committed['batch_id'] == collection
        and committed['run_id'] == RUN_ID,
        'Unsupported or wrong committed update',
    )
    check(path.is_file() and not path.with_name(path.name + '-wal').exists(), 'Missing or live Group Pack')
    counts: Counter = Counter()
    audit: Counter = Counter()
    failures = []
    seen_seeds = set()
    rows: list[Json] = []
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        manifest = controls(db, 'manifest.json', committed['collection_manifest_sha256'])
        report = controls(db, 'report.json', manifest['report_sha256'])
        check(
            manifest['schema_version'] == 13 and manifest['schedule_schema_version'] == 5
            and manifest['journal_schema_version'] == 6
            and manifest['action_contract'] == committed['action_contract']
            and manifest['simulator_revision'] == SIMULATOR
            and manifest['status'] == 'complete' and not manifest['synthetic_capacity']
            and manifest['policy_bindings'] == committed['policy_bindings']
            and manifest['linkage']['learner_seats'] == committed['learner_seats']
            and manifest['snapshot_identity'] == committed['parent_snapshot_identity']
            == source.generations[update - 1]['snapshot_identity']
            and manifest['linkage']['collection_generation'] == update - 1
            and manifest['linkage']['batch_id'] == collection
            and manifest['run_id'] == RUN_ID
            and manifest['episodes'] == report['episodes'],
            'Collection, report, and committed update mismatch',
        )
        check(
            len(report['episodes']) == report['recorded_games'] == committed['actual_games'] == 256,
            'Unexpected stored population size',
        )
        policies = read_policies(manifest, source.generations, update - 1)
        expected = {ep['episode_id']: ep for ep in report['episodes']}
        file_hashes = {item['path']: (item['bytes'], item['sha256']) for item in manifest['files']}
        member_groups: dict[str, dict[str, tuple]] = {}
        for gid, name, offset, length, digest in db.execute(
            "SELECT group_id,name,offset,length,sha256 FROM members WHERE kind IN ('journal','replay','result')"
        ):
            member_groups.setdefault(gid, {})[name] = offset, length, digest
        group_index = {
            row['episodes'][0]['pair_id']: row
            for row in manifest['schedule']
        }
        check(sum(len(group['episodes']) for group in group_index.values()) == 256,
              'Unexpected paired schedule population')
        for gid, compressed, raw_size, digest, metadata in db.execute(
            'SELECT group_id, pack, raw_bytes, sha256, metadata FROM groups'
        ):
            raw, boundary = group_buffer(compressed, digest, raw_size, member_groups[gid])
            members = member_groups[gid]
            packed_group = json.loads(metadata)
            eps = packed_group['episode_ids']
            group = group_index[expected[eps[0]]['pair_id']]
            check(
                gid == eps[0] and len(eps) in (1, 2)
                and {ep['episode_id'] for ep in group['episodes']} == set(eps)
                and packed_group['seed'] == group['seed'] and group['seed'] not in seen_seeds,
                'Group Pack membership or paired Seed mismatch',
            )
            seen_seeds.add(group['seed'])
            pair = []
            for episode in group['episodes']:
                eid = episode['episode_id']
                counts[episode['opponent_role']] += 1
                result = expected.pop(eid)
                try:
                    check(controls(db, eid + '/result.json') == result, 'Sealed episode control mismatch')
                    row = read_game(raw, boundary, members, file_hashes, result, episode, group, policies,
                                    update, source.generation_interval, audit)
                    pair.append(row)
                except (KeyError, TypeError, ValueError) as error:
                    failures.append({'episode_id': eid, 'role': episode['opponent_role'],
                                     'end_kind': result['end_kind'], 'reason': str(error)})
            if len(pair) == 2:
                left, right = pair
                check(
                    left['scheduled_policy_ids'] == right['scheduled_policy_ids'][::-1]
                    and left['hands'] == right['hands'] and left['status'] == right['status']
                    and left['first'] == right['first'],
                    'Seat-exchange pair differs in initial state or scheduled policy swap',
                )
                if left['reward_p1'] == right['reward_p1']:
                    audit['same_outcome_pairs'] += 1
                if left['dataset'] == right['dataset'] == 'D1' and left['reward_p1'] == right['reward_p1']:
                    audit['same_outcome_D1_pairs'] += 1
            rows.extend(pair)
        check(not expected and len(seen_seeds) == len(group_index), 'Missing scheduled original games')
    rows.sort(key=lambda row: row['episode_id'])
    destination = out / f'{update:06}.jsonl.gz'
    temporary = out / f'{update:06}.pending'
    with gzip.open(temporary, 'wt', compresslevel=1) as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    temporary.replace(destination)
    classes = Counter((row['dataset'], row['role'], row['reward_p1']) for row in rows)
    return {
        'update': update, 'generation': (update - 1) // source.generation_interval,
        'counts_by_nominal_role': counts, 'attempted': sum(counts.values()), 'verified': len(rows),
        'failure_records': failures, 'database_bytes': path.stat().st_size, 'audit': audit,
        'classes_by_dataset_role_p1': [(*key, value) for key, value in sorted(classes.items())],
        'manifest_sha256': committed['collection_manifest_sha256'],
        'update_sha256': record['update_sha256'],
        'seconds': time.monotonic() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--first', type=int, default=1)
    parser.add_argument('--last', type=int, default=1000)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    check(1 <= args.first <= args.last <= 1000, 'Updates must be within 1..1,000')
    source = source_lineage(args.source.resolve())
    output = args.output.resolve()
    check(not output.is_relative_to(source.root), 'Output cannot be inside the original root')
    output.mkdir(parents=True, exist_ok=True)
    stage = output / 'games-by-update'
    stage.mkdir(exist_ok=True)
    updates = list(range(args.first, args.last + 1))
    started = time.monotonic()
    reports = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('fork')) as executor:
        jobs = {update: executor.submit(project_batch, source, update, stage) for update in updates}
        for update, task in jobs.items():
            row = task.result()
            reports.append(row)
            if update == args.first or update % 20 == 0 or update == args.last:
                print(f'update {update} | {sum(item["verified"] for item in reports):,} games '
                      f'| {time.monotonic() - started:.1f}s', flush=True)
    data_path = output / 'games.jsonl.gz'
    pending = data_path.with_suffix('.pending')
    with pending.open('wb') as writer:
        for update in updates:
            with (stage / f'{update:06}.jsonl.gz').open('rb') as reader:
                shutil.copyfileobj(reader, writer)
    pending.replace(data_path)
    result = {
        'run_id': RUN_ID, 'simulator_revision': SIMULATOR, 'rule_set': RULES,
        'schemas': {'observation': 2, 'public_event': 3, 'manifest': 13, 'schedule': 5,
                    'journal': 6, 'generation': 6, 'update': 8, 'pack': 'group-pack-v1',
                    'db_format': 'sqlite-group-pack-v1', 'reward': 'natural-terminal-v1'},
        'generation_interval': source.generation_interval, 'workers': args.workers,
        'first_update': args.first, 'last_update': args.last,
        'attempted': sum(row['attempted'] for row in reports),
        'verified': sum(row['verified'] for row in reports),
        'database_bytes': sum(row['database_bytes'] for row in reports),
        'data_bytes': data_path.stat().st_size,
        'seconds': time.monotonic() - started, 'batches': reports,
    }
    audit = output / 'extraction-audit.json'
    audit.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(f'{data_path} | {audit}', flush=True)


if __name__ == '__main__':
    main()
