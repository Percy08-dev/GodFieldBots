"""Extract authenticated v9 in-game decisions into compact offline-only shards."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import multiprocessing
import resource
import sqlite3
import time
from collections import Counter, defaultdict
from compression import zstd
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from gf_training.hpo_source_diagnostics import learner_terminal_reward
from tools.initial_hand_study.card_matrix import load_catalog
from tools.initial_hand_study.extract import (
    CARD_REFS,
    ROOT,
    RULES,
    RUN_ID,
    SIMULATOR,
    Policy,
    Source,
    check,
    controls,
    group_buffer,
    journal_endpoints,
    read_policies,
    sha,
    source_lineage,
)

OUTPUT = Path("runs/in-game-v9")
TRANSFER_UPDATES = (901, 934, 967, 1000)
D1_SCHEMA = "v9-d1-decisions-v1"
TRANSFER_SCHEMA = "v9-d2-d3-transfer-decisions-v1"
INITIAL_ARCHIVE = Path("runs/initial-hand-v9/games.jsonl.gz")
ARCHIVE_SHA256 = "4ecc731224aa6ba85551d44218625aead7bfb71eac1ce0cd41758913ee23ec05"
CATALOG = Path("runs/initial-hand-matrix-v9/public-ja-v4.json")
CATALOG_SHA256 = "c27c3341dcb0dfdf998322071641c32e9b5f22c8651427ab81a1a49fcb15cb27"
CARD_CAPACITY = 18
DEFINITIONS = 296
CARD_STATES = ("artifact", "unused", "learned")
CHOICES = ("turn_action", "defense", "buy_accept_reject", "additional_choice")
PHASES = ("awaiting_action", "awaiting_response", "resolving")
RESOURCES = (("hp", 40), ("mp", 10), ("money", 20))
STATUSES = ("fog", "flash", "dream", "dark_cloud")
DISEASES = ("cold", "fever", "hell", "heaven")
GUARDIANS = ("earth", "jupiter", "mars", "mercury", "moon", "neptune", "pluto", "saturn", "uranus", "venus")
ATTRIBUTES = ("none", "fire", "water", "wood", "earth", "light", "dark")
TURN_SCALE = math.log1p(150)

_SEAT_COLUMNS = (
    *(name for name, _ in RESOURCES), *(f"{name}_visible" for name, _ in RESOURCES),
    "status_visible", "ascended", *STATUSES, *(f"disease_{name}" for name in DISEASES),
    "guardian_visible", *(f"guardian_{name}" for name in GUARDIANS),
)
PUBLIC_COLUMNS = (
    "turn_log", "actor_p2", "first_is_actor", "active_is_actor", "end_times",
    *(f"choice_{x}" for x in CHOICES), *(f"phase_{x}" for x in PHASES),
    *(f"{prefix}_{name}" for prefix in ("own", "opp") for name in _SEAT_COLUMNS),
)
ATTACK_COLUMNS = (
    "attack_declared", "attack_value", "attack_attacker_visible", "attack_attacker_is_actor",
    "attack_attribute_visible", *(f"attack_attribute_{name}" for name in ATTRIBUTES),
    "attack_definitions_visible", "attack_definition_count", "sale_offered", "sale_price",
)


def _public_seat(row: dict[str, Any]) -> list[float]:
    status = row.get("status")
    guardian = row.get("guardian")
    return [
        *(row.get(name, 0) / scale for name, scale in RESOURCES),
        *(float(name in row) for name, _ in RESOURCES),
        float(status is not None), float(row["ascended"]),
        *(float((status or {}).get(name, False)) for name in STATUSES),
        *(float((status or {}).get("disease") == name) for name in DISEASES),
        float(status is not None or guardian is not None), *(float(guardian == name) for name in GUARDIANS),
    ]


def public_state(observation: dict[str, Any]) -> list[float]:
    """Use only a decision actor's own projection. Fogged opponent fields stay missing."""
    actor = observation["viewer_player_id"]
    return [
        math.log1p(observation["turn"]) / TURN_SCALE,
        float(actor == 2), float(observation["first_player"] == actor),
        float(observation["active_player"] == actor), float(observation["end_times"]),
        *(float(observation["required_choice"] == value) for value in CHOICES),
        *(float(observation["phase"] == value) for value in PHASES),
        *_public_seat(observation["own"]), *_public_seat(observation["opponent"]),
    ]


def _current_event(choice: str, actor: int, same_turn: bool,
                   preceding: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not same_turn:
        return None
    # Accept only a pending declaration following the immediately preceding decision.
    # A resolving event or another declaration ends that evidence interval.
    if choice == "defense":
        for event in reversed(preceding):
            kind = event["type"]
            if kind == "attack_declared":
                return event if event["target"] == actor else None
            if kind in ("attack_missed", "damage_applied", "safe", "turn_started", "game_ended"):
                break
    elif choice == "buy_accept_reject":
        for event in reversed(preceding):
            kind = event["type"]
            if kind == "sale_offered":
                return event if event["target"] == actor else None
            if kind in ("buy_offered", "artifact_transferred", "turn_started", "game_ended"):
                break
    return None


def attack_state(choice: str, actor: int, same_turn: bool,
                 preceding: list[dict[str, Any]]) -> list[float]:
    event = _current_event(choice, actor, same_turn, preceding)
    columns = [0.0] * len(ATTACK_COLUMNS)
    if event is None:
        return columns
    if event["type"] == "sale_offered":
        columns[-2:] = [1.0, event["price"] / 20]
        return columns
    attribute = event.get("attribute")
    definitions = event.get("definition_ids")
    return [
        1.0, event["attack"] / 40, float("attacker" in event), float(event.get("attacker") == actor),
        float(attribute is not None), *(float(attribute == item) for item in ATTRIBUTES),
        float(definitions is not None), len(definitions or ()) / CARD_CAPACITY, 0.0, 0.0,
    ]


def refill_evidence(preceding: list[dict[str, Any]], actor: int, codes: dict[str, int]) -> tuple[bool, int]:
    for event in reversed(preceding):
        if event["type"] == "artifact_drawn" and event["player"] == actor:
            name = event["definition_id"]
            # A Dream draw can be recorded without a perceived card identity
            # when no state at the event boundary discloses it.
            return True, 0 if name == "concealed" else codes[name]
    return False, 0


def encode_ownership(own: list[dict[str, Any]], other: list[dict[str, Any]],
                     visible_learned: list[str], codes: dict[str, int]) -> tuple[list[list[int]], list[int]]:
    check(len(own) <= CARD_CAPACITY and len(other) <= CARD_CAPACITY, "Unexpected owned-card capacity")

    def code(card: dict[str, Any]) -> int:
        kind, state = card["kind"], card.get("state")
        key = ("artifact", None) if kind == "artifact" else ("miracle", state)
        check(kind in ("artifact", "miracle") and (kind == "miracle" or state is None),
              "Unexpected owned-card kind/state")
        offset = {("artifact", None): 0, ("miracle", "unused"): 1, ("miracle", "learned"): 2}[key]
        return codes[card["definition_id"]] + offset * DEFINITIONS

    # The pinned opponent Observation gives the complete learned multiset even
    # during Fog. Validate against the other owner at the matched state.
    check(Counter(visible_learned) == Counter(card["definition_id"] for card in other
                                              if card.get("state") == "learned"),
          "Opponent public learned multiset mismatch")
    return [[code(card) for card in own],
            [code(card) for card in other if card.get("state") != "learned"]], [
                codes[name] + 2 * DEFINITIONS for name in visible_learned
            ]


def file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def trusted_games(path: Path, *, transfer_sample: bool = False) -> dict[int, dict[str, tuple[int, dict[str, Any]]]]:
    check(file_sha(path) == ARCHIVE_SHA256, "Unexpected verified v9 initial archive")
    games = defaultdict(dict)
    fields = ("episode_id", "game_id", "seed", "pair_id", "policy_ids", "scheduled_policy_ids",
              "scheduled_learners", "first", "reward_p1", "dataset", "update", "policy_updates")
    cohorts = ("D2", "D3") if transfer_sample else ("D1",)
    with gzip.open(path, "rt") as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            if row["dataset"] not in cohorts or (transfer_sample and row["update"] not in TRANSFER_UPDATES):
                continue
            check(row["episode_id"] not in games[row["update"]], "Duplicate selected episode")
            check(row["end_kind"] == "natural"
                  and (row["policy_ids"][0] == row["policy_ids"][1]) is (not transfer_sample),
                  "Invalid archived natural/policy identity evidence")
            games[row["update"]][row["episode_id"]] = (i, {key: row[key] for key in fields})
    if transfer_sample:
        check(set(games) == set(TRANSFER_UPDATES) and all(
            {row["dataset"] for _, row in batch.values()} == {"D2", "D3"} for batch in games.values()
        ), "Incomplete archived transfer sample")
    else:
        check(sum(map(len, games.values())) == 67474, "Unexpected D1 game population")
    return dict(games)


def selected_member(raw: bytes, boundary: int, members: dict[str, tuple],
                    manifest: dict[str, tuple], name: str) -> tuple[int, int]:
    offset, length, digest = members[name]
    start, end = boundary + offset, boundary + offset + length
    check(
        manifest[name] == (length, digest) and boundary <= start < end <= len(raw)
        and sha(memoryview(raw)[start:end]) == digest,
        "Member bytes differ from sealed manifest: " + name,
    )
    return start, end


def replay(raw: bytes, start: int, end: int, row: dict[str, Any], actor: int, outcome: Any) -> dict[str, Any]:
    result = json.loads(raw[start:end])
    check(
        result["game_id"] == row["game_id"] and result["viewer_player_id"] == actor
        and result["requested_turn"] is None and result["rule_set_version"] == RULES
        and result["card_ref_scheme"] == CARD_REFS and result["observation_schema_version"] == "2"
        and result["public_event_schema_version"] == "3"
        and result["episode_end"] == {"type": "terminal", "result": outcome},
        "Replay identity, schema, or natural closure mismatch",
    )
    return result


def journal(raw: bytes, start: int, end: int, row: dict[str, Any], episode: dict[str, Any],
            viewer: int, outcome: Any, policy: Policy) -> dict[int, tuple]:
    header, terminal, body = journal_endpoints(raw, start, end)
    reward = learner_terminal_reward(outcome, viewer)
    final = terminal["final_observation"]
    check(
        header["kind"] == "header" and header["run_id"] == RUN_ID and header["schema_version"] == 6
        and header["episode_id"] == row["episode_id"] and header["game_id"] == row["game_id"]
        and header["viewer"] == viewer and header["policy"] == row["policy_ids"][viewer - 1]
        and header["sampling_seed"] == episode["sampling_seeds"][viewer - 1]
        and header["model_id"] == policy.model and header["reward_version"] == "natural-terminal-v1"
        and terminal["kind"] == "end" and terminal["end_kind"] == "natural"
        and not terminal["pending_decisions"] and terminal["simulator_abort_reason"] is None
        and terminal["outcome"] == final["result"] == outcome and terminal["terminal_reward"] == reward
        and final["viewer_player_id"] == viewer and final["phase"] == "terminal",
        "Journal header or natural closure mismatch",
    )
    if policy.model == "mlp":
        check(
            set(policy.files) == {"inference.json", "weights.pt"}
            and policy.files == {f["path"]: f["sha256"] for f in header["neural"]["files"]},
            "Neural Journal differs from registered checkpoint files",
        )
    else:
        check(policy.model in ("heuristic", "heuristic_refresh") and not policy.files and header.get("neural") is None,
              "Unexpected heuristic Journal policy payload")
    decisions, acks, transitions = {}, {}, {}
    for line in raw[body:end].splitlines()[:-1]:
        # Event prefixes contain no decision records. The canonical event-line
        # opener distinguishes them from decision, ACK and transition records.
        if line.startswith(b'{"boundary":'):
            continue
        item = json.loads(line)
        kind = item["kind"]
        target = {"decision": decisions, "acknowledgement": acks, "transition": transitions}.get(kind)
        check(target is not None and item["decision"] not in target, "Unproved or duplicated Journal row")
        target[item["decision"]] = item
    local_ids = list(decisions)
    check(local_ids == list(range(len(local_ids))) and set(decisions) == acks.keys() == transitions.keys(),
          "Journal decision/ACK/transition population mismatch")

    result = {}
    for i, item in decisions.items():
        frame, command, selection = item["frame"], item["command"], item["selection"]
        ack, transition = acks[i]["response"], transitions[i]
        revision = frame["revision"]
        last = i == len(decisions) - 1
        check(
            frame["actor"] == viewer and frame["episode"] == row["episode_id"]
            and revision == command["expected_revision"] == ack["previous_revision"]
            and revision not in result and ack["state_revision"] > revision
            and ack["status"] in ("active", "terminal") and ack["command_id"] == command["command_id"]
            and (ack["result"] is None if ack["status"] == "active" else ack["result"] == outcome)
            and transition["terminal"] is last and transition["next_decision"] == (None if last else i + 1)
            and transition["reward"] == (reward if last else 0)
            and selection["policy_version"] == header["policy"],
            "Journal decision acceptance, continuity, or policy mismatch",
        )
        prediction = selection["value"]
        check(prediction is None or (type(prediction) in (float, int) and math.isfinite(prediction)),
              "Invalid recorded Critic score")
        check(policy.model == "mlp" or prediction is None, "Heuristic nonlearner has an unexpected score")
        result[revision] = (i, frame["payload"]["observation"], ack["state_revision"],
                            float("nan") if prediction is None else prediction)
    return result


@dataclass
class Decision:
    game: int
    actor: int
    revision: int
    decision: int
    journal_decision: int
    turn: int
    choice: int
    reward: int
    critic: float
    public: list[float]
    cards: list[list[int]]
    learned_public: list[int]
    attack: list[float]
    dream: tuple[bool, bool]
    refill: bool
    refill_card: int


def check_cohort(trusted: dict[str, Any], labels: list[str], policies: list[Policy]) -> None:
    cohort = trusted["dataset"]
    if cohort == "D1":
        check(labels[0] == labels[1] and policies[0].model == "mlp", "Archived D1 schedule differs")
        return
    check(cohort in ("D2", "D3") and trusted["policy_ids"][0] != trusted["policy_ids"][1],
          "Transfer requires distinct historical opponent policies")
    learners = trusted["scheduled_learners"]
    check(learners in ([1], [2]), "Transfer requires one scheduled PPO learner")
    index = learners[0] - 1
    learner, opponent = policies[index], policies[1 - index]
    check(learner.model == "mlp" and learner.update == trusted["update"] - 1
          and [policy.update for policy in policies] == trusted["policy_updates"],
          "Transfer policy lineage differs from registered checkpoints")
    if cohort == "D2":
        check(opponent.model in ("heuristic", "heuristic_refresh")
              and labels[1 - index] == trusted["policy_ids"][1 - index],
              "Archived baseline policy differs from scheduled opponent")
    else:
        check(opponent.model == "mlp" and opponent.update is not None
              and opponent.update < trusted["update"] - 1 and learner.files != opponent.files,
              "Transfer opponent is not a distinct earlier neural checkpoint")


def project_game(raw: bytes, boundary: int, members: dict[str, tuple], hashes: dict[str, tuple],
                 index: int, trusted: dict[str, Any], episode: dict[str, Any], result: dict[str, Any],
                 policies: dict[str, Any], codes: dict[str, int]) -> tuple[list[Decision], int]:
    outcome = result["outcome"]
    eid = trusted["episode_id"]
    labels = episode["policies"]
    check(
        episode["episode_id"] == result["episode_id"] == eid
        and episode["pair_id"] == result["pair_id"] == trusted["pair_id"]
        and result["seed"] == trusted["seed"] and result["game_id"] == trusted["game_id"]
        and result["end_kind"] == "natural" and result["policies"] == labels == trusted["scheduled_policy_ids"]
        and episode["learner_viewers"] == trusted["scheduled_learners"]
        and learner_terminal_reward(outcome, 1) == trusted["reward_p1"],
        "Archived identity, schedule, or terminal label mismatch",
    )
    check_cohort(trusted, labels, [policies[label] for label in labels])

    def member(name: str) -> tuple[int, int]:
        return selected_member(raw, boundary, members, hashes, f"{eid}/{name}")

    views = [replay(raw, *member(f"replay-player-{v}.json"), trusted, v, outcome) for v in (1, 2)]
    actors = [journal(raw, *member(f"player-{v}.jsonl"), trusted, episode, v, outcome, policies[labels[v - 1]])
              for v in (1, 2)]
    previous = [[], []]
    previous_turn, expected_revision, ordinal = 0, 0, 0
    actor_ordinals = [0, 0]
    rows = []
    for first, second in zip(views[0]["turns"], views[1]["turns"], strict=True):
        turn = first["turn"]
        check(turn == second["turn"] and first["active_player"] == second["active_player"],
              "Replay turn alignment mismatch")
        for left, right in zip(first["decisions"], second["decisions"], strict=True):
            a, b = left["observation"], right["observation"]
            actor = left["actor"]
            revision = a["state_revision"]
            choice = a["required_choice"]
            check(
                actor in (1, 2) and actor == right["actor"] == a["current_player"] == b["current_player"]
                and a["viewer_player_id"] == 1 and b["viewer_player_id"] == 2
                and a["actionable"] is (actor == 1) and b["actionable"] is (actor == 2)
                and a["own"]["player_id"] == b["opponent"]["player_id"] == 1
                and b["own"]["player_id"] == a["opponent"]["player_id"] == 2
                and not left["aborted"] and not right["aborted"] and a["result"] is b["result"] is None
                and revision == b["state_revision"] == expected_revision and turn == a["turn"] == b["turn"]
                and a["active_player"] == b["active_player"] == first["active_player"]
                and a["first_player"] == b["first_player"] == trusted["first"]
                and a["phase"] == b["phase"] and a["phase"] in PHASES
                and choice == b["required_choice"] and choice in CHOICES and a["end_times"] == b["end_times"],
                "Replay pre-action observations do not identify a shared active state",
            )
            own, opponent = (a, b) if actor == 1 else (b, a)
            local, observation, expected_revision, critic = actors[actor - 1].pop(revision)
            check(own == observation and local == actor_ordinals[actor - 1],
                  "Acting Journal pre-action Observation or local decision differs from Replay")
            actor_ordinals[actor - 1] += 1
            if actor in trusted["scheduled_learners"]:
                check(trusted["dataset"] == "D1" or math.isfinite(critic), "Transfer learner has no recorded Critic")
                cards, learned = encode_ownership(own["own"]["cards"], opponent["own"]["cards"],
                                                  own["opponent"]["learned_miracles"], codes)
                preceding = previous[actor - 1]
                refilled, refill_card = refill_evidence(preceding, actor, codes)
                reward = trusted["reward_p1"] if actor == 1 else -trusted["reward_p1"]
                rows.append(Decision(
                    index, actor, revision, ordinal, local, turn, CHOICES.index(choice), reward, critic,
                    public_state(own), cards, learned, attack_state(choice, actor, previous_turn == turn, preceding),
                    (own["own"]["status"]["dream"], opponent["own"]["status"]["dream"]),
                    refilled, refill_card,
                ))
            previous = [left["visible_events"], right["visible_events"]]
            previous_turn = turn
            ordinal += 1
    check(ordinal == result["decisions"] > 0 and not any(actors),
          "Replays do not consume the full reported and acknowledged decision population")
    return rows, ordinal


def shard_arrays(rows: list[Decision]) -> dict[str, np.ndarray]:
    result = {}
    for key, dtype in (
        ("game", np.int32), ("actor", np.uint8), ("revision", np.uint32), ("decision", np.uint32),
        ("journal_decision", np.uint32), ("turn", np.uint16), ("choice", np.uint8), ("reward", np.int8),
        ("critic", np.float32), ("refill", np.bool_), ("refill_card", np.uint16),
    ):
        result[key] = np.asarray([getattr(r, key) for r in rows], dtype=dtype)
    result["public"] = np.asarray([r.public for r in rows], dtype=np.float32).reshape(-1, len(PUBLIC_COLUMNS))
    result["attack"] = np.asarray([r.attack for r in rows], dtype=np.float32).reshape(-1, len(ATTACK_COLUMNS))
    result["dream"] = np.asarray([r.dream for r in rows], dtype=np.bool_).reshape(-1, 2)
    cards = np.zeros((len(rows), 2, CARD_CAPACITY), dtype=np.uint16)
    learned = np.zeros((len(rows), CARD_CAPACITY), dtype=np.uint16)
    for i, row in enumerate(rows):
        for side, hand in enumerate(row.cards):
            cards[i, side, :len(hand)] = hand
        learned[i, :len(row.learned_public)] = row.learned_public
    result["cards"], result["learned_public"] = cards, learned
    return result


@dataclass(frozen=True)
class Run:
    source: Source
    games: dict[int, dict[str, tuple[int, dict[str, Any]]]]
    codes: dict[str, int]
    output: Path


def project_update(run: Run, update: int) -> dict[str, Any]:
    started = time.monotonic()
    collection = f"batch-{update - 1:06}"
    source = run.source
    path = source.root / f"originals/{RUN_ID}/collections/{collection}/collection.sqlite3"
    record = source.generations[update]
    update_data = (source.parent / f"updates/{update:06}.json.zst").read_bytes()
    check(sha(update_data) == record["update_sha256"], "Committed update digest mismatch")
    committed = json.loads(zstd.decompress(update_data))
    check(
        committed["schema_version"] == 8 and committed["status"] == "complete"
        and committed["generation"] == update and committed["batch_id"] == collection
        and committed["run_id"] == RUN_ID and path.is_file() and not path.with_name(path.name + "-wal").exists(),
        "Unsupported, live, or wrong committed update",
    )
    attempted = run.games[update]
    failures, rows, reconciled_games = [], [], []
    all_decisions = 0
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        manifest = controls(db, "manifest.json", committed["collection_manifest_sha256"])
        report = controls(db, "report.json", manifest["report_sha256"])
        check(
            manifest["schema_version"] == 13 and manifest["schedule_schema_version"] == 5
            and manifest["journal_schema_version"] == 6
            and manifest["action_contract"] == committed["action_contract"]
            and manifest["simulator_revision"] == SIMULATOR and manifest["status"] == "complete"
            and not manifest["synthetic_capacity"] and manifest["policy_bindings"] == committed["policy_bindings"]
            and manifest["linkage"]["learner_seats"] == committed["learner_seats"]
            and manifest["snapshot_identity"] == committed["parent_snapshot_identity"]
            == source.generations[update - 1]["snapshot_identity"]
            and manifest["linkage"]["collection_generation"] == update - 1
            and manifest["linkage"]["batch_id"] == collection and manifest["run_id"] == RUN_ID
            and manifest["episodes"] == report["episodes"]
            and len(report["episodes"]) == report["recorded_games"] == committed["actual_games"] == 256,
            "Collection, report, and committed update mismatch",
        )
        policies = read_policies(manifest, source.generations, update - 1)
        results = {e["episode_id"]: e for e in report["episodes"]}
        hashes = {item["path"]: (item["bytes"], item["sha256"]) for item in manifest["files"]
                  if item["path"].endswith((".jsonl", "replay-player-1.json", "replay-player-2.json"))}
        seen = set()
        selected_groups = [
            group for group in manifest["schedule"]
            if any(e["episode_id"] in attempted for e in group["episodes"])
        ]
        group_ids = [group["episodes"][0]["episode_id"] for group in selected_groups]
        members_by_group = defaultdict(dict)
        for gid, filename, offset, length, digest in db.execute(
            f"SELECT group_id,name,offset,length,sha256 FROM members WHERE kind IN ('journal','replay') "
            f"AND group_id IN ({','.join('?' for _ in group_ids)})", group_ids,
        ):
            members_by_group[gid][filename] = (offset, length, digest)

        for group, gid in zip(selected_groups, group_ids, strict=True):
            packed, raw_bytes, digest, metadata = db.execute(
                "SELECT pack,raw_bytes,sha256,metadata FROM groups WHERE group_id = ?", (gid,),
            ).fetchone()
            group_metadata = json.loads(metadata)
            check(group_metadata["seed"] == group["seed"] and group_metadata["episode_ids"] ==
                  [ep["episode_id"] for ep in group["episodes"]], "Selected Group Pack/schedule mismatch")
            members = members_by_group[gid]
            raw, begin = group_buffer(packed, digest, raw_bytes, members)
            for episode in group["episodes"]:
                eid = episode["episode_id"]
                if eid not in attempted:
                    continue
                seen.add(eid)
                index, trusted = attempted[eid]
                try:
                    check(controls(db, eid + "/result.json") == results[eid]
                          and trusted["seed"] == group["seed"], "Per-episode sealed identity mismatch")
                    game_rows, decisions = project_game(raw, begin, members, hashes, index, trusted, episode,
                                                        results[eid], policies, run.codes)
                except (KeyError, ValueError, TypeError) as error:
                    failures.append({"episode_id": eid, "reason": str(error)})
                    continue
                rows.extend(game_rows)
                all_decisions += decisions
                reconciled_games.append(index)
        check(seen == attempted.keys(), "Selected episode population differs from prior verified archive")
    rows.sort(key=lambda r: (r.game, r.decision))
    arrays = shard_arrays(rows)
    arrays["reconciled_games"] = np.asarray(sorted(reconciled_games), dtype=np.int32)
    destination = run.output / f"{update:06}.npz"
    temporary = destination.with_suffix(".pending")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(destination)
    return {
        "update": update, "attempted_games": len(attempted), "games": len(reconciled_games),
        "all_actor_decisions": all_decisions, "rows": len(rows),
        "learner_excluded_decisions": all_decisions - len(rows),
        "critic_rows": int(np.isfinite(arrays["critic"]).sum()),
        "choices": dict(Counter(CHOICES[r.choice] for r in rows)),
        "reward": dict(Counter(str(r.reward) for r in rows)),
        "attack_observed": int(arrays["attack"][:, 0].sum()),
        "attack_attribute_observed": int(arrays["attack"][:, 4].sum()),
        "sale_observed": int(arrays["attack"][:, -2].sum()),
        "actor_dream": int(arrays["dream"][:, 0].sum()),
        "other_dream": int(arrays["dream"][:, 1].sum()),
        "refill": int(arrays["refill"].sum()),
        "refill_concealed": int((arrays["refill"] & (arrays["refill_card"] == 0)).sum()),
        "max_turn": int(arrays["turn"].max(initial=0)),
        "max_cards": max((max(len(r.cards[0]), len(r.cards[1]) + len(r.learned_public)) for r in rows), default=0),
        "bytes": destination.stat().st_size, "sha256": file_sha(destination), "failures": failures,
        "seconds": time.monotonic() - started, "peak_worker_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }


_WORKER: Run | None = None


def init_worker(run: Run) -> None:
    global _WORKER
    _WORKER = run


def worker(update: int) -> dict[str, Any]:
    assert _WORKER is not None
    return project_update(_WORKER, update)


def game_lengths(update: int) -> tuple[list[tuple[int, int, int, int]], dict[str, int]]:
    """Read complete per-game lengths from the committed digest of report.json."""
    assert _WORKER is not None
    source = _WORKER.source
    data = (source.parent / f"updates/{update:06}.json.zst").read_bytes()
    check(sha(data) == source.generations[update]["update_sha256"], "Committed update digest mismatch")
    committed = json.loads(zstd.decompress(data))
    collection = f"batch-{update - 1:06}"
    check(
        committed["status"] == "complete" and committed["generation"] == update
        and committed["run_id"] == RUN_ID and committed["batch_id"] == collection
        and committed["source_proof"]["manifest_sha256"] == committed["collection_manifest_sha256"],
        "Committed source proof mismatch",
    )
    path = source.root / f"originals/{RUN_ID}/collections/{collection}/collection.sqlite3"
    check(path.is_file() and not path.with_name(path.name + "-wal").exists(), "Missing or live Group Pack")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        digest = committed["source_proof"]["files"]["report.json"]["sha256"]
        report = controls(db, "report.json", digest)
    by_game = {row["episode_id"]: row for row in report["episodes"]}
    learner_proof = {
        (row["episode_id"], row["viewer"]): row for row in committed["source_proof"]["training_episodes"]
    }
    rows = []
    for episode, (index, trusted) in _WORKER.games[update].items():
        row = by_game[episode]
        check(
            row["game_id"] == trusted["game_id"] and row["seed"] == trusted["seed"]
            and row["policies"] == trusted["scheduled_policy_ids"] and row["end_kind"] == "natural"
            and learner_terminal_reward(row["outcome"], 1) == trusted["reward_p1"],
            "Complete game-length identity differs from verified archive",
        )
        counts = []
        for actor in (1, 2):
            target = learner_proof.get((episode, actor))
            if target is None:
                check(actor not in trusted["scheduled_learners"], "Missing expected learner source proof")
                counts.append(0)
            else:
                check(actor in trusted["scheduled_learners"] and target["game_id"] == trusted["game_id"],
                      "Learner source proof disagrees with prior scheduled participants")
                counts.append(target["decisions"])
        check(0 < sum(counts) <= row["decisions"], "Inconsistent learner and game decision totals")
        rows.append((index, row["decisions"], *counts))
    return rows, {key: committed[key] for key in ("accepted_decisions", "collected_decisions",
                                                 "used_decisions", "overshoot_decisions")}


def lengths_sidecar(run: Run, updates: list[int], workers: int) -> None:
    started = time.monotonic()
    rows = []
    counts = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork"),
                             initializer=init_worker, initargs=(run,)) as pool:
        for update, (batch, accepted) in zip(updates, pool.map(game_lengths, updates), strict=True):
            rows.extend(batch)
            counts.append({"update": update, **accepted})
    data = np.array(sorted(rows), dtype=np.int32)
    out = run.output.parent / "game-lengths.npz"
    pending = out.with_suffix(".pending")
    with pending.open("wb") as stream:
        np.savez_compressed(stream, game=data[:, 0], total_decisions=data[:, 1],
                            ppo_learner_decisions=data[:, 2:])
    pending.replace(out)
    audit = {
        "source": "committed updates source_proof.files report.json and training_episodes",
        "initial_sha256": ARCHIVE_SHA256, "join": "0-based gzip games.jsonl.gz line number",
        "final_turn": "not in authenticated report; not reconstructed",
        "games": data.shape[0], "decisions": int(data[:, 1].sum()),
        "ppo_learner_decisions": int(data[:, 2:].sum()),
        "ppo_update_counts": counts, "data_sha256": file_sha(out),
        "seconds": time.monotonic() - started,
    }
    path = out.with_suffix(".json")
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)
    print(json.dumps({k: v for k, v in audit.items() if k != "ppo_update_counts"}), flush=True)


def repair_receipt(path: Path, stage: Path, *, verify_transfer: bool = False) -> tuple[dict[str, Any], list[int]]:
    receipt = json.loads(path.read_bytes())
    supported = (D1_SCHEMA, TRANSFER_SCHEMA) if verify_transfer else (D1_SCHEMA,)
    check(receipt["schema"] in supported and receipt["run_id"] == RUN_ID
          and (receipt["schema"] != TRANSFER_SCHEMA or receipt["updates"] == list(TRANSFER_UPDATES))
          and receipt["initial_sha256"] == ARCHIVE_SHA256
          and receipt["public_columns"] == list(PUBLIC_COLUMNS)
          and receipt["attack_columns"] == list(ATTACK_COLUMNS)
          and [r["update"] for r in receipt["batches"]] == receipt["updates"],
          "Incompatible or incomplete extraction receipt")
    repair = []
    for row in receipt["batches"]:
        if row["failures"]:
            repair.append(row["update"])
        else:
            check(file_sha(stage / f'{row["update"]:06}.npz') == row["sha256"],
                  "A supposedly verified shard differs from its recorded digest")
    return receipt, repair


def verify_projection(out: Path) -> dict[str, Any]:
    receipt, failed = repair_receipt(out / "extraction-audit.json", out / "shards", verify_transfer=True)
    check(not failed, "Repair the failed selection before checking all per-game counts")
    lengths = json.loads((out / "game-lengths.json").read_bytes())
    path = out / "game-lengths.npz"
    check(
        file_sha(path) == lengths["data_sha256"] and lengths["initial_sha256"] == ARCHIVE_SHA256
        and receipt["games"] == lengths["games"] and receipt["all_actor_decisions"] == lengths["decisions"]
        and receipt["rows"] == lengths["ppo_learner_decisions"]
        and receipt["updates"] == [row["update"] for row in lengths["ppo_update_counts"]],
        "Projection receipt and authenticated PPO length receipt differ",
    )
    with np.load(path, allow_pickle=False) as f:
        games, full, learners = (f[name] for name in ("game", "total_decisions", "ppo_learner_decisions"))
    observed = np.zeros_like(learners)
    seen = np.zeros(len(games), dtype=np.bool_)
    for row in receipt["batches"]:
        with np.load(out / "shards" / f'{row["update"]:06}.npz', allow_pickle=False) as f:
            matched = f["reconciled_games"]
            ids, actors, ordinals = f["game"], f["actor"], f["decision"]
            confirmed, selected = games.searchsorted(matched), games.searchsorted(ids)
            check(
                np.array_equal(games[confirmed], matched) and np.array_equal(games[selected], ids)
                and not seen[confirmed].any() and len(np.unique(confirmed)) == len(matched)
                and np.isin(ids, matched).all() and np.all((actors >= 1) & (actors <= 2))
                and np.all(ordinals < full[selected])
                and np.unique(np.stack((ids, ordinals), axis=1), axis=0).shape[0] == len(ids),
                "Shard has an unknown, repeated, or out-of-range game decision",
            )
            seen[confirmed] = True
            np.add.at(observed, (selected, actors - 1), 1)
    check(seen.all() and np.array_equal(observed, learners), "Per-game learner counts differ from PPO evidence")
    return {
        "games": len(games), "learner_decisions": int(observed.sum()), "total_decisions": int(full.sum()),
        "exact_seat_counts": True,
        "all_committed_decisions_used": all(
            r["accepted_decisions"] == r["used_decisions"] == r["collected_decisions"] and r["overshoot_decisions"] == 0
            for r in lengths["ppo_update_counts"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--initial", type=Path, default=INITIAL_ARCHIVE)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--output", type=Path, help="Default: runs/in-game-v9, or its auxiliary dir for transfer.")
    parser.add_argument("--updates", type=int, nargs="+", help="Specific PPO updates, 1-based. Default: all 1,000.")
    parser.add_argument("--workers", type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lengths-only", action="store_true", help="Write the diagnostic game-lengths sidecar.")
    mode.add_argument("--repair", action="store_true", help="Retry only failed updates from a finished receipt.")
    mode.add_argument("--verify", action="store_true", help="Cross-check finished shards and PPO length receipts.")
    mode.add_argument("--transfer-sample", action="store_true",
                      help="Extract archived D2 and D3 from updates 901, 934, 967 and 1000 only.")
    args = parser.parse_args()
    if args.output is None:
        args.output = OUTPUT / "auxiliary" if args.transfer_sample else OUTPUT
    if args.verify:
        print(json.dumps(verify_projection(args.output), indent=2), flush=True)
        return
    if args.transfer_sample:
        check(args.updates is None, "Transfer scope is fixed to updates 901, 934, 967 and 1000")
    updates = list(TRANSFER_UPDATES) if args.transfer_sample else sorted(set(args.updates or range(1, 1001)))
    check(updates and 1 <= min(updates) <= max(updates) <= 1000, "Unsupported v9 update range")
    source = source_lineage(args.source.resolve())
    out = args.output.resolve()
    check(not out.is_relative_to(source.root), "Offline output cannot be inside the original archive")
    if args.transfer_sample:
        check(out != OUTPUT.resolve() and not out.is_relative_to(OUTPUT.resolve() / "shards"),
              "Transfer output must be separate from the D1 projection")
        receipt = out / "extraction-audit.json"
        check(not receipt.exists() or json.loads(receipt.read_bytes())["schema"] == TRANSFER_SCHEMA,
              "Transfer output already contains a different extraction")
    stage = out / "shards"
    previous = None
    if args.repair:
        check(args.updates is None, "Repair derives the update scope from the finished receipt")
        previous, updates = repair_receipt(out / "extraction-audit.json", stage)
        if not updates:
            print("No failed updates to repair.", flush=True)
            return
        print(f"Retrying failed updates {updates}", flush=True)
    games = trusted_games(args.initial, transfer_sample=args.transfer_sample)
    if args.lengths_only:
        out.mkdir(parents=True, exist_ok=True)
        lengths_sidecar(Run(source, games, {}, stage), updates, args.workers)
        return
    stage.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog(args.catalog)
    check(len(catalog) == DEFINITIONS, "Unsupported card catalog definition count")
    run = Run(source, games, {name: i for i, name in enumerate(sorted(catalog), 1)}, stage)
    reports, started = [], time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork"),
                             initializer=init_worker, initargs=(run,)) as pool:
        for report in pool.map(worker, updates):
            reports.append(report)
            if report["failures"]:
                print(json.dumps({"update": report["update"], "failures": report["failures"]}), flush=True)
            if len(updates) <= 10 or len(reports) % 20 == 0:
                print(f"update {report['update']} | {sum(r['rows'] for r in reports):,} decisions | "
                      f"{time.monotonic() - started:.1f}s", flush=True)
    elapsed_seconds = time.monotonic() - started
    repair_history = []
    if previous is not None:
        retained = {report["update"]: report for report in previous["batches"]}
        repair_history = [*previous.get("repair_history", []), {
            "updates": updates, "seconds": elapsed_seconds, "workers": args.workers,
            "previous_failures": [failure for update in updates for failure in retained[update]["failures"]],
        }]
        retained.update((report["update"], report) for report in reports)
        updates = previous["updates"]
        reports = [retained[update] for update in updates]
        elapsed_seconds += previous["seconds"]
    totals = {key: sum(row[key] for row in reports) for key in (
        "attempted_games", "games", "all_actor_decisions", "rows", "learner_excluded_decisions",
        "critic_rows", "attack_observed", "attack_attribute_observed", "sale_observed", "actor_dream",
        "other_dream", "refill", "bytes",
    )}
    totals["refill_concealed"] = sum(row.get("refill_concealed", 0) for row in reports)
    for key in ("choices", "reward"):
        count = Counter()
        for row in reports:
            count.update(row[key])
        totals[key] = dict(count)
    audit = {
        "schema": TRANSFER_SCHEMA if args.transfer_sample else D1_SCHEMA,
        "run_id": RUN_ID, "initial_sha256": ARCHIVE_SHA256,
        "simulator_revision": SIMULATOR, "catalog_sha256": CATALOG_SHA256,
        "source_versions": {"rules": RULES, "observation": 2, "public_event": 3, "journal": 6,
                            "manifest": 13, "schedule": 5, "update": 8, "reward": "natural-terminal-v1"},
        "public_columns": PUBLIC_COLUMNS, "attack_columns": ATTACK_COLUMNS, "choice_names": CHOICES,
        "definitions": DEFINITIONS, "card_capacity": CARD_CAPACITY, "card_states": CARD_STATES,
        "catalog_ids": list(run.codes), "workers": args.workers if previous is None else previous["workers"],
        "updates": updates,
        "seconds": elapsed_seconds, "repair_history": repair_history,
        "max_turn": max(row["max_turn"] for row in reports),
        "max_cards": max(row["max_cards"] for row in reports),
        "peak_worker_rss_bytes": max(row["peak_worker_rss_bytes"] for row in reports),
        "batches": reports, **totals,
    }
    temporary = out / "extraction-audit.pending"
    temporary.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(out / "extraction-audit.json")
    print(json.dumps({**totals, "seconds": audit["seconds"]}), flush=True)
    check(len(reports) == len(updates) and totals["games"] == totals["attempted_games"],
          f"Some selected source episodes failed verification; inspect {out / 'extraction-audit.json'}")
    if args.transfer_sample:
        lengths_sidecar(run, updates, args.workers)
        print(json.dumps(verify_projection(out), indent=2), flush=True)


if __name__ == "__main__":
    main()
