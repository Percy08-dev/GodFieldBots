"""Describe value changes across consecutive, same-actor refill observations."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from tools.in_game_study.extract import PUBLIC_COLUMNS
from tools.initial_hand_study.card_matrix import load_catalog
from tools.initial_hand_study.study import write_json


def candidate_refills(rows) -> tuple[np.ndarray, np.ndarray]:
    order = np.lexsort((rows["decision"], rows["game"]))
    before, after = order[:-1], order[1:]
    keep = (
        (rows["game"][before] == rows["game"][after])
        & (rows["actor"][before] == rows["actor"][after])
        & (rows["decision"][before] + 1 == rows["decision"][after])
        & rows["refill"][after].astype(bool)
    )
    return before[keep], after[keep]


def key(rows, i: int) -> tuple[int, int]:
    return int(rows["game"][i]), int(rows["decision"][i])


def load_examples(shards: Path, required: set, low: int, high: int) -> dict:
    result = {}
    for path in sorted(shards.glob("*.npz")):
        if not low <= int(path.stem) <= high:
            continue
        with np.load(path) as raw:
            matched = [(i, k) for i, k in enumerate(zip(raw["game"], raw["decision"], strict=True))
                       if k in required]
            if not matched:
                continue
            cards, state, actor, revision, drawn = (
                raw[k] for k in ("cards", "public", "actor", "revision", "refill_card")
            )
            for i, k in matched:
                if k in result:
                    raise ValueError(f"duplicated saved decision: {k}")
                result[k] = cards[i, 0], state[i], int(actor[i]), int(revision[i]), int(drawn[i])
    if required != result.keys():
        raise ValueError("forecast rows do not have an exact decision match in the shards")
    return result


def card_names(codes, vocabulary: tuple[str, ...]) -> Counter:
    result = Counter()
    for code in codes:
        if code:
            state, definition = divmod(int(code) - 1, len(vocabulary))
            label = vocabulary[definition]
            result[f"{label} (learned)" if state == 2 else label] += 1
    return result


def as_example(rows, i: int, j: int, snapshots: dict, vocabulary: tuple[str, ...]) -> dict:
    card_i, state_i, actor_i, revision_i, _ = snapshots[key(rows, i)]
    card_j, state_j, actor_j, revision_j, drawn = snapshots[key(rows, j)]
    if (actor_i, revision_i, actor_j, revision_j) != (
        rows["actor"][i], rows["revision"][i], rows["actor"][j], rows["revision"][j],
    ):
        raise ValueError("forecast and extracted actor or state revision disagree")
    before = card_names(card_i, vocabulary)
    after = card_names(card_j, vocabulary)
    differences = {}
    for k, left, right in zip(PUBLIC_COLUMNS, state_i, state_j, strict=True):
        if left != right and any(fragment in k for fragment in ("hp", "mp", "money", "status", "guardian")):
            differences[k] = [float(left), float(right)]
    return {
        "archived_game_index": int(rows["game"][i]),
        "actor": int(rows["actor"][i]),
        "updates": [int(rows["update"][i]), int(rows["update"][j])],
        "decisions": [int(rows["decision"][i]), int(rows["decision"][j])],
        "revisions": [int(rows["revision"][i]), int(rows["revision"][j])],
        "turns": [int(rows["turn"][i]), int(rows["turn"][j])],
        "value": [float(rows["selected_privileged_value"][i]), float(rows["selected_privileged_value"][j])],
        "critic": [float(rows["critic"][k]) if np.isfinite(rows["critic"][k]) else None for k in (i, j)],
        "perceived_multiset_added": dict(after - before),
        "perceived_multiset_removed": dict(before - after),
        "latest_actor_visible_draw_definition": vocabulary[drawn - 1] if drawn else None,
        "public_feature_changes": differences,
    }


def summarize(rows, shards: Path, vocabulary: tuple[str, ...], examples: int) -> dict:
    before, after = candidate_refills(rows)
    result = {
        "definition": "Adjacent accepted decisions of the same actor in the same game, "
                      "with a preceding actor-visible draw at the second observation.",
        "limitation": "Changes in perceived card multiplicities may include simultaneous effects "
                      "and do not identify a causal draw effect. Resources are the stored model features.",
        "visible_refill_decisions": int(rows["refill"].sum()),
        "adjacent_same_actor_pairs": len(before),
        "games": len(np.unique(rows["game"][after])),
        "examples_largest_absolute_value_change": [],
    }
    if not len(before):
        return result
    value = rows["selected_privileged_value"]
    delta = value[after] - value[before]
    result["value_change"] = {
        "mean": float(delta.mean()),
        "median_absolute": float(np.median(np.abs(delta))),
        "p95_absolute": float(np.quantile(np.abs(delta), 0.95)),
    }
    critic = rows["critic"]
    comparable = np.isfinite(critic[before]) & np.isfinite(critic[after])
    if comparable.any():
        actual = critic[after[comparable]] - critic[before[comparable]]
        same = np.abs(delta[comparable])
        result["critic_change_same_pairs"] = {
            "n": int(comparable.sum()), "median_absolute": float(np.median(np.abs(actual))),
            "p95_absolute": float(np.quantile(np.abs(actual), 0.95)),
        }
        result["value_change_same_pairs"] = {
            "n": int(comparable.sum()), "median_absolute": float(np.median(same)),
            "p95_absolute": float(np.quantile(same, 0.95)),
        }
    largest = np.argsort(-np.abs(delta), kind="stable")[:examples]
    required = {key(rows, i) for i in np.concatenate([before[largest], after[largest]])}
    if required:
        snapshots = load_examples(shards, required, int(rows["update"].min()), int(rows["update"].max()))
        result["examples_largest_absolute_value_change"] = [
            as_example(rows, i, j, snapshots, vocabulary)
            for i, j in zip(before[largest], after[largest], strict=True)
        ]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/in-game-v9"))
    parser.add_argument("--catalog", type=Path, default=Path("runs/initial-hand-matrix-v9/public-ja-v4.json"))
    parser.add_argument("--examples", type=int, default=4)
    args = parser.parse_args()
    with np.load(args.root / "value-predictions-D1.npz") as rows:
        fields = ("game", "actor", "decision", "revision", "turn", "update", "refill", "critic",
                  "selected_privileged_value")
        result = summarize({k: rows[k] for k in fields}, args.root / "shards",
                           tuple(sorted(load_catalog(args.catalog))), args.examples)
    write_json(args.root / "refill-trajectories.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "examples_largest_absolute_value_change"}))


if __name__ == "__main__":
    main()
