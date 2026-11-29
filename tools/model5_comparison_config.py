"""Materialize a fixed Model4/5 comparison from the pinned 256-game config."""

from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "configs/hpo/mlp-256-convergence-1000-v3-startup-v2.toml"
VARIANTS = ("A", "U")


def _tables(value: dict[str, Any], parent: tuple[str, ...] = ()) -> list[str]:
    lines = ["[" + ".".join(parent) + "]"] if parent else []
    lines.extend(f"{key} = {json.dumps(item, ensure_ascii=False)}"
                 for key, item in value.items() if not isinstance(item, dict))
    for key, item in value.items():
        if isinstance(item, dict):
            lines.extend(["", *_tables(item, (*parent, key))])
    return lines


def comparison_config(variant: str, output: Path, *, updates: int, window: int,
                      destination_gib: int) -> dict[str, Any]:
    raw = tomllib.loads(BASELINE.read_text())
    raw["base_experiment"] = str((BASELINE.parent / raw["base_experiment"]).resolve())
    raw["stage"] = f"model5-comparison-{variant.lower()}"
    raw["operating"]["max_updates"] = updates
    raw["operating"]["checkpoint_evaluation"]["updates"] = [
        point for point in raw["operating"]["checkpoint_evaluation"]["updates"] if point < updates
    ] + [updates]
    raw["storage"].update(
        parent_root=str(output / "parents"),
        numeric_root=str(output / "parents"),
        campaign_dir=str(output / "parents/campaign"),
        optuna_path=str(output / "study.sqlite3"),
        originals_root=str(output / "originals"),
        destination_capacity_bytes=destination_gib * 1024**3,
    )
    raw["storage"]["hpo_diagnostics"].update(
        http_log_ram_root=f"/dev/shm/godfieldbots/http-logs/{output.name}",
        http_log_archive_root=str(output / "http-logs"),
    )
    if variant == "U":
        from gf_common.rust_player import (
            BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE,
            PARALLEL_WINDOW_MLP,
        )

        raw["model"].update(version="5", state={"kind": "identity"}, hand={"kind": "direct"},
                            heads={"actor_hidden_sizes": [64], "critic_hidden_sizes": [64]})
        raw["model"]["temporal"].update(kind=PARALLEL_WINDOW_MLP, window_size=window)
        raw["runtime"]["inference_recipe"] = BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("directory", type=Path, help="An unused measurement directory")
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--window", type=int, choices=(1, 4, 8, 16, 32), default=8)
    parser.add_argument("--destination-gib", type=int, default=8)
    parser.add_argument("--evaluation-concurrency", type=int)
    parser.add_argument("--evaluation-pairs", type=int)
    parser.add_argument("--decision-budget", type=int)
    parser.add_argument("--checkpoint-updates", type=int, nargs="+")
    parser.add_argument("--match-f-widths", action="store_true", help="Parallel window with F's 64/192/192 card/head widths")
    args = parser.parse_args()
    from gf_cli.hpo_config import campaign_config

    output = args.directory.resolve()
    raw = comparison_config(args.variant, output, updates=args.updates, window=args.window,
                            destination_gib=args.destination_gib)
    if args.match_f_widths:
        if args.variant != "U":
            parser.error("--match-f-widths requires U")
        raw["model"]["card"]["output_size"] = 64
        raw["model"]["heads"] = {"actor_hidden_sizes": [192], "critic_hidden_sizes": [192]}
    checkpoint = raw["operating"]["checkpoint_evaluation"]
    if args.evaluation_concurrency is not None:
        checkpoint["game_concurrency"] = args.evaluation_concurrency
    if args.evaluation_pairs is not None:
        if not 1 <= args.evaluation_pairs <= len(raw["evaluation_game_seeds"]):
            parser.error("--evaluation-pairs must fit the declared validation seed panel")
        raw["evaluation_game_seeds"] = raw["evaluation_game_seeds"][:args.evaluation_pairs]
    if args.decision_budget is not None:
        raw["decision_budget"] = args.decision_budget
    if args.checkpoint_updates is not None:
        checkpoint["updates"] = args.checkpoint_updates
    campaign_config(raw, origin=output)
    rendered = "\n".join(_tables(raw)) + "\n"
    if tomllib.loads(rendered) != raw:
        raise ValueError("comparison TOML differs from the validated settings")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "config.toml").open("x") as stream:
        stream.write(rendered)


if __name__ == "__main__":
    main()
