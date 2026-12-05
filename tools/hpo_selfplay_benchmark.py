"""Create isolated public-W8 campaign conditions for the formal A/C/D/E/F runs."""

from __future__ import annotations

import argparse
from pathlib import Path

from tools.hpo_selfplay_smoke import SMOKES, W8, isolate_destinations, read_toml
from tools.model5_comparison_config import _tables


def benchmark_config(arm: str, directory: Path, *, equal_decisions: int | None = None,
                     evaluation_concurrency: int | None = None) -> Path:
    from gf_cli.hpo_config import load_hpo_config

    if equal_decisions is not None and (arm not in ("C", "E") or equal_decisions < 1):
        raise ValueError("a positive matched decision budget requires C or E")
    campaign = read_toml(W8)
    raw_base = (W8.parent / campaign["base_experiment"]).resolve()
    base = read_toml(raw_base)
    for key, relative in base["references"].items():
        base["references"][key] = str((raw_base.parent / relative).resolve())
    base["server"]["config"] = str((raw_base.parent / base["server"]["config"]).resolve())
    output = directory.resolve()
    output.mkdir(parents=True, exist_ok=False)
    isolate_destinations(campaign, base, output)
    # Preserve the original validation seeds, paired opponents and audit settings.
    if arm == "A":
        updates, budget = 2, 1024
    else:
        weights = ({"self": 1.0} if arm == "C" else SMOKES["pair"][3] if arm == "D" else SMOKES["five"][3])
        campaign["training_opponents"] = {"version": "2", "generation_interval_updates": 2, "weights": weights}
        updates = 12 if arm == "F" else 8
        if equal_decisions is None:
            # Full collections, including both seats in self games.
            budget = updates * campaign["training"]["collection_games"] * 2 * 1024 + 1
        else:
            updates, budget = campaign["operating"]["max_updates"], equal_decisions
    campaign["decision_budget"] = budget
    campaign["operating"]["max_updates"] = updates
    panel = campaign["operating"]["checkpoint_evaluation"]
    panel["updates"] = sorted({point for point in panel["updates"] if point <= updates} | {updates})
    if evaluation_concurrency is not None:
        panel["game_concurrency"] = evaluation_concurrency
    (output / "base.toml").write_text("\n".join(_tables(base)) + "\n")
    target = output / "hpo.toml"
    target.write_text("\n".join(_tables(campaign)) + "\n")
    load_hpo_config(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("A", "C", "D", "E", "F"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--equal-decisions", type=int)
    parser.add_argument("--evaluation-concurrency", type=int,
                        help="Maximum concurrent evaluation pairs, bounded by the number of evaluation seeds")
    args = parser.parse_args()
    print(benchmark_config(args.arm, args.directory, equal_decisions=args.equal_decisions,
                           evaluation_concurrency=args.evaluation_concurrency))
