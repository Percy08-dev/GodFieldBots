"""Materialize one of the accepted short HPO6 self-play verification runs."""

from __future__ import annotations

import argparse
import tomllib
import uuid
from pathlib import Path
from typing import Any

from tools.model5_comparison_config import ROOT, _tables

CONFIGS = ROOT / "configs"
W8 = CONFIGS / "hpo/model5-w8-grouped-v7.toml"
MLP4 = CONFIGS / "hpo/mlp-256-convergence-1000-v3-startup-v2.toml"
MODELS = ("mlp", "gru", "transformer", "w1", "w4", "w8", "w16", "w32")
SMOKES = {
    "pair": (4, 4, 28_673, {"self": 0.5, "gen-1": 0.5}),
    "mixed": (8, 4, 40_961, {"heuristic": 0.25, "heuristic_refresh": 0.25,
                               "self": 0.25, "gen-1": 0.25}),
    "five": (10, 8, 122_881, {"heuristic": 0.2, "heuristic_refresh": 0.2,
                               "self": 0.3, "gen-1": 0.15, "gen-3": 0.15}),
    "heuristic": (2, 1, 2_049, {"heuristic": 1.0}),
    "heuristic_refresh": (2, 1, 2_049, {"heuristic_refresh": 1.0}),
}


def read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as source:
        return tomllib.load(source)


def isolate_destinations(campaign: dict[str, Any], base: dict[str, Any], output: Path) -> None:
    """Use fresh durable and tmpfs paths for one measured parent and its children."""
    parents = str(output / "parents")
    originals = str(output / "originals")
    work = Path("/dev/shm/godfieldbots/selfplay") / uuid.uuid5(uuid.NAMESPACE_URL, str(output)).hex
    base["storage"].update(db_root=originals, ram_root=str(work / "pack-work"),
                           collection_work_root=str(work / "collections"))
    base["run"]["output_dir"] = parents
    campaign["base_experiment"] = str(output / "base.toml")
    campaign["storage"].update(parent_root=parents, numeric_root=parents, originals_root=originals,
                               campaign_dir=str(output / "parents/campaign"), optuna_path=str(output / "study.sqlite3"))
    campaign["storage"]["hpo_diagnostics"].update(http_log_ram_root=str(work / "http-logs"),
                                                 http_log_archive_root=str(output / "http-logs"))


def materialize(profile: str, case: str, directory: Path) -> Path:
    from gf_cli.hpo_config import load_hpo_config

    if case not in ("pair", "mixed") and profile != "w8":
        raise ValueError(f"{case} requires the public W8 profile")
    games, updates, budget, weights = SMOKES[case]
    source = W8 if profile == "w8" else MLP4
    campaign = read_toml(source)
    base_path = (source.parent / campaign["base_experiment"]).resolve()
    base = read_toml(base_path)
    for key, relative in base["references"].items():
        base["references"][key] = str((base_path.parent / relative).resolve())
    base["server"]["config"] = str((base_path.parent / base["server"]["config"]).resolve())
    if profile.startswith("w"):
        campaign["model"] = read_toml(W8)["model"]
        campaign["model"]["temporal"]["window_size"] = int(profile[1:])
        campaign["runtime"]["inference_recipe"] = "batched-torch-parallel-window-v1"
    elif profile != "mlp":
        campaign["model_id"] = profile
        base["references"]["model"] = str(CONFIGS / f"models/card-instance-{profile}.toml")
        campaign["model"] = read_toml(CONFIGS / f"hpo/owned-{profile}-smoke.toml")["model"]
        campaign["encoder"] = "canonical-python"
        campaign.pop("ppo_source")
        campaign["runtime"]["inference_recipe"] = "batched-torch-sequence-v1"
        campaign["operating"]["numeric_budget_bytes"] = 512 * 1024**2
    output = directory.resolve()
    output.mkdir(parents=True, exist_ok=False)
    isolate_destinations(campaign, base, output)
    campaign["stage"] = f"selfplay-{profile}-{case}"
    campaign["decision_budget"] = budget
    campaign["training_opponents"] = {"version": "2", "generation_interval_updates": 2, "weights": weights}
    campaign["training"]["collection_games"] = games
    campaign["runtime"]["game_concurrency"] = games
    campaign["operating"].update(max_updates=updates, game_concurrency=games)
    # One validation seed with its seat swap. The timing panel is a separate run.
    campaign["evaluation_game_seeds"] = campaign["evaluation_game_seeds"][:1]
    panel = campaign["operating"]["checkpoint_evaluation"]
    panel.update(game_concurrency=1, updates=[0, updates])
    (output / "base.toml").write_text("\n".join(_tables(base)) + "\n")
    target = output / "hpo.toml"
    target.write_text("\n".join(_tables(campaign)) + "\n")
    load_hpo_config(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=MODELS)
    parser.add_argument("case", choices=tuple(SMOKES))
    parser.add_argument("directory", type=Path, help="A new isolated evidence directory on the data volume")
    args = parser.parse_args()
    print(materialize(args.profile, args.case, args.directory))
