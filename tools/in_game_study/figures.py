"""Draw archived D1 decision-value results without fitting models."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

matplotlib.use("Agg")


STYLES = {
    "F0": ("Initial hands", "#455163"),
    "critic": ("Saved PPO Critic", "#695580"),
    "F1": ("Public state", "#a35b2b"),
    "F2": ("Actor observation", "#3e7c69"),
    "F3": ("With opponent hand", "#23769a"),
    "F2a": ("Actor + defense context", "#868b22"),
    "F4": ("Opponent hand + defense context", "#185481"),
}


def write_plot(chart, path: Path) -> None:
    chart.savefig(path, dpi=175)
    plt.close(chart)


def turn_bands(study: dict, output: Path) -> None:
    names = study["feature_comparison_models"]
    bands = study["turn_bands"]
    chart, (values, gain) = plt.subplots(2, 1, figsize=(10, 7.2), layout="constrained", sharex=True)
    turns = list(bands)
    x = np.arange(len(turns))
    for feature in ("F0", "F1", "F2", "F3", "F4", "critic"):
        model = names.get(feature, feature)
        label, color = STYLES[feature]
        data = [bands[k]["metrics"][model].get("variance_reduction", np.nan) for k in turns]
        values.plot(x, 100 * np.asarray(data, dtype=float), marker="o", label=label, color=color, lw=1.6)
    values.set(ylabel="Explained variance (%)")
    values.axhline(0, lw=1, color="#9da8ae")
    values.legend(loc="best", fontsize=8, ncols=2)
    for plus, minus, title, color in (
        ("F3", "F2", "Same state and own view", "#23769a"),
        ("F4", "F2a", "Also with matched defense context", "#858b22"),
    ):
        key = f"{names[plus]}_minus_{names[minus]}"
        points = [bands[k]["paired"][key]["by_seed"].get("reward_mse_delta") for k in turns]
        idx = [i for i, p in enumerate(points) if p is not None and p["ci95"] is not None]
        effect = [-points[i]["estimate"] for i in idx]
        limits = [(-points[i]["ci95"][1], -points[i]["ci95"][0]) for i in idx]
        offset = -0.08 if plus == "F3" else 0.08
        if idx:
            at = np.asarray(idx) + offset
            low, high = zip(*limits, strict=True)
            gain.vlines(at, low, high, color=color, linewidth=1.2)
            gain.plot(at, effect, "o", color=color, label=title)
    gain.axhline(0, lw=1, color="#9da8ae")
    gain.set(ylabel="MSE saved by opponent hand", xlabel="Current turn / evaluated decisions")
    gain.legend(loc="best", fontsize=8)
    labels = [f'{k}\n{bands[k]["metrics"]["F0"]["n_decisions"]:,}' for k in turns]
    gain.set_xticks(x, labels)
    for axis in (values, gain):
        axis.grid(alpha=0.20)
    chart.suptitle("Archived D1 value prediction by current turn • paired 95% seed intervals")
    write_plot(chart, output / "turn-bands.png")


def calibration(study: dict, output: Path) -> None:
    chart, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    selected = study["selection"]["selected"]
    models = (
        ("F0", "Initial hands", "#455163"),
        (selected["ce_legal"], "Selected actor-only CE", "#3e7c69"),
        (selected["ce_privileged"], "Selected privileged CE", "#23769a"),
    )
    for axis, outcome in zip(axes, ("win", "draw", "loss"), strict=True):
        axis.plot([0, 1], [0, 1], "--", color="#a3abb1", lw=1.0)
        points = []
        for model, label, color in models:
            counts = study["fixed"][model]["calibration"][outcome]
            matched = [(r["predicted"], r["observed"], r["n"]) for r in counts if r["n"]]
            x, y, n = zip(*matched, strict=True)
            points.extend((*x, *y))
            axis.plot(x, y, color=color, lw=1.1, alpha=0.70)
            axis.scatter(x, y, s=[10 + min(58, count**0.5) for count in n], color=color, label=label)
        upper = min(1, max(0.1, max(points) * 1.08)) if outcome == "draw" else 1
        axis.set(xlabel="Mean predicted probability", title=outcome.capitalize(),
                 xlim=(0, upper), ylim=(0, upper))
        axis.grid(alpha=0.20)
    axes[0].set_ylabel("Observed frequency")
    axes[0].legend(fontsize=8)
    chart.suptitle("Reused D1 test calibration • marker size tracks bin count")
    write_plot(chart, output / "calibration.png")


def learning_curve(study: dict, output: Path) -> None:
    curves = defaultdict(lambda: defaultdict(list))
    for point in study["learning_curve"]:
        curves[point["visibility"]][point["n_games"]].append(point["metrics"]["reward_mse"])
    chart, axis = plt.subplots(figsize=(8.7, 4.5), layout="constrained")
    for key, label, color in (("legal", "Selected actor-only model", "#3e7c69"),
                              ("privileged", "Selected model with opponent hand", "#23769a")):
        sizes = sorted(curves[key])
        estimates = [curves[key][size] for size in sizes]
        axis.plot(sizes, [mean(values) for values in estimates], "o-", label=label, color=color)
        axis.fill_between(sizes, [min(a) for a in estimates], [max(a) for a in estimates], color=color, alpha=0.13)
    axis.axhline(study["fixed"]["critic"]["reward_mse"], ls="--", color="#695580", label="Saved PPO Critic")
    axis.set(xscale="log", xlabel="Training games",
             ylabel="Decision-weighted reward MSE on reused Test")
    sizes = sorted({size for panel in curves.values() for size in panel})
    axis.set_xticks(sizes, [f"{n:,}" for n in sizes])
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.legend(fontsize=8)
    axis.grid(alpha=0.20)
    chart.suptitle("Archived D1 learning curves • bands show sampling-seed ranges")
    write_plot(chart, output / "learning-curve.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    structure = json.loads(args.results.read_bytes())
    args.output.mkdir(parents=True, exist_ok=True)
    turn_bands(structure, args.output)
    calibration(structure, args.output)
    if structure["learning_curve"]:
        learning_curve(structure, args.output)


if __name__ == "__main__":
    main()
