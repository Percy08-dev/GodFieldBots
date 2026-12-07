"""Render calibration and learning curves for the initial-hand matrix study."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

MODELS = {
    "count-logistic": ("Count logistic", "#313d51"),
    "count-mlp": ("Count MLP", "#77848d"),
    "matrix-id": ("Matrix-ID", "#ad4a28"),
    "matrix-static": ("Matrix-Static", "#247965"),
    "matrix-full": ("Matrix-Full", "#195f98"),
}


def calibration(results: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    for axis, label in zip(axes, ("win", "draw", "loss"), strict=True):
        axis.plot([0, 1], [0, 1], "--", color="#9ba1a7", lw=1, zorder=0)
        points = []
        for key, (name, color) in MODELS.items():
            if key == "count-mlp":
                continue
            bins = results["fixed"][key]["metrics"]["calibration"][label]
            x, y, n = zip(*[(r["predicted"], r["observed"], r["n"]) for r in bins if r["n"]],
                          strict=True)
            axis.plot(x, y, color=color, lw=1.2, alpha=0.78)
            axis.scatter(x, y, s=[12 + min(60, v**0.5) for v in n], label=name, color=color)
            points.extend((*x, *y))
        upper = min(1, max(0.1, max(points) * 1.1)) if label == "draw" else 1
        axis.set(xlim=(0, upper), ylim=(0, upper), xlabel="Mean predicted probability",
                 title=label.capitalize())
        axis.grid(alpha=0.22)
    axes[0].set_ylabel("Observed frequency")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("D1 fixed test calibration • markers scale with bin count")
    fig.savefig(out / "calibration.png", dpi=175)
    plt.close(fig)


def learning_curve(results: dict, out: Path) -> None:
    values = defaultdict(lambda: defaultdict(list))
    for row in results["learning_curve"]:
        values[row["arm"]][row["games"]].append(row["metrics"]["log_loss"])
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), layout="constrained")
    ticks = sorted({n for series in values.values() for n in series})
    constant = results["fixed"].get("constant")
    for axis in axes:
        for key, (name, color) in MODELS.items():
            series = values[key]
            sizes = sorted(series)
            axis.plot(sizes, [mean(series[n]) for n in sizes], "o-", color=color, lw=1.6,
                      markersize=4, label=name)
            axis.fill_between(sizes, [min(series[n]) for n in sizes],
                              [max(series[n]) for n in sizes], color=color, alpha=0.08)
        if constant:
            axis.axhline(
                constant["metrics"]["log_loss"], ls=":", color="#878d93", label="Train class proportions"
            )
        axis.set(xscale="log", xlabel="Training games")
        axis.set_xticks(ticks, [f"{n:,}" for n in ticks], rotation=35, ha="right")
        axis.grid(alpha=0.22)
    axes[0].set(ylabel="Fixed-test log loss", title="Full range")
    axes[0].legend(fontsize=8)
    if constant:
        best = min(mean(scores) for model in values.values() for scores in model.values())
        threshold = constant["metrics"]["log_loss"]
        margin = 0.15 * max(0.01, threshold - best)
        axes[1].set(ylim=(best - margin, threshold + 2 * margin), title="Near the constant baseline")
    fig.suptitle("D1 learning curves • bands show the range across sampling seeds")
    fig.savefig(out / "learning-curve.png", dpi=175)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.results.read_bytes())
    args.output.mkdir(parents=True, exist_ok=True)
    calibration(data, args.output)
    learning_curve(data, args.output)


if __name__ == "__main__":
    main()
