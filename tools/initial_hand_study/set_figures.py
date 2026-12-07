"""Render the architecture study's epoch, calibration, and data-size curves."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

NAMES = {
    "count-logistic": "Count logistic (prior)",
    "logistic-tuned": "Count logistic (tuned)",
    "count-mlp": "Count MLP",
    "shared-flat": "Shared + Flatten",
    "deepsets": "Deep Sets",
    "pairwise": "Pairwise",
    "residual": "Residual Pairwise",
    "attention": "Set Transformer",
}
COLORS = ("#35475a", "#126589", "#15755d", "#a85330", "#855487", "#908023", "#486a51", "#796d59")


def label(key: str) -> str:
    return NAMES.get(key, key.replace("-", " "))


def training_curves(data: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.15), layout="constrained")
    for i, (name, rows) in enumerate(data["screen"].items()):
        if name not in ("shared-flat", "deepsets", "pairwise", "residual", "attention"):
            continue
        fit = min(rows, key=lambda r: (r["validation"]["log_loss"], r["validation"]["reward_mse"]))
        history = fit["history"]
        color = COLORS[i % len(COLORS)]
        for j, metric in ((0, "train_log_loss"), (1, "log_loss"), (2, "reward_mse")):
            points = [(r["epoch"], r.get(metric) if j == 0 else r["validation"].get(metric))
                      for r in history]
            points = [(x, y) for x, y in points if y is not None]
            if not points:
                continue
            x, y = zip(*points, strict=True)
            axes[j].plot(x, y, "o-", ms=3, lw=1.25, label=label(name), color=color)
            if j != 0:
                axes[j].scatter([fit["epoch"]], [fit["validation"][metric]], s=55, facecolors="none",
                                edgecolors=color, linewidths=1.1)
    for axis, name in zip(axes, ("Training log loss", "Validation log loss", "Validation reward MSE"), strict=True):
        axis.set(xlabel="Epoch", ylabel=name)
        axis.grid(alpha=0.22)
    axes[0].legend(fontsize=8)
    fig.suptitle("Training trajectories • open circles mark the selected validation epoch")
    fig.savefig(out / "epoch-curves.png", dpi=175)
    plt.close(fig)


def learning_curve(data: dict, out: Path) -> None:
    primary = {
        "count-logistic", "logistic-tuned", "count-mlp", "shared-flat", "deepsets", "pairwise", "residual"
    }
    samples = defaultdict(lambda: defaultdict(list))
    for row in data["learning_curve"]:
        if row["arm"] in primary:
            samples[row["arm"]][row["games"]].append(row["metrics"])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), layout="constrained")
    ticks = sorted({n for model in samples.values() for n in model})
    for i, (name, model) in enumerate(samples.items()):
        n = sorted(model)
        color = COLORS[i % len(COLORS)]
        style = "o-" if len(n) == len(ticks) else "o"
        for axis, metric in zip(axes, ("log_loss", "reward_mse"), strict=True):
            grouped = [[row[metric] for row in model[size]] for size in n]
            axis.plot(n, [mean(values) for values in grouped], style, color=color, ms=4, lw=1.4,
                      label=label(name))
            if len(n) == len(ticks):
                axis.fill_between(n, [min(values) for values in grouped],
                                  [max(values) for values in grouped], color=color, alpha=0.12)
            else:
                for size, values in zip(n, grouped, strict=True):
                    axis.vlines(size, min(values), max(values), color=color, alpha=0.5)
    for axis, metric in zip(axes, ("Log loss", "Reward MSE"), strict=True):
        axis.set(xlabel="Training games", ylabel=metric, xscale="log")
        axis.set_xticks(ticks, [f"{n:,}" for n in ticks], rotation=28, ha="right")
        axis.grid(alpha=0.22)
    axes[0].legend(fontsize=8)
    fig.suptitle("D1 learning curves on reused Test • bands show sampling-seed ranges")
    fig.savefig(out / "learning-curve.png", dpi=175)
    plt.close(fig)


def calibration(data: dict, out: Path) -> None:
    fixed = data["fixed"]
    count = "logistic-tuned" if "logistic-tuned" in fixed else "count-logistic"
    keys = [k for k in (count, "deepsets", "pairwise", "residual", "attention") if k in fixed]
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.7), layout="constrained")
    for axis, outcome in zip(axes, ("win", "draw", "loss"), strict=True):
        axis.plot([0, 1], [0, 1], "--", color="#9ca3aa", lw=1, zorder=0)
        endpoints = []
        for i, key in enumerate(keys):
            color = COLORS[i % len(COLORS)]
            bins = fixed[key]["metrics"]["calibration"][outcome]
            points = [(r["predicted"], r["observed"], r["n"]) for r in bins if r["n"]]
            x, y, n = zip(*points, strict=True)
            endpoints.extend((*x, *y))
            axis.plot(x, y, color=color, lw=1.1, alpha=0.70)
            axis.scatter(x, y, s=[10 + min(65, count**0.5) for count in n], color=color,
                         label=label(key), alpha=0.85)
        upper = min(1, max(0.1, max(endpoints) * 1.08)) if outcome == "draw" else 1
        axis.set(xlim=(0, upper), ylim=(0, upper), xlabel="Mean predicted probability",
                 title=outcome.capitalize())
        axis.grid(alpha=0.22)
    axes[0].set_ylabel("Observed frequency")
    axes[0].legend(loc="upper left", fontsize=7)
    fig.suptitle("D1 reused Test calibration • marker size tracks bin count")
    fig.savefig(out / "calibration.png", dpi=175)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.results.read_bytes())
    args.output.mkdir(parents=True, exist_ok=True)
    training_curves(data, args.output)
    learning_curve(data, args.output)
    calibration(data, args.output)


if __name__ == "__main__":
    main()
