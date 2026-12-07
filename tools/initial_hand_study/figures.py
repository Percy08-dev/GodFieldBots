"""Render figures from the offline study's metrics JSON."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

COLORS = ("#145c87", "#c45627", "#18846d", "#8e5789", "#9d7b15", "#3d4858")


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png", dpi=175, bbox_inches="tight")
    plt.close(fig)


def calibration(d1: dict, out: Path) -> None:
    chart, axes = plt.subplots(1, 3, figsize=(10.6, 3.4), layout="constrained")
    selected = d1["selected"]
    fits = d1["fits"]
    competitors = [selected]
    family, _, feature = selected.rpartition("-")
    if feature in {"F2", "F3"} and f"{family}-F1" in fits:
        competitors.append(f"{family}-F1")
    constant = next((label for label in fits if label.lower().startswith("const")), None)
    if constant:
        competitors.append(constant)
    for axis, label in zip(axes, ("win", "draw", "loss"), strict=True):
        curves = []
        for name in competitors:
            bins = fits[name]["test"]["calibration"][label]
            points = [(r["predicted"], r["observed"], r["n"]) for r in bins if r["n"]]
            curves.append(points)
        upper = 1.0
        if label == "draw":
            upper = min(1.0, max(0.1, 1.1 * max(max(x, y) for c in curves for x, y, _ in c)))
        axis.plot([0, upper], [0, upper], "--", color="#9099a2", linewidth=1.0, label="Ideal")
        for color, name, points in zip(COLORS[: len(competitors)], competitors, curves, strict=True):
            x, y, n = zip(*points, strict=True)
            axis.plot(x, y, color=color, linewidth=1.2, alpha=0.8)
            axis.scatter(x, y, s=[8 + min(85, value**0.5) for value in n], color=color, label=name)
        axis.set(xlim=(0, upper), ylim=(0, upper), title=label.capitalize(),
                 xlabel="Mean predicted probability")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Observed class frequency")
    axes[0].legend(loc="upper left", fontsize=8)
    chart.suptitle("D1 independent test calibration • marker size increases with bin count")
    save(chart, out, "calibration")


def learning_curve(data: dict, out: Path) -> None:
    chart, axis = plt.subplots(figsize=(8.6, 4.5), layout="constrained")
    families = defaultdict(lambda: defaultdict(list))
    for row in data["learning_curve"]:
        families[(row["model"], row["feature"])][row["n_train"]].append(row["test"]["log_loss"])
    for i, ((model, feature), sizes) in enumerate(sorted(families.items())):
        n = sorted(sizes)
        average = [mean(sizes[k]) for k in n]
        color = COLORS[i % len(COLORS)]
        axis.plot(n, average, marker="o", color=color, label=f"{model} {feature}")
        axis.fill_between(n, [min(sizes[k]) for k in n], [max(sizes[k]) for k in n],
                          color=color, alpha=0.15)
    for label, fit in data["fixed"]["D1"]["fits"].items():
        if label.lower().startswith("const"):
            axis.axhline(fit["test"]["log_loss"], linestyle="--", color="#687481", label="Train class proportions")
            break
    axis.set(xscale="log", xlabel="Training games (log scale)", ylabel="Independent-test log loss",
             title="D1 learning curve • bands show the range across sampling seeds")
    ticks = sorted({row["n_train"] for row in data["learning_curve"]})
    axis.set_xticks(ticks, [f"{n:,}" for n in ticks], rotation=25, ha="right")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)
    save(chart, out, "learning-curve")


def online(rows: list[dict], out: Path) -> None:
    chart, axis = plt.subplots(figsize=(9.2, 4.6), layout="constrained")
    phases = {}
    methods = defaultdict(list)
    for row in rows:
        if row["method"] in {"C0", "C1", "C2", "C3", "C4", "C5"}:
            methods[row["method"]].append((row["generation"], row["metrics"]["log_loss"]))
            phases[row["generation"]] = row["phase"]
    boundaries = [g for g, phase in phases.items() if phase == "test"]
    if boundaries:
        axis.axvspan(min(boundaries) - 0.5, max(boundaries) + 0.5,
                     color="#e6edf0", label="Online test period")
    for i, (name, scores) in enumerate(sorted(methods.items())):
        x, y = zip(*sorted(scores), strict=True)
        axis.plot(x, y, color=COLORS[i], marker="o", markersize=3, linewidth=1.2, label=name)
    axis.set(xlabel="Generation block (50 PPO updates)", ylabel="Next-block log loss",
             title="D1 prequential evaluation • each block scored before its labels are used")
    axis.set_xticks(sorted(phases))
    axis.grid(alpha=0.2)
    axis.legend(ncol=4, fontsize=8)
    save(chart, out, "prequential")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.results.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    calibration(data["fixed"]["D1"], args.output)
    learning_curve(data, args.output)
    online(data["online"], args.output)


if __name__ == "__main__":
    main()
