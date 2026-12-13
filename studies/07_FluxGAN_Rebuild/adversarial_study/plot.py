"""Render the paired fresh scores and validation-calibrated coverage."""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"


def main():
    with (RESULTS / "fresh_metrics.csv").open(newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["partition"] == "test"]
    lock = json.loads((RESULTS / "model_lock.json").read_text())
    winner = lock["selected_gan"]
    colors = {"control": "#274b73", "gan": "#a73d31"}
    index = {(row["variant"], row["intervals"], row["group"]): row for row in rows}
    groups = sorted({row["group"] for row in rows if row["group"].startswith("enrichment_")})
    x = [float(group.removeprefix("enrichment_")) for group in groups]

    def value(model, method, group, field):
        return float(index[model, method, group][field])

    figure, (score, coverage) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for method, marker, color in (("raw", "o", "#a73d31"), ("calibrated", "s", "#686d76")):
        deltas = [1e4 * (value(winner, method, group, "energy_score") -
                         value("control", method, group, "energy_score")) for group in groups]
        score.scatter(x, deltas, marker=marker, s=34, color=color, label=method.capitalize(), zorder=3)
    score.axhline(0, color="#343b44", linestyle="--", linewidth=1)
    score.set(title="Paired joint forecast score", xlabel="Fresh U-235 enrichment (wt%)",
              ylabel="GAN minus LSTM (×10⁻⁴)\nLower favors GAN", xticks=x)
    score.legend(frameon=False, loc="upper left", fontsize=8)
    xpos = np.arange(2)
    width = 0.27
    for dx, model, label, color in ((-0.15, "control", "Matched LSTM", colors["control"]),
                                   (0.15, winner, "Selected GAN", colors["gan"])):
        values = [100 * value(model, method, "all", "marginal_90pct_coverage") for method in ("raw", "calibrated")]
        coverage.bar(xpos + dx, values, width=width, label=label, color=color)
        for i, y in enumerate(values):
            coverage.text(xpos[i] + dx, y - 5.2, f"{y:.1f}%", color="white", ha="center", fontsize=8)
    coverage.axhline(90, color="#343b44", linestyle="--", linewidth=1)
    coverage.set(title="Marginal interval coverage", ylim=(0, 105), ylabel="Observed coverage (%)",
                 xticks=xpos, xticklabels=["Raw", "Calibrated"])
    coverage.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=8, ncol=2)
    for axis in (score, coverage):
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", alpha=0.15)
    figure.savefig(RESULTS / "comparison.png", dpi=180)


if __name__ == "__main__":
    main()
