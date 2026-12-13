"""Plot cost crossovers for the policies selected before the test set was scored."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    with (args.results / "compute_comparison.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows = [row for row in rows if row["selected_on_calibration"] == "True"
            and row["first_cpu_saving_query"] and row["scope"] in {"interior", "combined"}]
    if not rows:
        print("No calibration-selected policy demonstrated a crossover.")
        return
    grid_cols = min(2, len(rows))
    grid_rows = math.ceil(len(rows) / grid_cols)
    fig, axes = plt.subplots(grid_rows, grid_cols, figsize=(5.7 * grid_cols, 3.75 * grid_rows + 0.5),
                             squeeze=False)
    titles = {"interior": "Within the training box", "combined": "Mixed workload"}
    colors = {"direct": "#405471", "hybrid": "#b84b29"}
    for axis, row in zip(axes.ravel(), rows):
        fixed = float(row["fixed_cpu_s"])
        direct = float(row["direct_cpu_s_per_query"])
        hybrid = float(row["hybrid_cpu_s_per_query"])
        first = int(row["first_cpu_saving_query"])
        query = np.linspace(0, first * 1.6, 201)
        axis.plot(query, direct * query / 60, color=colors["direct"], label="Direct OpenMC", linewidth=2)
        axis.plot(query, (fixed + hybrid * query) / 60, color=colors["hybrid"], label="Surrogate + OpenMC fallback",
                  linewidth=2)
        axis.axvline(first, color="#7d7d7d", linestyle=":", linewidth=1)
        axis.scatter(first, direct * first / 60, color="#202429", zorder=5, s=24)
        axis.annotate(f"{first:,} queries", (first, direct * first / 60), xytext=(-9, 12),
                      textcoords="offset points", ha="right", color="#202429", fontsize=9)
        axis.set_title(f'{titles[row["scope"]]} · {row["tolerance_pct"]}% tolerance', loc="left", fontsize=11)
        axis.set_xlabel("Number of queries")
        axis.set_ylabel("Cumulative CPU minutes")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        axis.grid(color="#dadfe6", alpha=.65, linewidth=.6)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    for unused in axes.ravel()[len(rows):]:
        unused.set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=.13 if grid_cols == 1 else .08, right=.98,
                        bottom=.19 / grid_rows, top=.92, wspace=.30, hspace=.45)
    fig.savefig(args.results / "compute_crossover.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
