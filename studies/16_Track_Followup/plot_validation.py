"""Plot the original and extended collision-model validation curves by material and seed."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", required=True, type=Path)
    p.add_argument("--extended", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    materials = ((0, "Fuel"), (2, "Cladding"), (3, "Water"))
    seeds = (11, 12, 13)
    original = {s: torch.load(a.study / "results" / f"kernel_{s}.pt", map_location="cpu", weights_only=False)["report"] for s in seeds}
    colors = dict(zip(seeds, ("#1b6b93", "#a44324", "#4e752c")))
    fig, axes = plt.subplots(2, 3, figsize=(9, 5), layout="constrained")
    for col, (m, name) in enumerate(materials):
        axes[0, col].set_title(name)
        for s in seeds:
            data = json.loads((a.extended / f"kernel_{s}_{m}.json").read_text())
            for row, component in enumerate(("hazard", "outcome")):
                ax = axes[row, col]
                old = np.asarray(original[s][m][component + "_val"])
                new = np.asarray(data[component + "_val"])
                norm = lambda x: 100 * (x - old.min()) / abs(old.min())
                ax.plot(np.arange(1, len(new) + 1), norm(new), color=colors[s], lw=1, label=f"Seed {s}")
                ax.plot(np.arange(1, len(old) + 1), norm(old), color=colors[s], ls="--", lw=.8)
                best = data[component + "_epoch"]
                ax.scatter(best, norm(new)[best - 1], color=colors[s], s=11, zorder=3)
                ax.axhline(0, color="0.65", lw=.5)
                ax.set_yscale("symlog", linthresh=.25)
                if col == 0:
                    ax.set_ylabel(f"{component.capitalize()} loss change (%)")
                if row == 1:
                    ax.set_xlabel("Training epoch")
    axes[0, 2].legend(fontsize=7, loc="upper right", frameon=False)
    fig.suptitle("Validation loss relative to the original minimum\nOriginal schedule dashed, extended schedule solid")
    fig.savefig(a.out)
    plt.close(fig)


if __name__ == "__main__":
    main()
