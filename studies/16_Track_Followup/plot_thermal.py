"""Plot fixed-spectrum and development-only thermal fuel diagnostics."""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decomposition", type=Path, required=True)
    parser.add_argument("--interventions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    fixed = json.loads(a.decomposition.read_text())
    runs = [json.loads(p.read_text()) for p in sorted(a.interventions.glob("*.json"))]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    x = [r["enrichment"] for r in fixed]
    for key, name, style in (
        ("thermal_absorption_error_percent", "Total absorption error", "-o"),
        ("total_rate_term_pp", "Total-rate term", "--s"),
        ("termination_probability_term_pp", "Termination probability term", "--^"),
    ):
        axes[0].plot(x, [r[key] for r in fixed], style, label=name, markersize=4)
    axes[0].set(xlabel="Fuel enrichment (wt%)", ylabel="Error relative to library (%)", title="Thermal absorption at fixed spectrum")
    arms = dict(baseline="Frozen kernel", rate="Total rate", termination="Termination",
                both="Rate + termination", scatter="Joint scattering")
    for i, (arm, label) in enumerate(arms.items()):
        group = [r for r in runs if r["intervention"] == arm]
        points = sorted(set(r["enrichment"] for r in group))
        means, errors = [], []
        for value in points:
            vals = [r["signed_error_percent"] for r in group if r["enrichment"] == value]
            means.append(np.mean(vals))
            errors.append([means[-1] - min(vals), max(vals) - means[-1]])
        axes[1].errorbar(np.asarray(points) + (i - 2) * .025, means, yerr=np.asarray(errors).T,
                         fmt="o", capsize=2, markersize=4, label=label)
    axes[1].set(xlabel="Fuel enrichment (wt%)", ylabel="Signed flux error (%)", title="Development-cell thermal fuel flux")
    for ax in axes:
        ax.axhline(0, color="0.55", lw=.65)
        ax.legend(fontsize=7, frameon=False)
    fig.savefig(a.out)
    plt.close(fig)


if __name__ == "__main__":
    main()
