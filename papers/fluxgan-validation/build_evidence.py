"""Create the discussion preprint's tables and figure from the saved evaluations."""

import csv
import json
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REBUILD = HERE.parents[1] / "studies" / "07_FluxGAN_Rebuild"


def read_csv(relative_path):
    with (REBUILD / relative_path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    flux_labels = {
        "linear": "Linear interpolation",
        "gpr": "Gaussian process",
        "mlp": "Matched non-adversarial network",
        "cgan": "Conditional GAN",
    }
    flux = {(row["model"], row["partition"]): row for row in read_csv("results/flux/metrics.csv")}
    trajectory = {
        (row["variant"], row["intervals"], row["partition"], row["group"]): row
        for row in read_csv("adversarial_study/results/fresh_metrics.csv")
    }
    summary = json.loads((REBUILD / "adversarial_study/results/fresh_summary.json").read_text())
    selected = summary["selected_gan"]
    labels = {
        "lstm_control": "Original LSTM",
        "lstm_gan": "Original LSTM--GAN",
        "control": "Matched LSTM",
        selected: "Selected LSTM--GAN",
    }
    rows = ["% Generated from the recovered project's saved benchmark data.",
            r"\newcommand{\FluxRows}{%"]
    for model, label in flux_labels.items():
        interior, edge = (flux[model, split] for split in ("interior", "edge"))
        rows.append(f"{label} & {float(interior['mape_pct']):.3f} & "
                    f"{float(interior['worst_percentage_error']):.3f} & "
                    f"{float(edge['mape_pct']):.3f}" + r" \\")
    rows += ["}", r"\newcommand{\TrajectoryRows}{%"]
    for model, label in labels.items():
        result = trajectory[model, "raw", "test", "all"]
        rows.append(f"{label} & {float(result['energy_score']):.6f} & "
                    f"{float(result['variogram_score']):.6f} & "
                    f"{float(result['position_rmse_cm']):.4f} & "
                    f"{100 * float(result['marginal_90pct_coverage']):.2f}" + r" \\")
    rows += [r"\midrule", "% The following rows use validation-fitted spread adjustments."]
    for model in ("control", selected):
        result = trajectory[model, "calibrated", "test", "all"]
        rows.append(f"{labels[model]}, calibrated & {float(result['energy_score']):.6f} & "
                    f"{float(result['variogram_score']):.6f} & {float(result['position_rmse_cm']):.4f} & "
                    f"{100 * float(result['marginal_90pct_coverage']):.2f}" + r" \\")
    rows.append("}")
    (HERE / "evidence_tables.tex").write_text("\n".join(rows) + "\n")

    colors = {"cgan": "#9a422e", "gpr": "#315a76", "reference": "#575f64"}
    points = [row for row in read_csv("results/flux/predictions.csv") if row["partition"] == "interior"]
    gan_points = [row for row in points if row["model"] == "cgan"]
    gpr_points = [row for row in points if row["model"] == "gpr"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 2.85), layout="constrained")
    for model, data, marker in [("cgan", gan_points, "o"), ("gpr", gpr_points, "s")]:
        ax1.scatter([float(row["enrichment_wt_pct"]) for row in data],
                    [float(row["abs_percentage_error"]) for row in data],
                    s=20, color=colors[model], marker=marker, zorder=3, alpha=.91,
                    label={"cgan": "GAN", "gpr": "GP"}[model])
    ax1.plot([float(row["enrichment_wt_pct"]) for row in gan_points],
             [100 * float(row["reference_standard_error"]) / float(row["reference_flux"])
              for row in gan_points], color=colors["reference"], linestyle="--",
             linewidth=1.15, label="OpenMC SE")
    ax1.set(xlabel=r"$^{235}$U enrichment (wt%)", ylabel="Absolute error or reference SE (%)",
            title="(a) Scalar fuel flux", ylim=(0, .41))
    ax1.legend(frameon=False, fontsize=7.5, loc="upper center", ncols=3, handletextpad=.4, columnspacing=.9)
    groups = sorted({group for variant, interval, split, group in trajectory
                     if variant == selected and interval == "raw" and split == "test"
                     and group.startswith("enrichment_")})
    comparisons = summary["comparisons"]["raw"]["energy_score"]
    deltas = [float(trajectory[selected, "raw", "test", group]["energy_score"])
              - float(trajectory["control", "raw", "test", group]["energy_score"]) for group in groups]
    # CSV means are rounded by the original float32 aggregation. The paired
    # summary averages differences before aggregating the enrichment means.
    if len(deltas) != 6 or abs(statistics.mean(deltas) - comparisons["mean_gan_minus_control"]) > 1e-8:
        raise ValueError("The plotted enrichment comparisons disagree with the saved summary.")
    scatter = [f"{float(group.split('_')[1]):.2f}" for group in groups]
    ax2.bar(scatter, [delta * 1e4 for delta in deltas],
            color=[colors["cgan"] if delta > 0 else colors["gpr"] for delta in deltas], width=.64)
    ax2.axhline(0, color="#555555", linewidth=.8)
    ax2.set(xlabel=r"$^{235}$U enrichment (wt%)", ylabel=r"GAN $-$ LSTM score ($\times 10^4$)",
            title="(b) Paired trajectory comparison")
    for axis in (ax1, ax2):
        axis.grid(axis="y", linewidth=.55, color="#e0e4e6")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.title.set_ha("left")
        axis.title.set_x(0)
    fig.savefig(HERE / "gan_benchmark_figure.pdf")
    print(f"Verified {len(gan_points)} interior flux cases and {len(deltas)} paired trajectory enrichments.")


if __name__ == "__main__":
    main()
