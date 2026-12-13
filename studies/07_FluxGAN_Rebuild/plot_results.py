"""Render the current held-out position and scalar flux comparison."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent / "results"


def rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def main():
    fig, (position, flux) = plt.subplots(1, 2, figsize=(9.2, 3.9), layout="constrained")
    phase = rows(ROOT / "trajectory/by_horizon.csv") + rows(ROOT / "trajectory_last_state/by_horizon.csv")
    labels = {
        "lstm_gan": ("LSTM-GAN", "#ac3b31"), "lstm_control": ("LSTM control", "#294d73"),
        "last_state_mlp": ("Last-state MLP", "#846819"), "training_analog": ("Training analogs", "#337664"),
        "persistence": ("Persistence", "#676b70"),
    }
    for key, (label, color) in labels.items():
        horizon = [r for r in phase if r["partition"] == "test" and r["model"] == key]
        position.plot([int(r["future_state"]) for r in horizon], [float(r["position_rmse_cm"]) for r in horizon],
                      label=label, color=color, marker="o", lw=1.8, ms=4)
    position.set(title="Neutron continuation", xlabel="Future stored state", ylabel="Position RMSE (cm)", xticks=[1, 2, 3])
    position.legend(frameon=False, fontsize=8, loc="upper left")
    scores = {r["model"]: r for r in rows(ROOT / "flux/metrics.csv") if r["partition"] == "interior"}
    order = ("gpr", "mlp", "cgan", "linear")
    amounts = [float(scores[key]["mape_pct"]) for key in order]
    flux.barh(range(4), amounts, color=["#294d73", "#676b70", "#ac3b31", "#337664"], height=0.52)
    flux.set_yticks(range(4), ["Gaussian process", "Supervised MLP", "Conditional GAN", "Interpolation"])
    flux.invert_yaxis()
    mc_reference = float(scores["cgan"]["median_reference_rel_se_pct"])
    flux.axvline(mc_reference, color="#32383f", ls="--", lw=1.1)
    flux.text(mc_reference + 0.004, 0.54, "Median OpenMC standard error", fontsize=8,
              transform=flux.get_xaxis_transform(), rotation=90, ha="left", va="center", color="#32383f")
    flux.set(title="Fuel-region flux", xlabel="Mean absolute percentage error (%)", xlim=(0, 0.237))
    for axis in (position, flux):
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(alpha=0.16, axis="y" if axis is position else "x")
    fig.savefig(ROOT / "heldout_comparison.png", dpi=180)


if __name__ == "__main__":
    main()
