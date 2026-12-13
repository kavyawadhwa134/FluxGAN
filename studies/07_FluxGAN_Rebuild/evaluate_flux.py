"""Fit a scalar cGAN and baselines on the frozen flux training design, then score new runs."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import interp1d
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF
import torch

from predict_flux import flux_predictions

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "01_Pin_Cell_Validation"
sys.path[:0] = [str(PILOT / "study"), str(PILOT)]
from evaluate_study import load_references  # noqa: E402
from evaluate import DRAWS, NEURAL_SEEDS, fit_neural, save_csv  # noqa: E402

SOURCE = PILOT / "study/results"
FRESH = HERE / "data/transport"


def load_fresh():
    benchmark = json.loads((SOURCE / "run_config.json").read_text())
    experiment = json.loads((FRESH / "config.json").read_text())
    if (benchmark["pin_model_sha256"] != experiment["pin_builder_sha256"] or
            benchmark["library_xml_sha256"] != experiment["cross_section_index_sha256"]):
        raise ValueError("Transport geometry or cross-section provenance does not match.")
    with (FRESH / "runs.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    cases = []
    for x in sorted({float(r["enrichment_wt_pct"]) for r in rows}):
        replicates = [r for r in rows if float(r["enrichment_wt_pct"]) == x]
        if len({r["seed"] for r in replicates}) != len(replicates) or len(replicates) != 2:
            raise ValueError(f"Expected two independent reference seeds for {x}.")
        y = np.array([float(row["fuel_flux_per_source_cm2"]) for row in replicates])
        se = np.array([float(row["fuel_flux_se"]) for row in replicates])
        if not (np.isfinite(y).all() and np.isfinite(se).all() and np.all(y > 0) and np.all(se > 0)):
            raise ValueError(f"Invalid fresh tally values for {x}.")
        cases.append({"enrichment_wt_pct": x, "reference_flux": float(y.mean()),
                      "reference_standard_error": float(np.linalg.norm(se) / 2),
                      "seed_a": replicates[0]["seed"], "seed_b": replicates[1]["seed"]})
    with (SOURCE / "replicates.csv").open(newline="") as file:
        previous_seeds = {r["seed"] for r in csv.DictReader(file)}
    if previous_seeds.intersection(r["seed"] for r in rows):
        raise ValueError("Fresh and training simulations share seeds.")
    return cases


def main():
    torch.set_num_threads(1)
    output = HERE / "results" / "flux"
    output.mkdir(parents=True, exist_ok=True)
    original = load_references(SOURCE)
    fresh = load_fresh()
    x = np.array([float(row["enrichment_wt_pct"]) for row in original])
    y = np.array([row["reference"] for row in original])
    se = np.array([row["reference_se"] for row in original])
    train = np.array([row["split"] == "train" for row in original])
    valid = np.array([row["split"] == "validation" for row in original])
    x_new = np.array([r["enrichment_wt_pct"] for r in fresh])
    if np.any(np.isclose(x_new[:, None], x[train | valid], atol=1e-12, rtol=0)):
        raise ValueError("Fresh benchmark includes a training or validation enrichment.")
    x_center, x_scale = x[train].mean(), x[train].std()
    y_center, y_scale = y[train].mean(), y[train].std()

    def features(values):
        return ((values - x_center) / x_scale).reshape(-1, 1)

    def input_tensor(values):
        return torch.tensor(features(values), dtype=torch.float32)

    def target_tensor(values):
        return torch.tensor((values - y_center) / y_scale, dtype=torch.float32).reshape(-1, 1)

    linear = interp1d(x[train], y[train], fill_value="extrapolate", assume_sorted=True)
    gp = GaussianProcessRegressor(kernel=ConstantKernel(1, (1e-3, 1e3)) * RBF(1, (0.1, 20)),
                                  alpha=(se[train] / y_scale)**2, normalize_y=True, random_state=0)
    gp.fit(features(x[train]), y[train])
    means = {"linear": linear(x_new), "gpr": gp.predict(features(x_new))}
    for name, weight in (("mlp", 0.0), ("cgan", 0.10)):
        for seed in NEURAL_SEEDS:
            model, epoch = fit_neural(input_tensor(x[train]), target_tensor(y[train]),
                                      input_tensor(x[valid]), target_tensor(y[valid]), seed, weight)
            path = output / f"{name}_{seed}.pt"
            torch.save({"generator": model.state_dict(), "selected_epoch": epoch, "adversarial_weight": weight,
                        "x_center": float(x_center), "x_scale": float(x_scale),
                        "y_center": float(y_center), "y_scale": float(y_scale)}, path)
        means[name], _ = flux_predictions(x_new, output, name)

    predictions, metrics = [], []
    for name, prediction in means.items():
        if not np.isfinite(prediction).all():
            raise ValueError(f"Non-finite prediction from {name}")
        model_rows = []
        for case, value in zip(fresh, prediction, strict=True):
            reference = case["reference_flux"]
            residual = float(value - reference)
            use = "interior" if x[train].min() < case["enrichment_wt_pct"] < x[train].max() else "edge"
            model_rows.append({**case, "partition": use, "model": name, "predicted_flux": float(value),
                               "residual": residual, "abs_percentage_error": 100 * abs(residual) / reference,
                               "residual_in_mc_se": residual / case["reference_standard_error"]})
        predictions.extend(model_rows)
        for split in ("interior", "edge"):
            rows = [r for r in model_rows if r["partition"] == split]
            metrics.append({"model": name, "partition": split, "cases": len(rows),
                            "mae": float(np.mean([abs(r["residual"]) for r in rows])),
                            "mape_pct": float(np.mean([r["abs_percentage_error"] for r in rows])),
                            "worst_percentage_error": max(r["abs_percentage_error"] for r in rows),
                            "median_reference_rel_se_pct": float(np.median([100 * r["reference_standard_error"] /
                                                                            r["reference_flux"] for r in rows]))})
    save_csv(output / "predictions.csv", predictions)
    save_csv(output / "metrics.csv", metrics)
    settings = {"training_enrichments": x[train].tolist(), "validation_enrichments": x[valid].tolist(),
                "fresh_enrichments": x_new.tolist(), "checkpoint_seeds": NEURAL_SEEDS, "draws_per_seed": DRAWS,
                "training_data_sha256": sha256((SOURCE / "replicates.csv").read_bytes()).hexdigest(),
                "fresh_data_sha256": sha256((FRESH / "runs.csv").read_bytes()).hexdigest()}
    (output / "evaluation_config.json").write_text(json.dumps(settings, indent=2) + "\n")
    for m in metrics:
        print(m, flush=True)


if __name__ == "__main__":
    main()
