"""Evaluate frozen, blocked enrichment predictions and OpenMC repeatability."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
import time
import warnings

import numpy as np
from scipy.interpolate import PchipInterpolator, interp1d
import scipy
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF
import sklearn
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate import fit_neural, predict_neural, save_csv, DRAWS, NEURAL_SEEDS  # noqa: E402
from run_openmc import write_json  # noqa: E402


def load_references(output):
    config = json.loads((output / "run_config.json").read_text())
    for name, key in (("cases.csv", "cases_sha256"), ("protocol.json", "protocol_sha256")):
        if sha256((HERE / name).read_bytes()).hexdigest() != config[key]:
            raise ValueError(f"Run metadata does not match {name}")

    with (HERE / "cases.csv").open(newline="") as f:
        cases = list(csv.DictReader(f))
    with (output / "replicates.csv").open(newline="") as f:
        replicates = list(csv.DictReader(f))
    if len({r["seed"] for r in replicates}) != len(replicates):
        raise ValueError("Monte Carlo seeds must be unique.")

    grouped = {c["case_id"]: [] for c in cases}
    for r in replicates:
        grouped[r["case_id"]].append(r)
    rows = []
    for c in cases:
        group = grouped[c["case_id"]]
        minimum = config["test_edge_replicates"] if c["split"] in {"test", "edge"} else config["train_validation_replicates"]
        if len(group) != minimum or any(g[k] != value for g in group for k, value in c.items()):
            raise ValueError(f"Incorrect reference rows for {c['case_id']}")

        flux = np.asarray([float(g["flux_per_source_cm2"]) for g in group])
        se = np.asarray([float(g["flux_per_source_cm2_se"]) for g in group])
        if not (np.all(np.isfinite(flux) & (flux > 0)) and np.all(np.isfinite(se) & (se > 0))):
            raise ValueError(f"Invalid magnitude or uncertainty for {c['case_id']}.")

        weights = 1.0 / se**2
        weighted_center = np.average(flux, weights=weights)
        rows.append({**c, "replicates": len(flux), "reference": float(flux.mean()),
                     "reference_se": float(np.linalg.norm(se) / len(flux)),
                     "repeatability_q": float(np.sum(weights * (flux - weighted_center)**2)),
                     "repeatability_dof": len(flux) - 1})
    return rows


def summarize(records, model, partition, block):
    residual = np.asarray([r["residual"] for r in records])
    percent = np.asarray([r["abs_percentage_error"] for r in records])
    uncertainty_units = np.asarray([abs(r["residual_in_mc_se"]) for r in records])
    return {"partition": partition, "block": block, "model": model, "n": len(records),
            "mae": float(np.mean(np.abs(residual))), "rmse": float(np.sqrt(np.mean(residual**2))),
            "bias": float(np.mean(residual)), "mape_pct": float(np.mean(percent)),
            "worst_pct": float(np.max(percent)), "median_abs_error_in_mc_se": float(np.median(uncertainty_units)),
            "fraction_within_1p96_mc_se": float(np.mean(uncertainty_units <= 1.96)),
            "nonpositive_predictions": sum(r["predicted_flux"] <= 0 for r in records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HERE / "results")
    args = parser.parse_args()
    evaluation = args.run / "evaluation"
    evaluation.mkdir(exist_ok=True)

    torch.set_num_threads(1)
    refs = load_references(args.run)
    x = np.array([float(r["enrichment_wt_pct"]) for r in refs])
    y = np.array([r["reference"] for r in refs])
    se = np.array([r["reference_se"] for r in refs])
    split = np.array([r["split"] for r in refs])
    training = split == "train"
    validation = split == "validation"
    xc, xs = x[training].mean(), x[training].std()
    yc, ys = y[training].mean(), y[training].std()

    if not np.all(np.diff(x) > 0):
        raise ValueError("Case enrichments must be strictly increasing.")

    def features(values):
        return ((values - xc) / xs).reshape(-1, 1)

    def tx(values):
        return torch.tensor(features(values), dtype=torch.float32)

    def ty(values):
        return torch.tensor((values - yc) / ys, dtype=torch.float32).reshape(-1, 1)

    models, training_time, training_log = {}, {}, []
    started = time.perf_counter()
    models["linear"] = interp1d(x[training], y[training], fill_value="extrapolate", assume_sorted=True)
    training_time["linear"] = time.perf_counter() - started

    started = time.perf_counter()
    models["pchip"] = PchipInterpolator(x[training], y[training], extrapolate=True)
    training_time["pchip"] = time.perf_counter() - started

    started = time.perf_counter()
    gp = GaussianProcessRegressor(kernel=ConstantKernel(1, (1e-3, 1e3)) * RBF(1, (0.1, 20)),
                                  alpha=(se[training] / ys)**2, normalize_y=True, random_state=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        gp.fit(features(x[training]), y[training])
    training_time["gpr"] = time.perf_counter() - started
    models["gpr"] = lambda values: gp.predict(features(values))

    def neural_predict(ensemble, values):
        inputs = tx(values)
        noise = torch.randn(len(values), DRAWS, 4, generator=torch.Generator().manual_seed(157))
        return np.mean([predict_neural(m, inputs, noise).mean(axis=1) for m in ensemble], axis=0) * ys + yc

    for name, adversarial_weight in (("mlp", 0.0), ("cgan", 0.10)):
        started = time.perf_counter()
        ensemble = []
        for seed in NEURAL_SEEDS:
            model, epoch = fit_neural(
                tx(x[training]), ty(y[training]), tx(x[validation]), ty(y[validation]), seed, adversarial_weight)
            ensemble.append(model)
            training_log.append({"model": name, "initialization_seed": seed,
                                 "epoch_selected_using_validation": epoch, "adversarial_weight": adversarial_weight})
        training_time[name] = time.perf_counter() - started
        models[name] = lambda values, ensemble=ensemble: neural_predict(ensemble, values)

    predictions, metrics, sensitivity, timings = [], [], [], []
    heldout = (split == "test") | (split == "edge")
    points = x[heldout]
    ref_by_id = [r for r in refs if r["split"] in {"test", "edge"}]
    _, gp_sd = gp.predict(features(points), return_std=True)
    for name, predict in models.items():
        response = predict(points)
        if not np.all(np.isfinite(response)):
            raise ValueError(f"{name} produced a non-finite prediction.")

        model_rows = []
        for ref, score, latent_sd in zip(ref_by_id, response, gp_sd, strict=True):
            residual = float(score - ref["reference"])
            model_rows.append({
                **ref, "model": name, "predicted_flux": float(score), "residual": residual,
                "abs_percentage_error": 100 * abs(residual) / ref["reference"],
                "residual_in_mc_se": residual / ref["reference_se"],
                "gp_latent_sd": float(latent_sd) if name == "gpr" else "",
                "gp_inside_combined_95": bool(abs(residual) <= 1.96 * np.hypot(latent_sd, ref["reference_se"]))
                if name == "gpr" else "",
            })
        predictions.extend(model_rows)
        interior = [r for r in model_rows if r["split"] == "test"]
        edge = [r for r in model_rows if r["split"] == "edge"]
        metrics.extend((summarize(interior, name, "interior", "all"), summarize(edge, name, "edge", "upper_edge")))
        for block in sorted({r["block"] for r in interior}):
            metrics.append(summarize([r for r in interior if r["block"] == block], name, "interior", block))
            sensitivity.append({"omitted_interior_block": block, "model": name,
                                "mae": float(np.mean([abs(r["residual"]) for r in interior if r["block"] != block]))})

        for batch in (points[:1], x[split == "test"]):
            for _ in range(6):
                predict(batch)
            timing = []
            for _ in range(60):
                start = time.perf_counter_ns()
                predict(batch)
                timing.append((time.perf_counter_ns() - start) / 1e6)
            timings.append({"model": name, "fit_wall_s": training_time[name], "batch_size": len(batch),
                            "warm_median_ms": median(timing), "warm_p95_ms": float(np.quantile(timing, .95))})

    for path, records in (("references", refs), ("predictions", predictions), ("metrics", metrics),
                          ("leave_one_block_out", sensitivity), ("training", training_log), ("inference_timing", timings)):
        save_csv(evaluation / f"{path}.csv", records)
    write_json(evaluation / "analysis_config.json", {
        "evaluation_code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "neural_implementation_sha256": sha256((HERE.parent / "evaluate.py").read_bytes()).hexdigest(),
        "neural_seeds": NEURAL_SEEDS, "draws_per_case_per_seed": DRAWS,
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
                     "torch": torch.__version__}, "gpr_kernel": str(gp.kernel_), "gpr_warnings": [str(w.message) for w in caught],
        "split_counts": dict(Counter(split)),
    })
    for m in metrics:
        if m["block"] in {"all", "upper_edge"}:
            print(f"{m['partition']:9} {m['model']:8} MAE {m['mae']:.6f}  MAPE {m['mape_pct']:.4f}%  worst {m['worst_pct']:.4f}%")


if __name__ == "__main__":
    main()
