"""Compare flux surrogates using the enrichment blocks locked in cases.csv."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF
import torch
from torch import nn

CASES = Path(__file__).resolve().with_name("cases.csv")

DRAWS = 128
NEURAL_SEEDS = (4, 27, 91)


def read_cases(path):
    config = json.loads((path / "run_config.json").read_text())
    if config["smoke"] or config["case_manifest_sha256"] != sha256(CASES.read_bytes()).hexdigest():
        raise ValueError("Evaluation requires the full run and its original frozen case manifest.")

    with CASES.open(newline="") as f:
        manifest = list(csv.DictReader(f))
    records = {row["case_id"]: [] for row in manifest}
    with (path / "replicates.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            records[row["case_id"]].append(row)

    rows = []
    used_seeds = set()
    for case in manifest:
        runs = records[case["case_id"]]
        seeds = {int(row["seed"]) for row in runs}
        if len(runs) != config["replicates"] or len(seeds) != len(runs) or seeds & used_seeds:
            raise ValueError(f"Missing simulation or duplicated seed for {case['case_id']}")
        if any(row["enrichment_wt_pct"] != case["enrichment_wt_pct"] or row["split"] != case["split"] for row in runs):
            raise ValueError(f"Case manifest does not match {case['case_id']}")
        used_seeds.update(seeds)
        flux = np.array([float(row["flux_per_source_cm2"]) for row in runs])
        se = np.array([float(row["flux_per_source_cm2_se"]) for row in runs])
        if not (np.all(np.isfinite(flux) & (flux > 0)) and np.all(np.isfinite(se) & (se > 0))):
            raise ValueError(f"Invalid simulation values for {case['case_id']}")

        rows.append({**case, "reference": float(flux.mean()),
                     "reference_se": float(np.linalg.norm(se) / len(runs)),
                     "replicate_disagreement_in_se": float(abs(flux[0] - flux[1]) / np.linalg.norm(se))})
    return rows


def predict_neural(model, x, noise):
    with torch.inference_mode():
        inputs = x.repeat_interleave(noise.shape[1], dim=0)
        samples = model(torch.cat([inputs, noise.flatten(0, 1)], dim=1))
    return samples.reshape(len(x), -1).numpy()


def fit_neural(train_x, train_y, val_x, val_y, seed, adversarial_weight):
    torch.manual_seed(seed)
    generator = nn.Sequential(nn.Linear(5, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
    discriminator = nn.Sequential(nn.Linear(2, 32), nn.LeakyReLU(0.2), nn.Linear(32, 1))
    g_optimizer = torch.optim.Adam(generator.parameters(), lr=0.003)
    d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=0.003)
    train_noise = torch.Generator().manual_seed(seed + 1000)
    validation_noise = torch.randn(len(val_x), DRAWS, 4, generator=torch.Generator().manual_seed(89))
    bce = nn.BCEWithLogitsLoss()
    mse = nn.MSELoss()
    best_error = float("inf")
    best_state = None
    best_epoch = None
    for epoch in range(1, 601):
        noise = torch.randn(len(train_x), 4, generator=train_noise)
        fake = generator(torch.cat([train_x, noise], dim=1))
        if adversarial_weight:
            real_logit = discriminator(torch.cat([train_x, train_y], dim=1))
            fake_logit = discriminator(torch.cat([train_x, fake.detach()], dim=1))
            d_loss = (bce(real_logit, torch.ones_like(real_logit)) + bce(fake_logit, torch.zeros_like(fake_logit))) / 2
            d_optimizer.zero_grad(set_to_none=True)
            d_loss.backward()
            d_optimizer.step()

        g_loss = mse(fake, train_y)
        if adversarial_weight:
            fake_logit = discriminator(torch.cat([train_x, fake], dim=1))
            g_loss = g_loss + adversarial_weight * bce(fake_logit, torch.ones_like(fake_logit))
        g_optimizer.zero_grad(set_to_none=True)
        g_loss.backward()
        g_optimizer.step()

        if epoch % 20 == 0:
            predicted = predict_neural(generator, val_x, validation_noise).mean(axis=1)
            error = float(np.mean(np.abs(predicted - val_y.numpy().ravel())))
            if error < best_error:
                best_error, best_epoch = error, epoch
                best_state = {key: value.detach().clone() for key, value in generator.state_dict().items()}
    generator.load_state_dict(best_state)
    generator.eval()
    return generator, best_epoch


def save_csv(path, records):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    output = args.run / "evaluation"
    output.mkdir(exist_ok=True)
    torch.set_num_threads(1)

    rows = read_cases(args.run)
    x = np.asarray([float(row["enrichment_wt_pct"]) for row in rows])
    y = np.asarray([row["reference"] for row in rows])
    se = np.asarray([row["reference_se"] for row in rows])
    split = np.asarray([row["split"] for row in rows])
    training = split == "train"
    validation = split == "validation"
    test = split == "test"
    xc, xs = x[training].mean(), x[training].std()
    yc, ys = y[training].mean(), y[training].std()

    def features(values):
        return ((values - xc) / xs).reshape(-1, 1)

    def torch_features(values):
        return torch.tensor(features(values), dtype=torch.float32)

    def torch_targets(values):
        return torch.tensor((values - yc) / ys, dtype=torch.float32).reshape(-1, 1)

    fit_times = {}
    started = time.perf_counter()
    sort = np.argsort(x[training])
    ordered_x, ordered_y = x[training][sort], y[training][sort]

    def interpolate(values):
        return np.interp(values, ordered_x, ordered_y)

    fit_times["linear_interpolation"] = time.perf_counter() - started
    started = time.perf_counter()
    gp = GaussianProcessRegressor(
        kernel=ConstantKernel(1, (1e-3, 1e3)) * RBF(1, (0.1, 20)),
        alpha=(se[training] / ys) ** 2, normalize_y=True, random_state=0,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        gp.fit(features(x[training]), y[training])
    for warning in caught:
        print(f"GPR fit warning: {warning.message}", flush=True)
    fit_times["gaussian_process"] = time.perf_counter() - started

    def gaussian_process(values):
        return gp.predict(features(values))

    ensembles = {}
    training_log = []
    for label, weight in [("supervised_mlp", 0.0), ("conditional_gan", 0.10)]:
        started = time.perf_counter()
        ensemble = []
        for seed in NEURAL_SEEDS:
            model, epoch = fit_neural(
                torch_features(x[training]), torch_targets(y[training]),
                torch_features(x[validation]), torch_targets(y[validation]), seed, weight,
            )
            training_log.append({"model": label, "seed": seed, "selected_epoch": epoch,
                                 "adversarial_weight": weight})
            ensemble.append(model)
        ensembles[label] = ensemble
        fit_times[label] = time.perf_counter() - started

    def neural_prediction(values, label):
        noise = torch.randn(len(values), DRAWS, 4, generator=torch.Generator().manual_seed(157))
        cases = torch_features(values)
        return np.mean([predict_neural(m, cases, noise).mean(axis=1) for m in ensembles[label]], axis=0) * ys + yc

    models = {
        "linear_interpolation": interpolate,
        "gaussian_process": gaussian_process,
        "supervised_mlp": lambda values: neural_prediction(values, "supervised_mlp"),
        "conditional_gan": lambda values: neural_prediction(values, "conditional_gan"),
    }
    predictions, metrics, timing = [], [], []
    for label, model in models.items():
        prediction = model(x[test])
        if not np.isfinite(prediction).all():
            raise RuntimeError(f"Non-finite predictions for {label}")
        errors = abs(prediction - y[test])
        relative_errors = 100 * errors / y[test]
        for row, prediction_i, error, relative in zip(np.asarray(rows, dtype=object)[test], prediction, errors, relative_errors, strict=True):
            predictions.append({**row, "model": label, "prediction": float(prediction_i),
                                "absolute_error": float(error), "abs_percentage_error": float(relative),
                                "absolute_error_in_mc_se": float(error / row["reference_se"])})
        metrics.append({"model": label, "test_cases": int(test.sum()), "mae": float(errors.mean()),
                        "rmse": float(np.sqrt(np.mean(errors ** 2))),
                        "mape_pct": float(relative_errors.mean()), "worst_pct": float(relative_errors.max()),
                        "median_error_in_mc_se": float(np.median(errors / se[test])),
                        "nonpositive_predictions": int((prediction <= 0).sum())})

        for batch in (x[test][:1], x[test]):
            for _ in range(5):
                model(batch)
            samples = []
            for _ in range(40):
                start = time.perf_counter_ns()
                model(batch)
                samples.append((time.perf_counter_ns() - start) / 1e6)
            timing.append({"model": label, "training_wall_s": fit_times[label], "batch_cases": len(batch),
                           "median_ms": median(samples), "p95_ms": float(np.quantile(samples, 0.95))})

    save_csv(output / "case_references.csv", rows)
    save_csv(output / "test_predictions.csv", predictions)
    save_csv(output / "test_metrics.csv", metrics)
    save_csv(output / "neural_training.csv", training_log)
    save_csv(output / "cpu_timing.csv", timing)
    (output / "settings.json").write_text(json.dumps(
        {"neural_seeds": NEURAL_SEEDS, "neural_draws_per_seed": DRAWS, "gpr_kernel": str(gp.kernel_),
         "gpr_fit_warnings": [str(w.message) for w in caught], "torch_version": torch.__version__,
         "numpy_version": np.__version__, "split_sizes": {k: int((split == k).sum()) for k in ("train", "validation", "test")}},
        indent=2) + "\n")
    for record in metrics:
        print(f"{record['model']:22} MAE {record['mae']:.6f}  MAPE {record['mape_pct']:.3f}%"
              f"  worst {record['worst_pct']:.3f}%", flush=True)


if __name__ == "__main__":
    main()
