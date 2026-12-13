"""Score locked models on fresh OpenMC runs, grouped by enrichment."""
import argparse
import csv
import json

import numpy as np
import torch

from fit import (
    ARCHIVE, HERE, PROJECT, PROTOCOL, RESULTS, WINDOWS,
    bounds_and_scale, digest, forecast, init_generator, joint_score, save_csv, tensor, write_json,
)
from prepare_tracks import BOUNDS_CM, PREFIX, windows
from trajectory_models import Normalizer

DATA = HERE / "data"


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def load_fresh(lock):
    config = json.loads((DATA / "config.json").read_text())
    if config["protocol_sha256"] != digest(PROTOCOL) or config["cases_sha256"] != digest(HERE / "cases.csv"):
        raise ValueError("The transport run does not match the frozen holdout design.")
    with np.load(DATA / "track_windows.npz", allow_pickle=False) as store:
        data = dict(store)
    with np.load(WINDOWS, allow_pickle=False) as store:
        if set(data["seed"]) & set(store["seed"]) or set(data["enrichment"]) & set(store["enrichment"]):
            raise ValueError("Fresh references overlap the previous transport runs.")
    if len(set(zip(data["seed"], data["history"], strict=True))) != len(data["seed"]):
        raise ValueError("A fresh history contributes more than one window.")
    for row in read_csv(DATA / "runs.csv"):
        seed = int(row["seed"])
        source = PROJECT / row["run_directory"] / row["track_file"]
        indices = np.flatnonzero(data["seed"] == seed)
        for index, (history, start, states) in zip(indices, windows(source, seed), strict=True):
            if (history != data["history"][index] or start != data["start"][index] or
                    row["split"] != data["split"][index] or
                    float(row["enrichment_wt_pct"]) != data["enrichment"][index] or
                    not np.array_equal(states[:PREFIX], data["prefix"][index]) or
                    not np.array_equal(states[PREFIX:, :4], data["target"][index])):
                raise ValueError(f"The stored window differs from {source} history {history}.")
    if digest(WINDOWS) != lock["training_windows_sha256"]:
        raise ValueError("The original training window archive changed after lock.")
    return data


def variogram_score(samples, actual):
    # Standardized future state channels, unordered pairs, exponent one half.
    pairs = np.triu_indices(samples.shape[-1] * samples.shape[-2], 1)
    blocks = []
    for start in range(0, len(actual), 160):
        end = start + 160
        x = samples[start:end].reshape(len(actual[start:end]), samples.shape[1], -1)
        y = actual[start:end].reshape(len(actual[start:end]), -1)
        observed = np.sqrt(np.abs(y[:, pairs[0]] - y[:, pairs[1]]))
        predicted = np.sqrt(np.abs(x[:, :, pairs[0]] - x[:, :, pairs[1]])).mean(axis=1)
        blocks.append(((predicted - observed)**2).mean(axis=1))
    return np.concatenate(blocks)


def metrics(samples, target, norm):
    if not np.isfinite(samples).all():
        raise ValueError("Model generated non-finite trajectory states.")
    physical = norm.inverse(samples)
    truth = norm.inverse(target)
    energy = np.power(10.0, physical[..., 3].astype(np.float64))
    invalid = np.any(abs(physical[..., :3]) > BOUNDS_CM + 1e-6, axis=-1) | ~np.isfinite(energy) | (energy <= 0)
    average = physical.mean(axis=1)
    pos_sq = np.sum((average[..., :3] - truth[..., :3])**2, axis=-1)
    log_mae = np.abs(average[..., 3] - truth[..., 3])
    lower, upper = np.quantile(samples, (0.05, 0.95), axis=1)
    coverage = (lower <= target) & (target <= upper)
    return {"energy_score": joint_score(samples, target), "variogram_score": variogram_score(samples, target),
            "position_mse_cm2": pos_sq.mean(axis=1), "log10_energy_mae": log_mae.mean(axis=1),
            "marginal_90pct_coverage": coverage.mean(axis=(1, 2)),
            "marginal_90pct_width_normalized": (upper - lower).mean(axis=(1, 2)),
            "physically_invalid_fraction": invalid.mean(axis=(1, 2))}


def aggregate(points, data, labels):
    rows = []
    for partition in ("test", "edge"):
        part = data["split"] == partition
        groups = [("all", part)]
        groups += [(f"enrichment_{x:.2f}", part & (data["enrichment"] == x))
                   for x in np.unique(data["enrichment"][part])]
        groups += [(str(seed), part & (data["seed"] == seed)) for seed in np.unique(data["seed"][part])]
        for group, indices in groups:
            scores = {k: float(v[indices].mean()) for k, v in points.items()}
            scores["position_rmse_cm"] = np.sqrt(scores.pop("position_mse_cm2")).item()
            rows.append({**labels, "partition": partition, "group": group, "histories": int(indices.sum()), **scores})
    return rows


def paired(a, b, data):
    use = data["split"] == "test"
    delta = a - b
    x = data["enrichment"]
    paired_values = np.array([delta[x == case].mean() for case in np.unique(x[use])])
    rng = np.random.default_rng(92003)
    sampled = rng.choice(paired_values, size=(12000, len(paired_values)), replace=True).mean(axis=1)
    return {"mean_gan_minus_control": float(paired_values.mean()), "interior_enrichments": len(paired_values),
            "gan_better_enrichments": int(np.count_nonzero(paired_values < 0)),
            "descriptive_enrichment_bootstrap_95pct_range": np.quantile(sampled, (0.025, 0.975)).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare regeneration to saved files")
    args = parser.parse_args()
    torch.set_num_threads(2)
    lock_file = RESULTS / "model_lock.json"
    if not lock_file.is_file():
        raise ValueError("Run the validation-only training and lock procedure before scoring fresh data.")
    lock = json.loads(lock_file.read_text())
    for filename, sha in lock["frozen_sources_sha256"].items():
        if digest(PROJECT / filename) != sha:
            raise ValueError(f"Frozen experiment source changed after checkpoint lock: {filename}")
    data = load_fresh(lock)
    norm = Normalizer(**lock["normalizer"])
    x = tensor(norm.position_energy(data["prefix"]))
    c = tensor(norm.condition(data["enrichment"]))
    truth = norm.position_energy(data["target"])
    result, point_scores, saved_draws = [], {}, {}
    selected = lock["selected_gan"]

    for group, base in (("arms", RESULTS / "checkpoints"), ("archived", ARCHIVE)):
        for name, variant in lock[group].items():
            checkpoint_paths = []
            for filename, sha in variant.get("checkpoints", variant.get("checkpoint_sha256")).items():
                path = base / filename
                if digest(path) != sha:
                    raise ValueError(f"Checkpoint changed after lock: {filename}")
                checkpoint_paths.append(path)
            raw = forecast([init_generator(path) for path in checkpoint_paths], x, c)
            versions = [("raw", raw)]
            if name in ("control", selected):
                versions.append(("calibrated", bounds_and_scale(raw, variant["calibration_scales"])))
            for method, forecasts in versions:
                score = metrics(forecasts, truth, norm)
                point_scores[(name, method)] = score
                result.extend(aggregate(score, data, {"variant": name, "intervals": method}))
                if name in ("control", selected):
                    saved_draws[f"{name}_{method}"] = norm.inverse(forecasts)
                summary = result[-(2 + len(np.unique(data["enrichment"])) + len(np.unique(data["seed"]))):]
                interior = next(row for row in summary if row["group"] == "all" and row["partition"] == "test")
                print(f"{name} {method}: interior joint ES {interior['energy_score']:.6f}", flush=True)

    comparisons = {}
    for method in ("raw", "calibrated"):
        comparisons[method] = {
            score: paired(point_scores[selected, method][score], point_scores["control", method][score], data)
            for score in ("energy_score", "variogram_score")
        }
    summary = {
        "selected_gan": selected, "model_lock_sha256": digest(lock_file),
        "fresh_windows_sha256": digest(DATA / "track_windows.npz"),
        "interior_histories": int(np.sum(data["split"] == "test")),
        "edge_histories": int(np.sum(data["split"] == "edge")),
        "transport_runs": int(len(set(data["seed"]))),
        "comparisons": comparisons,
    }

    array_path = RESULTS / "primary_forecasts.npz"
    scores_path = RESULTS / "fresh_metrics.csv"
    if args.verify:
        with np.load(array_path, allow_pickle=False) as original:
            for k, v in saved_draws.items():
                if not np.array_equal(original[k], v):
                    raise ValueError(f"Forecasts do not reproduce exactly for {k}.")
        prior_rows = read_csv(scores_path)
        if [{k: str(v) for k, v in row.items()} for row in result] != prior_rows:
            raise ValueError("Fresh metric rows do not reproduce exactly.")
        print("Reproduced primary forecasts and metrics exactly from locked checkpoints.")
    else:
        save_csv(scores_path, result)
        np.savez_compressed(array_path, **saved_draws, actual=data["target"], prefix=data["prefix"], seed=data["seed"],
                            case=data["case"], split=data["split"], enrichment=data["enrichment"], history=data["history"])
        write_json(RESULTS / "fresh_summary.json", summary)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
