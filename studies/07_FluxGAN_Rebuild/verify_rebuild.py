"""Verify transport provenance, reload forecasts and test sensitivity to correct pairing."""
import csv
from hashlib import sha256
import json

import h5py
import numpy as np
import torch

from prepare_tracks import HERE, PREFIX, HORIZON, load_runs, windows
from train_trajectory import assert_splits, forecast, tensor
from trajectory_models import Generator, LastStateMLP, Normalizer, ensemble_energy_score
from predict_flux import flux_predictions


ROOT = HERE / "data" / "transport"
RESULTS = HERE / "results"


def positive_tracks():
    runs = load_runs(ROOT)
    differences = []
    with np.load(ROOT / "track_windows.npz", allow_pickle=False) as store:
        data = dict(store)
    assert_splits(data)
    for row in runs:
        run = HERE / row["run_directory"]
        seed = int(row["seed"])
        with h5py.File(run / row["statepoint_file"]) as f:
            if int(f["seed"][()]) != seed or f["energy_mode"][()] != b"continuous-energy":
                raise ValueError(f"Statepoint metadata mismatch at {run}.")
        with h5py.File(run / row["track_file"]) as f:
            if len(f) != int(row["recorded_primary_histories"]):
                raise ValueError(f"Missing histories at {run}")
        seed_indices = np.flatnonzero(data["seed"] == seed)
        recovered = list(windows(run / row["track_file"], seed))
        entries = zip(seed_indices, recovered, strict=True)
        for i, (history, start, states) in entries:
            if history != data["history"][i] or start != data["start"][i]:
                raise ValueError(f"Incorrect track identity or window start at {run}")
            differences.append(float(np.max(np.abs(states[:PREFIX] - data["prefix"][i]))))
            differences.append(float(np.max(np.abs(states[PREFIX:, :4] - data["target"][i]))))
    if max(differences) != 0:
        raise ValueError("Extracted windows disagree with original HDF5 trajectories.")
    return data, {"openmc_runs": len(runs), "recorded_histories": sum(int(r["recorded_primary_histories"]) for r in runs),
                  "windows_rechecked": len(data["seed"]), "window_file_sha256": sha256((ROOT / "track_windows.npz").read_bytes()).hexdigest()}


def mean_score(samples, target):
    pieces = []
    for j in range(0, len(target), 160):
        pieces.append(ensemble_energy_score(tensor(samples[j:j+160]), tensor(target[j:j+160])).numpy())
    return float(np.concatenate(pieces).mean())


def verify_forecasts(data):
    trajectory = RESULTS / "trajectory"
    state = torch.load(trajectory / "inference_config.pt", map_location="cpu", weights_only=True)
    expected_shape = (len(state["model_seeds"]), state["draws_per_model_seed"])
    if expected_shape != (2, 16):
        raise ValueError("Verification expects the frozen two-model, 32-draw forecasting protocol.")
    norm = Normalizer(**state["normalizer"])
    use = np.isin(data["split"], ["test", "edge"])
    x = tensor(norm.position_energy(data["prefix"][use]))
    c = tensor(norm.condition(data["enrichment"][use]))
    y = norm.position_energy(data["target"][use])
    partitions = data["split"][use]
    interior = partitions == "test"
    case_seeds = data["seed"][use]
    rng = np.random.default_rng(50093)
    scrambled = np.arange(len(y))
    for seed in set(case_seeds):
        indices = np.flatnonzero(case_seeds == seed)
        scrambled[indices] = rng.permutation(indices)
    outcomes = {}
    names = {
        "lstm_control": (trajectory, Generator),
        "lstm_gan": (trajectory, Generator),
        "last_state_mlp": (RESULTS / "trajectory_last_state", LastStateMLP),
    }
    for label, (path, constructor) in names.items():
        models = []
        for seed in state["model_seeds"]:
            ckpt = torch.load(path / f"{label}_{seed}.pt", weights_only=True, map_location="cpu")
            model = constructor().eval()
            model.load_state_dict(ckpt["generator"])
            models.append(model)
        recreated_normalized = forecast(models, x, c)
        replayed = norm.inverse(recreated_normalized)
        with np.load(path / "heldout_predictions.npz", allow_pickle=False) as generated:
            if not (np.array_equal(generated["seed"], case_seeds) and
                    np.array_equal(generated["history"], data["history"][use]) and
                    np.array_equal(generated["truth"], data["target"][use])):
                raise ValueError(f"Reference order mismatch for {label}")
            max_diff = float(np.max(np.abs(replayed - generated[label])))
        if max_diff > 1e-6:
            raise ValueError(f"Checkpoint reloaded output mismatch for {label}: {max_diff}")
        same = mean_score(recreated_normalized[interior], y[interior])
        mismatched = mean_score(recreated_normalized[interior], y[scrambled][interior])
        outcomes[label] = {
            "heldout_predictions_replayed": len(replayed), "draws_per_history": int(replayed.shape[1]),
            "max_absolute_difference_from_saved": max_diff,
            "interior_energy_score_with_correct_history": same,
            "interior_energy_score_within_run_shuffled_targets": mismatched,
        }
    return outcomes


def verify_flux():
    directory = RESULTS / "flux"
    with (directory / "predictions.csv").open(newline="") as file:
        table = list(csv.DictReader(file))
    summary = {}
    torch.set_num_threads(1)
    for model in ("mlp", "cgan"):
        rows = [r for r in table if r["model"] == model]
        x = np.array([float(r["enrichment_wt_pct"]) for r in rows])
        expected = np.array([float(r["predicted_flux"]) for r in rows])
        replay, _ = flux_predictions(x, directory, model)
        if not np.array_equal(replay, expected):
            raise ValueError(f"Scalar {model} checkpoint did not exactly reproduce the saved predictions.")
        summary[model] = {"cases": len(x), "max_absolute_difference_from_saved": float(np.max(abs(replay - expected)))}
    return summary


def compare_runs():
    with (RESULTS / "trajectory" / "metrics.csv").open(newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["partition"] == "test" and r["seed"] != "all"]
    gan = {r["seed"]: float(r["energy_score"]) for r in rows if r["model"] == "lstm_gan"}
    lstm = {r["seed"]: float(r["energy_score"]) for r in rows if r["model"] == "lstm_control"}
    if set(gan) != set(lstm):
        raise ValueError("GAN versus control must have matched transport runs.")
    paired = np.array([gan[run] - lstm[run] for run in sorted(gan)])
    bootstrap = np.random.default_rng(790).choice(paired, (10000, len(paired)), replace=True).mean(axis=1)
    return {"interior_transport_runs": len(paired), "gan_better_runs": int(np.sum(paired < 0)),
            "run_mean_gan_minus_control_energy_score": float(paired.mean()),
            "descriptive_run_bootstrap_95pct_range": np.quantile(bootstrap, (0.025, 0.975)).tolist()}


def main():
    torch.set_num_threads(2)
    data, provenance = positive_tracks()
    summary = {"transport": provenance, "reloaded_forecasts": verify_forecasts(data),
               "scalar_checkpoints": verify_flux(), "gan_vs_lstm_interpretation": compare_runs()}
    (RESULTS / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
