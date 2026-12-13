"""Train and evaluate a stochastic LSTM with and without adversarial loss."""
import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from prepare_tracks import BOUNDS_CM, HORIZON
from trajectory_models import (
    Discriminator, Generator, LATENT, Normalizer, draw_forecasts, ensemble_energy_score, point_norm,
)

HERE = Path(__file__).resolve().parent
INITIALIZATIONS = (271, 947)
DRAWS_PER_SEED = 16
EPOCHS = 14
BATCH = 160
MAX_TRAIN_PER_RUN = 900
TRAIN_WEIGHTS = {"lstm_control": 0.0, "lstm_gan": 0.08}


def write_csv(path, records):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def assert_splits(data):
    if set(data["split"]) != {"train", "validation", "test", "edge"}:
        raise ValueError("All four frozen splits must be present.")
    for ids in (data["seed"], data["case"], data["enrichment"]):
        membership = {part: set(ids[data["split"] == part]) for part in np.unique(data["split"])}
        if sum(map(len, membership.values())) != len(set().union(*membership.values())):
            raise ValueError("An enrichment or transport run crosses the split boundary.")
    if len(set(zip(data["seed"], data["history"], strict=True))) != len(data["seed"]):
        raise ValueError("A source history contributes multiple windows.")


def validation_score(model, x, y, c):
    rng = torch.Generator().manual_seed(518)
    model.eval()
    scores = []
    with torch.inference_mode():
        for xa, ya, ca in zip(x.split(BATCH), y.split(BATCH), c.split(BATCH), strict=True):
            noise = torch.randn(len(xa), 12, LATENT, generator=rng)
            scores.append(ensemble_energy_score(draw_forecasts(model, xa, ca, noise), ya))
    return float(torch.cat(scores).mean())


def train(x, y, c, validation, seed, adversarial_weight, generator_factory=Generator):
    torch.manual_seed(seed)
    generator = generator_factory()
    discriminator = Discriminator() if adversarial_weight else None
    gen_opt = torch.optim.Adam(generator.parameters(), lr=0.002)
    dis_opt = torch.optim.Adam(discriminator.parameters(), lr=0.001) if discriminator is not None else None
    sequence_rng = torch.Generator().manual_seed(seed + 5)
    noise_rng = torch.Generator().manual_seed(seed + 6)
    train_batches = DataLoader(TensorDataset(x, y, c), batch_size=BATCH, shuffle=True, generator=sequence_rng)
    best = (float("inf"), 0, None)
    history = []
    for epoch in range(1, EPOCHS + 1):
        generator.train()
        batch_scores = []
        for xa, ya, ca in train_batches:
            latent_a, latent_b = torch.randn(2, len(ya), LATENT, generator=noise_rng)
            sample_a = generator(xa, ca, latent_a)
            sample_b = generator(xa, ca, latent_b)
            score = (0.5 * point_norm(sample_a - ya) + 0.5 * point_norm(sample_b - ya)
                     - 0.5 * point_norm(sample_a - sample_b)).mean()
            loss = score
            if discriminator is not None:
                dis_opt.zero_grad(set_to_none=True)
                real_logit = discriminator(xa, ca, ya)
                fake_logit = discriminator(xa, ca, sample_a.detach())
                dis_loss = 0.5 * (F.softplus(-real_logit).mean() + F.softplus(fake_logit).mean())
                dis_loss.backward()
                dis_opt.step()
                discriminator.requires_grad_(False)
                loss = loss + adversarial_weight * F.softplus(-discriminator(xa, ca, sample_a)).mean()
            gen_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), 2.0)
            gen_opt.step()
            if discriminator is not None:
                discriminator.requires_grad_(True)
            batch_scores.append(float(score.detach()))
        selection = validation_score(generator, *validation)
        history.append({"epoch": epoch, "train_energy_score": float(np.mean(batch_scores)),
                        "validation_energy_score": selection})
        if selection < best[0]:
            best = (selection, epoch, {k: v.detach().clone() for k, v in generator.state_dict().items()})
        print(f"seed={seed} adv={adversarial_weight:.2f} epoch {epoch:02} val ES {selection:.5f}", flush=True)
    return best, history


def forecast(models, x, c):
    rng = torch.Generator().manual_seed(58394)
    batches = []
    with torch.inference_mode():
        for xa, ca in zip(x.split(BATCH), c.split(BATCH), strict=True):
            noise = torch.randn(len(xa), DRAWS_PER_SEED, LATENT, generator=rng)
            chunks = [draw_forecasts(model, xa, ca, noise) for model in models]
            batches.append(torch.cat(chunks, dim=1).numpy())
    return np.concatenate(batches)


def neighbor_features(prefix, condition):
    return np.column_stack([prefix[:, -3:].reshape(len(prefix), -1), condition])


def summarize(label, partition, run, energy_score, position_squared, log_error, coverage, physical, indices):
    return {"model": label, "partition": partition, "seed": run, "histories": int(indices.sum()),
            "energy_score": float(np.mean(energy_score[indices])),
            "position_rmse_cm": float(np.sqrt(np.mean(position_squared[indices]))),
            "energy_log10_mae": float(np.mean(log_error[indices])),
            "marginal_90pct_coverage": float(np.mean(coverage[indices])),
            "physical_domain_violation_fraction": float(np.mean(physical[indices]))}


def score_model(label, samples, actual, norm, split, run_ids):
    if not np.isfinite(samples).all():
        raise ValueError(f"{label} produced non-finite predictions.")
    score = []
    for start in range(0, len(samples), BATCH):
        end = start + BATCH
        score.append(ensemble_energy_score(tensor(samples[start:end]), tensor(actual[start:end])).numpy())
    energy_score = np.concatenate(score)
    real = norm.inverse(actual)
    physical_samples = norm.inverse(samples)
    point = physical_samples.mean(axis=1)
    position_squared = np.sum((point[..., :3] - real[..., :3])**2, axis=-1)
    log_error = abs(point[..., 3] - real[..., 3])
    quantiles = np.quantile(physical_samples, (0.05, 0.95), axis=1)
    coverage = (real >= quantiles[0]) & (real <= quantiles[1])
    position_violations = np.any(abs(physical_samples[..., :3]) > BOUNDS_CM + 1e-6, axis=-1)
    energy = 10.0 ** physical_samples[..., 3].astype(np.float64)
    physical = position_violations | (energy <= 0) | (~np.isfinite(energy))
    rows = []
    per_horizon = []
    for p in ("test", "edge"):
        use = split == p
        rows.append(summarize(label, p, "all", energy_score, position_squared, log_error, coverage, physical, use))
        for seed in np.unique(run_ids[use]):
            rows.append(summarize(label, p, int(seed), energy_score, position_squared, log_error, coverage,
                                  physical, run_ids == seed))
        for h in range(HORIZON):
            per_horizon.append({"model": label, "partition": p, "future_state": h + 1,
                                "position_rmse_cm": float(np.sqrt(np.mean(position_squared[use, h]))),
                                "energy_log10_mae": float(np.mean(log_error[use, h]))})
    return rows, per_horizon


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HERE / "results" / "trajectory")
    args = parser.parse_args()
    output = args.run.resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    file = HERE / "data" / "transport" / "track_windows.npz"
    with np.load(file, allow_pickle=False) as archived:
        data = dict(archived)
    assert_splits(data)
    train_indices = np.flatnonzero(data["split"] == "train")
    train_rng = np.random.default_rng(6400)
    sampled = []
    for seed in sorted(set(data["seed"][train_indices])):
        indices = train_indices[data["seed"][train_indices] == seed]
        sampled.extend(train_rng.choice(indices, min(MAX_TRAIN_PER_RUN, len(indices)), replace=False))
    training = np.sort(sampled)
    validation = data["split"] == "validation"
    testing = np.isin(data["split"], ("test", "edge"))
    norm = Normalizer.fit(data["prefix"][training], data["target"][training], data["enrichment"][training])
    prefix, target = norm.position_energy(data["prefix"]), norm.position_energy(data["target"])
    condition = norm.condition(data["enrichment"])
    x, y, c = map(tensor, (prefix, target, condition))
    torch.save({"normalizer": asdict(norm), "draws_per_model_seed": DRAWS_PER_SEED,
                "model_seeds": INITIALIZATIONS}, output / "inference_config.pt")
    metrics, horizons, log = [], [], []
    forecasts = {}

    for label, adv in TRAIN_WEIGHTS.items():
        models = []
        for seed in INITIALIZATIONS:
            best, history = train(x[training], y[training], c[training], (x[validation], y[validation], c[validation]), seed, adv)
            checkpoint = output / f"{label}_{seed}.pt"
            torch.save({"epoch": best[1], "validation_energy_score": best[0], "generator": best[2]}, checkpoint)
            restored = Generator().eval()
            restored.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["generator"])
            models.append(restored)
            log.extend({"model": label, "seed": seed, "selected_epoch": best[1], **row} for row in history)
        forecasts[label] = forecast(models, x[testing], c[testing])

    forecasts["persistence"] = np.repeat(prefix[testing, None, -1:, :4], HORIZON, axis=2)
    neighbors = NearestNeighbors(n_neighbors=DRAWS_PER_SEED * len(INITIALIZATIONS), n_jobs=2)
    neighbors.fit(neighbor_features(prefix[training], condition[training]))
    nearest = neighbors.kneighbors(neighbor_features(prefix[testing], condition[testing]), return_distance=False)
    forecasts["training_analog"] = target[training][nearest]

    for label, samples in forecasts.items():
        model_rows, horizon_rows = score_model(label, samples, target[testing], norm, data["split"][testing], data["seed"][testing])
        metrics.extend(model_rows)
        horizons.extend(horizon_rows)
        for row in model_rows:
            if row["seed"] == "all":
                print(row, flush=True)
    write_csv(output / "metrics.csv", metrics)
    write_csv(output / "by_horizon.csv", horizons)
    write_csv(output / "training.csv", log)
    np.savez_compressed(output / "heldout_predictions.npz", **{name: norm.inverse(samples) for name, samples in forecasts.items()},
                        truth=data["target"][testing], prefix=data["prefix"][testing],
                        seed=data["seed"][testing], history=data["history"][testing], split=data["split"][testing],
                        enrichment=data["enrichment"][testing])
    config = {"window_sha256": sha256(file.read_bytes()).hexdigest(),
              "training_histories": len(training), "validation_histories": int(validation.sum()),
              "holdout_histories": int(testing.sum()), "initializations": INITIALIZATIONS, "epochs": EPOCHS,
              "draws_per_neural_seed": DRAWS_PER_SEED, "adversarial_weights": TRAIN_WEIGHTS,
              "normalizer": asdict(norm), "torch_version": str(torch.__version__),
              "features": ["x_cm", "y_cm", "z_cm", "log10_energy_eV", "ux", "uy", "uz"],
              "holdout_draw_channels": ["x_cm", "y_cm", "z_cm", "log10_energy_eV"]}
    (output / "evaluation_config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
