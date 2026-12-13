"""Evaluate whether use of a history beats a one-state neural baseline."""
import numpy as np
import torch
from trajectory_models import LastStateMLP, Normalizer
from train_trajectory import (
    HERE, INITIALIZATIONS, MAX_TRAIN_PER_RUN, assert_splits, forecast, score_model, tensor, train, write_csv,
)


def main():
    torch.set_num_threads(2)
    output = HERE / "results" / "trajectory_last_state"
    output.mkdir(parents=True, exist_ok=True)
    with np.load(HERE / "data/transport/track_windows.npz", allow_pickle=False) as file:
        data = dict(file)
    assert_splits(data)
    train_indices = np.flatnonzero(data["split"] == "train")
    rng = np.random.default_rng(6400)
    sampled = []
    for seed in sorted(set(data["seed"][train_indices])):
        indices = train_indices[data["seed"][train_indices] == seed]
        sampled.extend(rng.choice(indices, min(MAX_TRAIN_PER_RUN, len(indices)), replace=False))
    training = np.sort(sampled)
    validation = data["split"] == "validation"
    testing = np.isin(data["split"], ("test", "edge"))
    norm = Normalizer.fit(data["prefix"][training], data["target"][training], data["enrichment"][training])
    x, y, c = map(tensor, (norm.position_energy(data["prefix"]), norm.position_energy(data["target"]),
                           norm.condition(data["enrichment"])))
    models, training_log = [], []
    for seed in INITIALIZATIONS:
        best, logs = train(x[training], y[training], c[training], (x[validation], y[validation], c[validation]),
                           seed, 0.0, LastStateMLP)
        checkpoint = output / f"last_state_mlp_{seed}.pt"
        torch.save({"epoch": best[1], "generator": best[2]}, checkpoint)
        restored = LastStateMLP().eval()
        restored.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["generator"])
        models.append(restored)
        training_log.extend({"model": "last_state_mlp", "seed": seed, "selected_epoch": best[1], **row} for row in logs)
    predictions = forecast(models, x[testing], c[testing])
    rows, horizon = score_model("last_state_mlp", predictions, y[testing].numpy(), norm,
                                data["split"][testing], data["seed"][testing])
    write_csv(output / "metrics.csv", rows)
    write_csv(output / "by_horizon.csv", horizon)
    write_csv(output / "training.csv", training_log)
    np.savez_compressed(output / "heldout_predictions.npz", last_state_mlp=norm.inverse(predictions),
                        truth=data["target"][testing], seed=data["seed"][testing], history=data["history"][testing],
                        split=data["split"][testing])
    for row in rows:
        if row["seed"] == "all":
            print(row, flush=True)


if __name__ == "__main__":
    main()
