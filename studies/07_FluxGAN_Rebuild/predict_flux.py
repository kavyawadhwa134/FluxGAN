"""Predict the volume-normalized fresh-pin flux with the rebuilt scalar cGAN."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "01_Pin_Cell_Validation"))
from evaluate import DRAWS, NEURAL_SEEDS, predict_neural  # noqa: E402


def flux_predictions(enrichment, directory, model_name="cgan"):
    outputs = []
    metadata = None
    noise = torch.randn(len(enrichment), DRAWS, 4, generator=torch.Generator().manual_seed(157))
    for seed in NEURAL_SEEDS:
        state = torch.load(directory / f"{model_name}_{seed}.pt", map_location="cpu", weights_only=True)
        scale = [state[key] for key in ("x_center", "x_scale", "y_center", "y_scale")]
        if metadata is None:
            metadata = scale
        elif scale != metadata:
            raise ValueError("Scalar checkpoints have inconsistent normalization.")
        xc, xs, _, _ = scale
        x = torch.tensor(((enrichment - xc) / xs).reshape(-1, 1), dtype=torch.float32)
        model = nn.Sequential(nn.Linear(5, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1)).eval()
        model.load_state_dict(state["generator"])
        outputs.append(predict_neural(model, x, noise))
    yc, ys = (np.float64(value) for value in metadata[2:])
    draws = np.concatenate(outputs, axis=1) * ys + yc
    # Match the order of the averaging used by the held-out evaluation.
    mean = np.mean([samples.mean(axis=1) for samples in outputs], axis=0) * ys + yc
    if not np.isfinite(draws).all() or not np.all(draws > 0):
        raise ValueError("The scalar checkpoint generated an invalid flux.")
    return mean, draws


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enrichment", type=float, nargs="+", required=True, help="U-235 weight percent")
    parser.add_argument("--results", type=Path, default=HERE / "results" / "flux")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    x = np.array(args.enrichment)
    if not np.isfinite(x).all() or not np.all((1.85 <= x) & (x <= 4.95)):
        parser.error("Use enrichments in the benchmark range of 1.85–4.95 wt%.")
    if args.output.exists():
        parser.error("Output already exists. Choose a new file.")
    means, draws = flux_predictions(x, args.results)
    with args.output.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("enrichment_wt_pct", "flux_per_source_cm2", "generator_draw_sd_unvalidated"))
        writer.writerows(zip(x, means, draws.std(axis=1), strict=True))
    print(f"Wrote {len(x)} scalar flux predictions to {args.output}.")


if __name__ == "__main__":
    main()
