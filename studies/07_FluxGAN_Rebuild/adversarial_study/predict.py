"""Generate from the validation-selected GAN or its matched LSTM control."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from fit import RESULTS, bounds_and_scale, digest, forecast, init_generator, tensor
from predict_trajectory import load_prefix
from trajectory_models import Normalizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--enrichment", required=True, type=float, help="U-235 weight percent")
    parser.add_argument("--arm", choices=("gan", "control"), default="gan")
    parser.add_argument("--calibrated", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1.92 <= args.enrichment <= 4.99:
        parser.error("Use a finite enrichment in the follow-up benchmark range of 1.92–4.99 wt%.")
    if args.output.exists():
        parser.error("Output already exists. Choose a new path.")
    torch.set_num_threads(2)
    lock = json.loads((RESULTS / "model_lock.json").read_text())
    name = lock["selected_gan"] if args.arm == "gan" else lock["baseline"]
    state = lock["arms"][name]
    models = []
    for filename, sha in state["checkpoints"].items():
        path = RESULTS / "checkpoints" / filename
        if digest(path) != sha:
            raise ValueError(f"Checksum mismatch for {filename}.")
        models.append(init_generator(path))
    norm = Normalizer(**lock["normalizer"])
    x = tensor(norm.position_energy(load_prefix(args.prefix)[None, ...]))
    c = tensor(norm.condition(np.array([args.enrichment])))
    samples = forecast(models, x, c)
    if args.calibrated:
        samples = bounds_and_scale(samples, state["calibration_scales"])
    raw = norm.inverse(samples[0])
    energy = np.power(10.0, raw[..., 3].astype(np.float64))
    if not np.isfinite(energy).all() or not np.all(energy > 0):
        raise ValueError("Generated an invalid neutron energy.")
    with args.output.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("draw", "future_state", "x_cm", "y_cm", "z_cm", "energy_eV"))
        for d, trajectory in enumerate(raw):
            for t, step in enumerate(trajectory):
                writer.writerow((d + 1, t + 1, *step[:3], energy[d, t]))
    print(f"{name}: wrote {len(raw)} continuations to {args.output}.")


if __name__ == "__main__":
    main()
