"""Generate possible three-state continuations from a five-state observed prefix."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from prepare_tracks import BOUNDS_CM, PREFIX
from trajectory_models import Generator, LATENT, Normalizer, draw_forecasts

HERE = Path(__file__).resolve().parent
FIELDS = ("x_cm", "y_cm", "z_cm", "energy_eV", "ux", "uy", "uz")


def load_prefix(path):
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or not set(FIELDS).issubset(reader.fieldnames):
            raise ValueError("Prefix columns must include " + ", ".join(FIELDS))
        records = list(reader)
    if len(records) != PREFIX:
        raise ValueError(f"A prefix requires exactly {PREFIX} observed states.")
    prefix = np.asarray([[float(row[key]) for key in FIELDS] for row in records], dtype=np.float64)
    if (not np.all(np.isfinite(prefix)) or np.any(prefix[:, 3] <= 0) or
            np.any(abs(prefix[:, :3]) > BOUNDS_CM + 1e-6) or
            not np.allclose(np.linalg.norm(prefix[:, 4:], axis=1), 1.0, rtol=0, atol=1e-5)):
        raise ValueError("Prefix contains invalid energies, positions or direction cosines.")
    prefix[:, 3] = np.log10(prefix[:, 3])
    return prefix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", required=True, type=Path)
    parser.add_argument("--enrichment", required=True, type=float, help="U-235 weight percent")
    parser.add_argument("--run", type=Path, default=HERE / "results" / "trajectory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("lstm_gan", "lstm_control"), default="lstm_gan")
    parser.add_argument("--seed", type=int, default=58394)
    args = parser.parse_args()
    if not np.isfinite(args.enrichment) or not 1.85 <= args.enrichment <= 4.95:
        parser.error("Enrichment must be within the evaluated pin-cell domain of 1.85–4.95 wt%.")
    if args.output.exists():
        parser.error("Output already exists. Choose a new output path.")
    torch.set_num_threads(2)
    state = torch.load(args.run / "inference_config.pt", map_location="cpu", weights_only=True)
    norm = Normalizer(**state["normalizer"])
    prefix = torch.tensor(norm.position_energy(load_prefix(args.prefix))[None, ...])
    enrichment = torch.tensor(norm.condition(np.array([args.enrichment])))
    noise = torch.randn(1, state["draws_per_model_seed"], LATENT, generator=torch.Generator().manual_seed(args.seed))
    draws = []
    with torch.inference_mode():
        for seed in state["model_seeds"]:
            checkpoint = torch.load(args.run / f"{args.model}_{seed}.pt", map_location="cpu", weights_only=True)
            model = Generator().eval()
            model.load_state_dict(checkpoint["generator"])
            draws.append(draw_forecasts(model, prefix, enrichment, noise).numpy()[0])
    values = norm.inverse(np.concatenate(draws, axis=0))
    if not np.isfinite(values).all():
        raise ValueError("Model produced non-finite output.")
    energy = np.power(10.0, values[..., 3].astype(np.float64))
    if not np.all(np.isfinite(energy) & (energy > 0)):
        raise ValueError("Model produced invalid neutron energy.")
    with args.output.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("draw", "future_state", "x_cm", "y_cm", "z_cm", "energy_eV"))
        for draw, samples in enumerate(values, 1):
            for step, position in enumerate(samples, 1):
                writer.writerow((draw, step, *position[:3], energy[draw - 1, step - 1]))
    print(f"Wrote {values.shape[0]} continuations to {args.output}.")


if __name__ == "__main__":
    main()
