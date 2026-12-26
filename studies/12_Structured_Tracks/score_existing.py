"""Score structured kernels on the original FluxGAN holdouts, with the original metric (energy score, 32 draws).

The target there is conditional on three further nonterminal records, so draws that terminate are discarded.
Geometry: the original pin, reflective in z, positions stored in single precision.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from fit_kernel import fit
from kernel import Learned, NoCollisions, Resampler, forecast
from pin import next_surface, radii, region

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "07_FluxGAN_Rebuild"
sys.path.append(str(OLD))
from trajectory_models import Normalizer, ensemble_energy_score  # noqa: E402

BOX = np.array([.63, .63, .5])


def load(p):
    with np.load(p, allow_pickle=False) as f:
        return dict(f)


def old_flights(d, idx):
    """The same 57,600 training transitions the published LSTM saw."""
    p = d["prefix"][idx].astype(float)
    a, b = p[:, :-1].reshape(-1, 7), p[:, 1:].reshape(-1, 7)
    n = len(a)
    x = np.clip(a[:, :3], -BOX, BOX)
    u = a[:, 4:] / np.linalg.norm(a[:, 4:], axis=1, keepdims=True)
    rad = np.repeat(radii(.39)[None], n, 0)
    reach, _ = next_surface(x, u, rad, .63, 1e-5, .5)
    length = np.linalg.norm(b[:, :3] - a[:, :3], axis=1)
    hit = (np.abs(b[:, 3] - a[:, 3]) > 1e-6) | (np.abs(length - reach) > 1e-3)
    reg = region(x, u, rad, 1e-5)
    return {"region": reg, "loge": a[:, 3], "loge_out": b[:, 3], "length": length,
            "mu": np.clip((a[:, 4:] * b[:, 4:]).sum(1), -1, 1), "event": hit.astype(int),
            "enrichment": np.repeat(d["enrichment"][idx], p.shape[1] - 1)}


def conditional_draws(kernel, d, rng, keep=32, rounds=200):
    x = d["prefix"][:, -1].astype(float)
    n = len(x)
    pos = np.clip(x[:, :3], -BOX, BOX)
    u = x[:, 4:] / np.linalg.norm(x[:, 4:], axis=1, keepdims=True)
    geo = {"rad": np.repeat(radii(.39)[None], n, 0), "half": np.full(n, .63), "enrichment": d["enrichment"]}
    out = np.empty((n, keep, 3, 4))
    have = np.zeros(n, int)
    for _ in range(rounds):
        todo = np.flatnonzero(have < keep)
        if not len(todo):
            break
        s = forecast(kernel, pos[todo], u[todo], x[todo, 3], {k: v[todo] for k, v in geo.items()}, keep, 3, rng,
                     eps=1e-5, half_z=.5)
        for j, i in enumerate(todo):
            good = s[j, s[j, :, -1, 4] > 0][:keep - have[i], :, :4]
            out[i, have[i]:have[i] + len(good)] = good
            have[i] += len(good)
    if np.any(have < keep):
        raise ValueError("Too few surviving draws.")
    return out


def main():
    torch.set_num_threads(3)
    D = load(OLD / "data/transport/track_windows.npz")
    F = load(OLD / "adversarial_study/data/track_windows.npz")
    pick = np.random.default_rng(6400)                     # the published training subset
    tr = np.flatnonzero(D["split"] == "train")
    train = np.sort(np.concatenate([pick.choice(tr[D["seed"][tr] == s], min(900, (D["seed"][tr] == s).sum()),
                                                replace=False) for s in sorted(set(D["seed"][tr]))]))
    norm = Normalizer.fit(D["prefix"][train], D["target"][train], D["enrichment"][train])
    flights = old_flights(D, train)
    same_data, _ = fit(flights, old_flights(D, np.flatnonzero(D["split"] == "validation")), 11, 40, 512)
    models = {"ray trace, nothing fitted": [NoCollisions()],
              "resampled collisions, same 14,400 windows": [Resampler(flights)],
              "structured network, same 14,400 windows": [same_data],
              "structured network, new varied-geometry data": [Learned.load(HERE / f"results/kernel_{s}.pt")
                                                              for s in (11, 12, 13)]}

    def score(draws, d):
        q = torch.tensor(norm.position_energy(draws.astype(np.float32)))
        y = torch.tensor(norm.position_energy(d["target"]))
        return np.concatenate([ensemble_energy_score(q[i:i + 256], y[i:i + 256]).numpy() for i in range(0, len(y), 256)])

    rows = []
    for name, data, sel in (("original interior", D, D["split"] == "test"),
                            ("follow-up interior", F, F["split"] == "test")):
        d = {k: v[sel] for k, v in data.items()}
        persistence = np.repeat(d["prefix"][:, -1, None, None, :4], 32, 1).repeat(3, 2)
        rows.append((name, "persistence", float(score(persistence, d).mean())))
        for label, kernels in models.items():
            rng = np.random.default_rng(20)
            keep = 32
            parts = [conditional_draws(k, d, rng, keep) for k in kernels]
            mix = parts[0] if len(parts) == 1 else np.stack(parts, 2).reshape(len(d["seed"]), -1, 3, 4)[:, :keep]
            e = score(mix, d)
            rows.append((name, label, float(e.mean())))
            print(rows[-1], flush=True)
    (HERE / "results" / "existing_holdout.json").write_text(json.dumps(
        {"published": {"original interior": {"LSTM": .1784, "LSTM-GAN": .1798},
                       "follow-up interior": {"LSTM": .176974, "LSTM-GAN": .176977}},
         "rows": [{"holdout": a, "model": b, "energy_score": c} for a, b, c in rows]}, indent=1))
    for r in rows:
        print(f"{r[0]:20s} {r[1]:48s} {r[2]:.4f}")


if __name__ == "__main__":
    main()
