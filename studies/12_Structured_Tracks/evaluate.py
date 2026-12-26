"""Evaluate every model against OpenMC on one set of unseen pin cells.

forecast  fair energy score of the next three records, overall and by number of collisions, and flight-line validity
physics   one-collision outcome distributions and collision rates on held-out flights
tally     flux per source neutron from complete histories (kernels only)
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp
import torch

import sequence
from datasets import HERE, HORIZON, flights, geometry, runs, windows
from kernel import MATERIALS, Learned, NoCollisions, Resampler, forecast
from pin import REGIONS
from tally import rollout

DRAWS = 40
SEEDS = (11, 12, 13)
KERNELS = ("resampler", "resampler by enrichment", "structured")
NETS = (1, 2)
GROUP_NAMES = ("thermal", "epithermal", "fast")


def kernels(name):
    if name == "structured":
        return [Learned.load(HERE / "results" / f"kernel_{s}.pt") for s in SEEDS]
    if name == "resampler":
        return [Resampler(flights("train"))]
    if name == "resampler by enrichment":
        return [Resampler(flights("train"), enrichment_edges=(2.75, 3.5, 4.25))]
    return [NoCollisions()]


def nets(kind):
    out = []
    for s in NETS:
        net = sequence.KINDS[kind]()
        net.load_state_dict(torch.load(HERE / "results" / f"{kind}_{s}.pt", weights_only=False)["state"])
        out.append(net.eval())
    return out


def kernel_draws(models, w, rng):
    x = w["prefix"][:, -1]
    u = x[:, 4:] / np.linalg.norm(x[:, 4:], axis=1, keepdims=True)
    share = np.full(len(models), DRAWS // len(models))
    share[:DRAWS % len(models)] += 1
    return np.concatenate([forecast(k, x[:, :3], u, x[:, 3], geometry(w), int(n), HORIZON, rng)
                           for k, n in zip(models, share)], 1)


def fair_es(draws, w):
    """Finite-ensemble-unbiased energy score on (x, y, z, log10E, alive), z relative to the last record."""
    z0 = w["prefix"][:, -1, 2]
    d, y = draws.copy(), w["target"].copy()
    d[..., 2] -= z0[:, None, None]
    y[..., 2] -= z0[:, None]
    d = torch.tensor((d / sequence.SCALE).reshape(len(y), draws.shape[1], -1))
    y = torch.tensor((y / sequence.SCALE).reshape(len(y), 1, -1))
    m = d.shape[1]
    out = []
    for i in range(0, len(y), 500):
        a = d[i:i + 500]
        out.append(torch.cdist(a, y[i:i + 500]).mean((1, 2)) - torch.cdist(a, a).sum((1, 2)) / (2 * m * (m - 1)))
    return torch.cat(out).numpy() / np.sqrt(y.shape[-1])


def collisions_in(w):
    e = np.concatenate([w["prefix"][:, -1:, 3], w["target"][..., 3]], 1)
    alive = np.concatenate([np.ones((len(e), 1)), w["target"][..., 4]], 1)
    changed = (np.abs(np.diff(e, axis=1)) > 1e-12) & (alive[:, :-1] > 0)
    ended = (alive[:, :-1] > 0) & (alive[:, 1:] == 0)
    return (changed | ended).sum(1)


def on_line(draws, w):
    x = w["prefix"][:, -1]
    step = draws[:, :, 0, :3] - x[:, None, :3]
    u = x[:, None, 4:]
    off = np.linalg.norm(step - (step * u).sum(2, keepdims=True) * u, axis=2)
    return float(((off < 1e-3) & ((step * u).sum(2) >= 0)).mean())


def forecasts(set_name):
    w = windows(set_name, 1, 3)
    with np.load(HERE / "work" / f"oracle_{set_name}.npz") as f:
        index, oracle = f["index"], f["draws"]
    w = {k: v[index] for k, v in w.items()}
    rng = np.random.default_rng(100)
    draws = {"openmc restart": oracle}
    draws["persistence"] = np.repeat(np.c_[w["prefix"][:, -1, :4], np.ones(len(index))][:, None, None], DRAWS, 1).repeat(HORIZON, 2)
    for name in ("ray trace", *KERNELS):
        draws[name] = kernel_draws(kernels(name), w, rng)
    for kind in sequence.KINDS:
        draws[kind] = sequence.sample(nets(kind), w, kind, DRAWS)
    n_col, cases = collisions_in(w), w["case"]
    rows = {}
    for name, d in draws.items():
        e = fair_es(d, w)
        rows[name] = {"energy_score": float(e.mean()),
                      "by_case": [float(e[cases == c].mean()) for c in np.unique(cases)],
                      "by_collisions": {str(k): float(e[n_col == k].mean()) for k in range(4) if (n_col == k).any()},
                      "first_step_on_flight_line": on_line(d, w)}
        print("forecast", name, round(rows[name]["energy_score"], 5), flush=True)
    return {"origins": len(index), "windows_by_collisions": np.bincount(n_col, minlength=4).tolist(), "models": rows}


def physics(set_name):
    f = flights(set_name)
    group = np.digitize(10 ** f["loge"], [0.625, 1e5])
    rng = np.random.default_rng(200)
    out = {}
    for name in KERNELS:
        models = kernels(name)
        rows = {}
        for m in MATERIALS:
            for g in range(3):
                i = np.flatnonzero((f["region"] == m) & (group == g))
                hit = i[f["event"][i] > 0]          # every collision, including terminating ones
                if len(hit) < 500:
                    continue
                hit = rng.choice(hit, min(len(hit), 20000), replace=False)
                part = rng.integers(len(models), size=len(i))
                expected = sum((models[k].sigma(np.full((part == k).sum(), m), f["loge"][i[part == k]],
                                                 f["enrichment"][i[part == k]]) * f["length"][i[part == k]]).sum()
                               for k in range(len(models)))
                mine = rng.integers(len(models), size=len(hit))
                de, mu = np.empty(len(hit)), np.empty(len(hit))
                for k in range(len(models)):
                    j = mine == k
                    end, new, cos = models[k].collide(np.full(j.sum(), m), f["loge"][hit[j]], f["enrichment"][hit[j]], rng)
                    de[j], mu[j] = new - f["loge"][hit[j]], cos
                    de[j] = np.where(end, np.nan, de[j])
                alive = ~np.isnan(de)
                ended = float(1 - alive.mean())
                de, mu = de[alive], mu[alive]
                survived = hit[f["event"][hit] == 1]        # compare outcomes among survivors on both sides
                real, real_mu = f["loge_out"][survived] - f["loge"][survived], f["mu"][survived]
                half = rng.permutation(len(real))
                a, b = half[::2], half[1::2]
                rows[f"{REGIONS[m]} {GROUP_NAMES[g]}"] = {
                    "collisions": int(len(hit)),
                    "rate_ratio": float(expected / (f["event"][i] > 0).sum()),
                    "ks_energy": float(ks_2samp(de, real).statistic),
                    "ks_angle": float(ks_2samp(mu, real_mu).statistic),
                    "ks_energy_noise_level": float(ks_2samp(real[a], real[b]).statistic),
                    "end_fraction_model": ended,
                    "end_fraction_openmc": float((f["event"][i] == 2).sum() / max((f["event"][i] > 0).sum(), 1))}
        out[name] = rows
        print("physics", name, "done", flush=True)
    return out


def one_rollout(job):
    torch.set_num_threads(1)
    set_name, name, c, count = job
    rng = np.random.default_rng(300 + c)
    models = kernels(name)
    parts = [rollout(k, runs(set_name)[c], count // len(models), rng) for k in models]
    mean = np.mean([p[0] for p in parts], 0)
    se = np.sqrt(np.sum([p[1]**2 for p in parts], 0)) / len(parts)
    return name, c, mean, se


def tallies(set_name, count):
    with np.load(HERE / "work" / f"tally_{set_name}.npz") as f:
        ref, ref_se = f["mean"], f["se"]
    jobs = [(set_name, name, c, count) for name in KERNELS for c in range(len(ref))]
    with Pool(6) as pool:
        results = pool.map(one_rollout, jobs, chunksize=1)
    out = {"openmc": {"flux": ref.tolist(), "se": ref_se.tolist()}}
    for name in KERNELS:
        mine = [r for r in results if r[0] == name]
        flux = np.array([r[2] for r in sorted(mine, key=lambda r: r[1])])
        se = np.array([r[3] for r in sorted(mine, key=lambda r: r[1])])
        err = 100 * (flux / ref - 1)
        out[name] = {"flux": flux.tolist(), "se": se.tolist(), "percent_error": err.tolist(),
                     "mean_absolute_percent_error": float(np.abs(err).mean()), "worst_percent_error": float(np.abs(err).max())}
        print("tally", name, "MAPE", round(out[name]["mean_absolute_percent_error"], 2), "worst",
              round(out[name]["worst_percent_error"], 2), flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--set", required=True)
    p.add_argument("--histories", type=int, default=30000, help="rollout histories per case and kernel")
    a = p.parse_args()
    torch.set_num_threads(3)
    out = {"set": a.set, "forecast": forecasts(a.set), "physics": physics(a.set), "tally": tallies(a.set, a.histories)}
    (HERE / "results" / f"evaluation_{a.set}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
