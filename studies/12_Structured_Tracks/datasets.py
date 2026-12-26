"""Load flights (for kernel fitting) and forecast windows from the generated tracks."""
import json
from pathlib import Path

import numpy as np

from pin import radii, region

HERE = Path(__file__).resolve().parent
ROOT = HERE / "data"
PREFIX, HORIZON = 5, 3


def runs(name):
    return json.loads((ROOT / f"{name}.json").read_text())["runs"]


def tracks(run):
    with np.load(ROOT / run["case"] / "tracks.npz") as f:
        return {k: f[k] for k in f.files}


def flights(name):
    """One row per flight: where and at what energy it began, how far it went and how it ended."""
    parts = []
    for r in runs(name):
        t = tracks(r)
        i = np.flatnonzero(t["event"] >= 0)
        rad = np.repeat(radii(r["fuel_radius"])[None], len(i), 0)
        loge = np.log10(t["e"])
        parts.append({"region": region(t["x"][i], t["u"][i], rad, 1e-8), "loge": loge[i], "loge_out": loge[i + 1],
                      "length": np.linalg.norm(t["x"][i + 1] - t["x"][i], axis=1),
                      "mu": np.clip((t["u"][i] * t["u"][i + 1]).sum(1), -1, 1), "event": t["event"][i],
                      "enrichment": np.full(len(i), r["enrichment"])})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def windows(name, per_history, seed=0):
    """Random forecast origins with at least PREFIX records so far. Termination is a valid outcome."""
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("prefix", "target", "case", "enrichment", "pitch", "fuel_radius", "history", "event")}
    for c, r in enumerate(runs(name)):
        t = tracks(r)
        state = np.c_[t["x"], np.log10(t["e"]), t["u"]]
        a, b = t["start"][:-1], t["start"][1:]
        for h in np.flatnonzero(b - a >= PREFIX + 1):
            origins = np.arange(a[h] + PREFIX - 1, b[h] - 1)       # last observed record, never the terminal one
            for o in rng.choice(origins, min(per_history, len(origins)), replace=False):
                j = np.minimum(np.arange(o + 1, o + 1 + HORIZON), b[h] - 1)
                out["prefix"].append(state[o - PREFIX + 1:o + 1])
                out["target"].append(np.c_[state[j, :4], j < b[h] - 1])
                out["event"].append(t["event"][o])
                out["history"].append(h)
                out["case"].append(c)
                for k in ("enrichment", "pitch", "fuel_radius"):
                    out[k].append(r[k])
    return {k: np.array(v) for k, v in out.items()}


def geometry(w):
    return {"rad": radii(w["fuel_radius"]), "half": w["pitch"] / 2, "enrichment": np.asarray(w["enrichment"], float)}
