"""Restart OpenMC from forecast origins: the reference conditional distribution for each window."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import warnings

import h5py
import numpy as np
import openmc

from datasets import HERE, HORIZON, runs, windows
from transport import build, unpack

DRAWS = 40
SAMPLED = 72          # OpenMC draws file sources at random, so over-sample and keep the first DRAWS


def one(job):
    case, c, idx, state, lib, exe = job
    folder = HERE / "work" / "oracle" / case["case"]
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    x, loge, u = state[:, :3], state[:, 3], state[:, 4:]
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    half = case["pitch"] / 2
    start = x + 1e-8 * u                                   # leave the surface the record sits on
    start[:, :2] = np.clip(start[:, :2], -half + 1e-9, half - 1e-9)
    energy = 10 ** loge
    particles = [openmc.SourceParticle(r=tuple(a), u=tuple(b), E=float(e))
                 for a, b, e in zip(start, u, energy)]
    openmc.write_source_file(particles, folder / "source.h5")
    model, _ = build({**case, "seed": case["seed"] + 555}, lib)
    s = model.settings
    s.run_mode, s.batches, s.inactive, s.particles = "fixed source", 1, 0, len(particles) * SAMPLED
    s.create_fission_neutrons = False
    s.max_tracks = s.particles
    s.source = openmc.FileSource(folder / "source.h5")
    model.export_to_model_xml(folder / "model.xml")
    with (folder / "openmc.log").open("w") as log:
        subprocess.run([exe, "-t", "-s", "1"], cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
    key = {tuple(np.round(r, 7)): i for i, r in enumerate(np.c_[start, u])}
    if len(key) != len(start):
        raise ValueError("Two forecast origins coincide.")
    draws = np.zeros((len(state), DRAWS, HORIZON, 5))
    count = np.zeros(len(state), int)
    with h5py.File(folder / "tracks.h5") as f:
        for name in f:
            a = f[name][:int(f[name].attrs["offsets"][1])]
            px, pu, pe = unpack(a[:HORIZON + 1])
            i = key[tuple(np.round(np.r_[px[0], pu[0]], 7))]
            j = np.minimum(np.arange(1, HORIZON + 1), len(px) - 1)
            alive = np.arange(1, HORIZON + 1) < len(a) - 1
            if count[i] < DRAWS:
                draws[i, count[i]] = np.c_[px[j], np.log10(pe[j]), alive]
                count[i] += 1
    shutil.rmtree(folder)
    ok = count == DRAWS
    return idx[ok], draws[ok]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--set", required=True)
    p.add_argument("--cross-sections", type=Path, required=True)
    p.add_argument("--openmc", default="openmc")
    p.add_argument("--states", type=int, default=500, help="forecast origins per case")
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    warnings.filterwarnings("ignore")
    lib = a.cross_sections.resolve(strict=True)
    openmc.config["cross_sections"] = str(lib)
    openmc.data.atomic_mass("U235")  # load the mass table once; lazy loading is not thread safe
    w = windows(a.set, 1, 3)
    rng = np.random.default_rng(41)
    jobs = []
    for c, case in enumerate(runs(a.set)):
        idx = np.sort(rng.choice(np.flatnonzero(w["case"] == c), a.states, replace=False))
        jobs.append((case, c, idx, w["prefix"][idx, -1], lib, a.openmc))
    with ThreadPoolExecutor(a.jobs) as pool:
        out = list(pool.map(one, jobs))
    (HERE / "work").mkdir(exist_ok=True)
    np.savez_compressed(HERE / "work" / f"oracle_{a.set}.npz", index=np.concatenate([o[0] for o in out]),
                        draws=np.concatenate([o[1] for o in out]).astype(np.float64))
    print("saved", sum(len(o[0]) for o in out), "origins x", DRAWS)


if __name__ == "__main__":
    main()
