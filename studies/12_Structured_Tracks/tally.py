"""Flux per source neutron from complete histories: OpenMC reference versus chained kernel steps.

Both start from the same birth states. Bins: fuel/clad/water x thermal/epithermal/fast track length.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import warnings

import numpy as np
import openmc

from datasets import HERE, runs, tracks
from kernel import MATERIALS, advance
from pin import radii
from transport import build

GROUPS = np.array([1e-5, 0.625, 1e5, 2e7])
PARTICLES = 200000


def births(case):
    t = tracks(case)
    i = t["start"][:-1]
    return t["x"][i], t["u"][i], np.log10(t["e"][i])


def reference(job):
    case, lib, exe = job
    folder = HERE / "work" / "tally" / case["case"]
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    x, u, loge = births(case)
    openmc.write_source_file([openmc.SourceParticle(r=tuple(a), u=tuple(b), E=float(10 ** e))
                              for a, b, e in zip(x, u, loge)], folder / "source.h5")
    model, cells = build({**case, "seed": case["seed"] + 901}, lib)
    s = model.settings
    s.run_mode, s.batches, s.inactive, s.particles = "fixed source", 20, 0, PARTICLES // 20
    s.create_fission_neutrons = False
    s.source = openmc.FileSource(folder / "source.h5")
    s.output = {"tallies": False, "summary": False}
    t = openmc.Tally(name="flux")
    t.filters = [openmc.CellFilter([cells[m] for m in MATERIALS]), openmc.EnergyFilter(GROUPS)]
    t.scores = ["flux"]
    model.tallies = openmc.Tallies([t])
    model.export_to_model_xml(folder / "model.xml")
    with (folder / "openmc.log").open("w") as log:
        subprocess.run([exe, "-s", "1"], cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
    with openmc.StatePoint(folder / "statepoint.20.h5", autolink=False) as state:
        got = state.get_tally(name="flux")
        mean, se = got.mean.reshape(3, 3).copy(), got.std_dev.reshape(3, 3).copy()
    shutil.rmtree(folder)
    return mean, se


def rollout(kernel, case, count, rng, max_steps=20000):
    """Track length per source neutron (3 materials x 3 groups), with a standard error over 10 batches."""
    x, u, loge = births(case)
    pick = rng.integers(len(x), size=count)
    x, u, loge = x[pick].copy(), u[pick].copy(), loge[pick].copy()
    geo = {"rad": np.repeat(radii(case["fuel_radius"])[None], count, 0),
           "half": np.full(count, case["pitch"] / 2), "enrichment": np.full(count, case["enrichment"])}
    score = np.zeros((10, 3, 3))
    batch = np.arange(count) % 10
    who = np.arange(count)
    for _ in range(max_steps):
        if not len(who):
            break
        g = {k: v[who] for k, v in geo.items()}
        y, v, e, event, reg, d = advance(kernel, x[who], u[who], loge[who], g, rng)
        group = np.clip(np.searchsorted(GROUPS, 10 ** loge[who]) - 1, 0, 2)
        for row, m in enumerate(MATERIALS):
            i = reg == m
            np.add.at(score, (batch[who[i]], row, group[i]), d[i])
        x[who], u[who], loge[who] = y, v, e
        who = who[event != 2]
    else:
        raise ValueError(f"{len(who)} histories did not terminate.")
    per = score / np.bincount(batch)[:, None, None]
    return per.mean(0), per.std(0, ddof=1) / np.sqrt(10)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--set", required=True)
    p.add_argument("--cross-sections", type=Path, required=True)
    p.add_argument("--openmc", default="openmc")
    a = p.parse_args()
    warnings.filterwarnings("ignore")
    lib = a.cross_sections.resolve(strict=True)
    openmc.config["cross_sections"] = str(lib)
    openmc.data.atomic_mass("U235")  # load the mass table once; lazy loading is not thread safe
    with ThreadPoolExecutor(6) as pool:
        out = list(pool.map(reference, [(c, lib, a.openmc) for c in runs(a.set)]))
    np.savez(HERE / "work" / f"tally_{a.set}.npz", mean=[o[0] for o in out], se=[o[1] for o in out])
    print("relative standard error, median", np.median([o[1] / o[0] for o in out]))


if __name__ == "__main__":
    main()
