"""Shared pieces. Study 12 (models, geometry, track generation) is imported and never modified."""
import json
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "12_Structured_Tracks"
sys.path.insert(0, str(STUDY))
import datasets  # noqa: E402
from kernel import MATERIALS, Learned, Resampler, advance  # noqa: E402
from pin import radii  # noqa: E402

GROUPS = np.array([1e-5, 0.625, 1e5, 2e7])
FINE = np.logspace(-5, np.log10(2e7), 201)
FISSILE = ("U234", "U235", "U238")
HISTORIES = 200_000
CHUNK = 25_000                       # histories in flight at once; keeps memory small on an 8 GB machine
MODELS = ("network", "plain table", "step table", "interpolated table")
STEP_EDGES = (2.75, 3.5, 4.25)


def training_flights():
    """datasets.flights('train') filled into arrays allocated once, to stay within memory."""
    from pin import region
    rr = datasets.runs("train")
    size = sum(r["records"] for r in rr)
    f = {k: np.empty(size, np.int8 if k in ("region", "event") else float)
         for k in ("region", "loge", "loge_out", "length", "mu", "enrichment", "event")}
    n = 0
    for r in rr:
        t = datasets.tracks(r)
        i = np.flatnonzero(t["event"] >= 0)
        s = slice(n, n + len(i))
        rad = np.repeat(radii(r["fuel_radius"])[None], len(i), 0)
        loge = np.log10(t["e"])
        f["region"][s] = region(t["x"][i], t["u"][i], rad, 1e-8)
        f["loge"][s], f["loge_out"][s] = loge[i], loge[i + 1]
        f["length"][s] = np.linalg.norm(t["x"][i + 1] - t["x"][i], axis=1)
        f["mu"][s] = np.clip((t["u"][i] * t["u"][i + 1]).sum(1), -1, 1)
        f["event"][s], f["enrichment"][s] = t["event"][i], r["enrichment"]
        n += len(i)
    return {k: v[:n] for k, v in f.items()}


def kernels(name):
    """The four models, all built from the same 24 training runs. Nothing here is fitted to test cells."""
    if name == "network":
        return [Learned.load(STUDY / "results" / f"kernel_{s}.pt") for s in (11, 12, 13)]
    from tables import InterpTable
    f = training_flights()
    if name == "plain table":
        return [Resampler(f)]
    if name == "step table":
        return [Resampler(f, enrichment_edges=STEP_EDGES)]
    return [InterpTable(f)]


def births(run_dir, case):
    with np.load(run_dir / case["case"] / "tracks.npz") as t:
        i = t["start"][:-1]
        return t["x"][i], t["u"][i], np.log10(t["e"][i])


def rollout(kernel, source, case, count, rng, max_steps=20000):
    """Per source neutron: track length and absorptions (3 materials x 3 groups) and the fine fuel spectrum."""
    flux, absorb, spectrum = np.zeros((3, 3)), np.zeros((3, 3)), np.zeros(len(FINE) - 1)
    bx, bu, be = source
    done = 0
    while done < count:
        n = min(CHUNK, count - done)
        pick = rng.integers(len(bx), size=n)
        x, u, loge = bx[pick].copy(), bu[pick].copy(), be[pick].copy()
        rad = np.repeat(radii(case["fuel_radius"])[None], n, 0)
        half, enr = np.full(n, case["pitch"] / 2), np.full(n, case["enrichment"])
        who = np.arange(n)
        for _ in range(max_steps):
            if not len(who):
                break
            g = {"rad": rad[who], "half": half[who], "enrichment": enr[who]}
            y, v, e, event, reg, d = advance(kernel, x[who], u[who], loge[who], g, rng)
            energy = 10 ** loge[who]
            group = np.clip(np.searchsorted(GROUPS, energy) - 1, 0, 2)
            for row, m in enumerate(MATERIALS):
                i = reg == m
                np.add.at(flux[row], group[i], d[i])
                np.add.at(absorb[row], group[i][event[i] == 2], 1)
            fuel = reg == 0
            k = np.clip(np.searchsorted(FINE, energy[fuel]) - 1, 0, len(spectrum) - 1)
            np.add.at(spectrum, k, d[fuel])
            x[who], u[who], loge[who] = y, v, e
            who = who[event != 2]
        else:
            raise ValueError(f"{len(who)} histories did not terminate.")
        done += n
    return flux / count, absorb / count, spectrum / count


def model_tallies(models, run_dir, case, count, seed):
    """Average over a model's training seeds, histories split equally."""
    source = births(run_dir, case)
    rng = np.random.default_rng(seed)
    parts = [rollout(k, source, case, count // len(models), rng) for k in models]
    return [np.mean([p[i] for p in parts], 0) for i in range(3)]


def reference(run_dir, case, library, openmc_exe, work):
    """OpenMC fixed source from the same birth states, one thread."""
    import shutil
    import subprocess
    import openmc
    from transport import build
    folder = work / case["case"]
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    x, u, loge = births(run_dir, case)
    openmc.write_source_file([openmc.SourceParticle(r=tuple(a), u=tuple(b), E=float(10 ** e))
                              for a, b, e in zip(x, u, loge)], folder / "source.h5")
    model, cells = build({**case, "seed": case["seed"] + 901}, library)
    s = model.settings
    s.run_mode, s.batches, s.inactive, s.particles = "fixed source", 20, 0, HISTORIES // 20
    s.create_fission_neutrons = False
    s.source = openmc.FileSource(folder / "source.h5")
    s.output = {"tallies": False, "summary": False}
    three = openmc.Tally(name="three")
    three.filters = [openmc.CellFilter([cells[m] for m in MATERIALS]), openmc.EnergyFilter(GROUPS)]
    three.scores = ["flux", "absorption"]
    fine = openmc.Tally(name="spectrum")
    fine.filters = [openmc.CellFilter([cells[0]]), openmc.EnergyFilter(FINE)]
    fine.scores = ["flux"]
    fission = openmc.Tally(name="fission")
    fission.filters = [openmc.CellFilter([cells[0]]), openmc.EnergyFilter(FINE)]
    fission.nuclides = list(FISSILE)
    fission.scores = ["fission"]
    model.tallies = openmc.Tallies([three, fine, fission])
    model.export_to_model_xml(folder / "model.xml")
    with (folder / "openmc.log").open("w") as log:
        subprocess.run([openmc_exe, "-s", "1"], cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
    with openmc.StatePoint(folder / "statepoint.20.h5", autolink=False) as state:
        t = state.get_tally(name="three")
        mean, se = t.mean.reshape(3, 3, 2), t.std_dev.reshape(3, 3, 2)
        out = {"flux": mean[:, :, 0], "flux_se": se[:, :, 0], "absorb": mean[:, :, 1], "absorb_se": se[:, :, 1],
               "spectrum": state.get_tally(name="spectrum").mean.reshape(-1),
               "fission": state.get_tally(name="fission").mean.reshape(len(FINE) - 1, len(FISSILE))}
    fuel = cells[0].fill.get_nuclide_atom_densities()
    out["density"] = np.array([fuel.get(n, 0.0) for n in FISSILE])
    shutil.rmtree(folder)
    return out


def cross_sections_from(refs):
    """Group fission cross sections per atom, pooled over reference runs (never the cells being scored)."""
    rate = sum(r["fission"] for r in refs)
    exposure = sum(r["spectrum"][:, None] * r["density"][None] for r in refs)
    return np.divide(rate, exposure, out=np.zeros_like(rate), where=exposure > 0)


def fission_rate(spectrum, sigma, density):
    return float((spectrum[:, None] * sigma * density[None]).sum())
