"""Generate OpenMC eigenvalue runs with full primary neutron tracks for varied pin cells."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import warnings

import h5py
import numpy as np
import openmc
from scipy.stats import qmc

from pin import next_surface, radii

HERE = Path(__file__).resolve().parent
TRACK_BATCHES = (30, 34, 38, 42, 46, 50, 54, 58)
# (enrichment wt%, pitch cm, fuel radius cm)
BOX = np.array([[2.0, 5.0], [1.15, 1.40], [0.36, 0.44]])
SHIFT = np.array([[2.0, 5.0], [1.50, 1.70], [0.30, 0.34]])
SETS = {  # name: (cases, design seed, transport seed base, box)
    "train": (24, 1201, 91200000, BOX),
    "validation": (4, 1202, 91210000, BOX),
    "develop": (6, 1203, 91220000, BOX),
    "holdout": (8, 1204, 91230000, BOX),
    "holdout_shift": (4, 1205, 91240000, SHIFT),
}


def design(name):
    n, seed, base, box = SETS[name]
    x = qmc.scale(qmc.LatinHypercube(3, seed=seed).random(n), *box.T)
    return [{"case": f"{name}_{i:02}", "enrichment": round(float(a), 4), "pitch": round(float(b), 4),
             "fuel_radius": round(float(c), 4), "seed": base + i + 1} for i, (a, b, c) in enumerate(x)]


def build(case, library):
    fuel = openmc.Material(name="fuel", temperature=300)
    fuel.set_density("g/cm3", 10.5)
    fuel.add_element("U", 1.0, enrichment=case["enrichment"])
    fuel.add_element("O", 2.0)
    clad = openmc.Material(name="clad", temperature=300)
    clad.set_density("g/cm3", 6.55)
    clad.add_element("Zr", 1.0)
    water = openmc.Material(name="water", temperature=300)
    water.set_density("g/cm3", 0.997)
    water.add_nuclide("H1", 2.0)
    water.add_nuclide("O16", 1.0)
    water.add_s_alpha_beta("c_H_in_H2O")
    materials = openmc.Materials([fuel, clad, water])
    materials.cross_sections = str(library)
    a, b, c = (openmc.ZCylinder(r=float(r)) for r in radii(case["fuel_radius"]))
    box = openmc.model.RectangularPrism(case["pitch"], case["pitch"], boundary_type="reflective")
    cells = [openmc.Cell(name="fuel", fill=fuel, region=-a), openmc.Cell(name="gap", region=+a & -b),
             openmc.Cell(name="clad", fill=clad, region=+b & -c),
             openmc.Cell(name="water", fill=water, region=+c & -box)]
    s = openmc.Settings()
    s.seed = case["seed"]
    s.output = {"tallies": False, "summary": False}
    r = case["fuel_radius"]
    s.source = openmc.IndependentSource(space=openmc.stats.Box((-r, -r, -.5), (r, r, .5)),
                                        constraints={"fissionable": True})
    return openmc.Model(openmc.Geometry(cells), materials, s), cells


def primary(track):
    return track[:int(track.attrs["offsets"][1])]


def unpack(records):
    x = np.column_stack([records["r"][k] for k in "xyz"])
    u = np.column_stack([records["u"][k] for k in "xyz"])
    return x, u, records["E"].copy()


def extract(folder, case):
    """Concatenate primary tracks. `start[i]:start[i+1]` is history i; its last record is termination."""
    xs, us, es, start = [], [], [], [0]
    with h5py.File(folder / "tracks.h5") as f:
        for key in sorted(f):
            a = primary(f[key])
            if a["wgt"][-1] != 0 or np.any(a["wgt"][:-1] != 1):
                raise ValueError(f"Unexpected weights in {folder} {key}")
            x, u, e = unpack(a)
            xs.append(x); us.append(u); es.append(e); start.append(start[-1] + len(a))
    x, u, e = map(np.concatenate, (xs, us, es))
    # Event that ended the flight begun at each record: 0 surface, 1 scatter, 2 termination, -1 none.
    n = len(x)
    event = np.full(n, -1)
    last = np.zeros(n, bool)
    last[np.array(start[1:]) - 1] = True
    i = np.flatnonzero(~last)
    rad = np.repeat(radii(case["fuel_radius"])[None], len(i), 0)
    d, _ = next_surface(x[i], u[i], rad, case["pitch"] / 2, 1e-9)
    length = np.linalg.norm(x[i + 1] - x[i], axis=1)
    off_ray = np.linalg.norm(x[i + 1] - x[i] - length[:, None] * u[i], axis=1)
    surface = (np.abs(length - d) < 1e-7) & (e[i + 1] == e[i])
    event[i] = np.where(last[i + 1], 2, np.where(surface, 0, 1))
    check = {"records": n, "max_off_ray_cm": float(off_ray.max()),
             "flights_beyond_surface": int((length > d + 1e-6).sum()),
             "surface_fraction": float((event[i] == 0).mean())}
    np.savez_compressed(folder / "tracks.npz", x=x, u=u, e=e, event=event, start=np.array(start))
    return check


def run(case, root, library, exe):
    folder = root / case["case"]
    done = folder / "result.json"
    if done.exists():
        return json.loads(done.read_text())
    folder.mkdir(parents=True, exist_ok=True)
    model, _ = build(case, library)
    s = model.settings
    s.batches, s.inactive, s.particles = 60, 25, 800
    s.statepoint = {"batches": [60]}
    rng = np.random.default_rng(case["seed"] + 7)
    s.track = [(b, 1, int(p)) for b in TRACK_BATCHES for p in sorted(rng.choice(np.arange(1, 801), 180, replace=False))]
    s.max_tracks = len(s.track)
    model.export_to_model_xml(folder / "model.xml")
    t = time.perf_counter()
    with (folder / "openmc.log").open("w") as log:
        subprocess.run([exe, "-s", "1"], cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
    with h5py.File(folder / "statepoint.60.h5") as f:
        k = [float(v) for v in f["k_combined"][()]]
    row = {**case, "k": k[0], "k_se": k[1], "openmc_s": time.perf_counter() - t, **extract(folder, case)}
    (folder / "tracks.h5").unlink()
    done.write_text(json.dumps(row, indent=1))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cross-sections", type=Path, required=True)
    p.add_argument("--openmc", default="openmc")
    p.add_argument("--sets", nargs="+", choices=SETS, required=True)
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    if any(s.startswith("holdout") for s in a.sets) and not (HERE / "results" / "lock.json").exists():
        p.error("Freeze the models with freeze.py before generating the holdout.")
    warnings.filterwarnings("ignore")
    lib = a.cross_sections.resolve(strict=True)
    openmc.config["cross_sections"] = str(lib)  # do not rely on the shell variable
    openmc.data.atomic_mass("U235")  # load the mass table once; lazy loading is not thread safe
    root = HERE / "data"
    root.mkdir(exist_ok=True)
    for name in a.sets:
        cases = design(name)
        with ThreadPoolExecutor(a.jobs) as pool:
            rows = list(pool.map(lambda c: run(c, root, lib, a.openmc), cases))
        for r in rows:
            print(r["case"], r["enrichment"], r["pitch"], r["fuel_radius"], f"k={r['k']:.4f}", r["records"],
                  f"offray={r['max_off_ray_cm']:.1e} beyond={r['flights_beyond_surface']} surf={r['surface_fraction']:.3f}", flush=True)
        (root / f"{name}.json").write_text(json.dumps(
            {"cross_section_index_sha256": sha256(lib.read_bytes()).hexdigest(), "runs": rows}, indent=1))


if __name__ == "__main__":
    main()
