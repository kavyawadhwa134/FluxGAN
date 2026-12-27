"""OpenMC steps (needs openmc, not torch): training and test tracks, fixed-source references, k check, data subset."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import time
import warnings

import numpy as np
import openmc

import vera
import transport                                  # study 12: track generation and extraction

transport.build = vera.build
KENO_VIII0 = {"1B": 1.18126, "1C": 1.17116, "1D": 1.16249}   # Kim & Wieselquist (2021), Table 5, no DBRC


def tracks(sets, lib, exe, jobs, smoke):
    vera.DATA.mkdir(exist_ok=True)
    for name in sets:
        with ThreadPoolExecutor(jobs) as pool:
            rows = list(pool.map(lambda c: transport.run(c, vera.DATA, lib, exe), vera.design(name, smoke)))
        (vera.DATA / f"{name}.json").write_text(json.dumps(
            {"cross_section_index_sha256": sha256(lib.read_bytes()).hexdigest(), "runs": rows}, indent=1))
        print(name, len(rows), "cells; records", sum(r["records"] for r in rows),
              "; max off-ray", max(r["max_off_ray_cm"] for r in rows),
              "; beyond surface", sum(r["flights_beyond_surface"] for r in rows), flush=True)


def reference(case, lib, exe, histories):
    """OpenMC fixed source from the same birth states as the surrogates, one thread."""
    out_file = vera.DATA / f"ref_{case['case']}.npz"
    if out_file.exists():
        return
    folder = vera.HERE / "work" / case["case"]
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    with np.load(vera.DATA / case["case"] / "tracks.npz") as t:
        i = t["start"][:-1]
        x, u, e = t["x"][i], t["u"][i], t["e"][i]
    openmc.write_source_file([openmc.SourceParticle(r=tuple(a), u=tuple(b), E=float(c)) for a, b, c in zip(x, u, e)],
                             folder / "source.h5")
    model, cells = vera.build({**case, "seed": case["seed"] + 901}, lib)
    s = model.settings
    s.run_mode, s.batches, s.inactive, s.particles = "fixed source", 20, 0, histories // 20
    s.create_fission_neutrons = False
    s.source = openmc.FileSource(folder / "source.h5")
    scored = [cells[0], cells[2], cells[3]]
    three = openmc.Tally(name="three")
    three.filters = [openmc.CellFilter(scored), openmc.EnergyFilter(vera.GROUPS)]
    three.scores = ["flux", "absorption"]
    fine = openmc.Tally(name="spectrum")
    fine.filters = [openmc.CellFilter([cells[0]]), openmc.EnergyFilter(vera.FINE)]
    fine.scores = ["flux"]
    fission = openmc.Tally(name="fission")
    fission.filters = [openmc.CellFilter([cells[0]]), openmc.EnergyFilter(vera.FINE)]
    fission.nuclides = list(vera.FISSILE)
    fission.scores = ["fission"]
    model.tallies = openmc.Tallies([three, fine, fission])
    model.export_to_model_xml(folder / "model.xml")
    with (folder / "openmc.log").open("w") as log:
        subprocess.run([exe, "-s", "1"], cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
    with openmc.StatePoint(folder / "statepoint.20.h5", autolink=False) as state:
        t = state.get_tally(name="three")
        mean, se = t.mean.reshape(3, 3, 2), t.std_dev.reshape(3, 3, 2)
        out = {"flux": mean[:, :, 0], "flux_se": se[:, :, 0], "absorb": mean[:, :, 1], "absorb_se": se[:, :, 1],
               "spectrum": state.get_tally(name="spectrum").mean.reshape(-1),
               "fission": state.get_tally(name="fission").mean.reshape(len(vera.FINE) - 1, len(vera.FISSILE))}
    fuel = vera.fuel_densities(case["enrichment"])
    out["density"] = np.array([fuel[n] for n in vera.FISSILE])
    np.savez(out_file, **out)
    shutil.rmtree(folder)


def keff(lib, exe, threads, smoke):
    """The benchmark pin itself, as an eigenvalue run, against published KENO values (checks the reference set-up)."""
    result = {}
    for state in (("1B",) if smoke else KENO_VIII0):
        case = {**vera.design("vera")[0], "state": state, "seed": 17150000 + len(result)}
        folder = vera.HERE / "work" / f"k_{state}"
        folder.mkdir(parents=True, exist_ok=True)
        model, _ = vera.build(case, lib)
        s = model.settings
        s.particles, s.batches, s.inactive = (2000, 30, 10) if smoke else (80000, 220, 20)
        s.source = openmc.IndependentSource(space=openmc.stats.Box((-.4, -.4, -1), (.4, .4, 1)))
        model.export_to_model_xml(folder / "model.xml")
        t = time.time()
        with (folder / "openmc.log").open("w") as log:
            subprocess.run([exe, "-s", str(threads)], cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
        with openmc.StatePoint(folder / f"statepoint.{s.batches}.h5", autolink=False) as sp:
            k = sp.keff
        result[state] = {"k": float(k.nominal_value), "k_std": float(k.std_dev), "keno": KENO_VIII0[state],
                         "difference_pcm": float(k.nominal_value - KENO_VIII0[state]) * 1e5,
                         "particles_per_s": s.particles * s.batches / (time.time() - t)}
        print("k", state, result[state], flush=True)
    (vera.DATA / "keff.json").write_text(json.dumps(result, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("tracks", "reference", "keff", "subset"))
    p.add_argument("--sets", nargs="+")
    p.add_argument("--cross-sections", type=Path, required=True)
    p.add_argument("--openmc", default="openmc")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--histories", type=int, default=200_000)
    p.add_argument("--out", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    lib = a.cross_sections.resolve(strict=True)
    if a.smoke:
        a.histories = 6000
    if a.step == "subset":                        # copy only the nuclides VERA needs, with a new index
        full = openmc.data.DataLibrary.from_xml(lib)
        small = openmc.data.DataLibrary()
        for name in vera.NUCLIDES + ["c_H_in_H2O"]:
            kind = "thermal" if name.startswith("c_") else "neutron"
            src = Path(full.get_by_material(name, data_type=kind)["path"])
            (a.out / kind).mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, a.out / kind / src.name)
            small.register_file(a.out / kind / src.name)
        small.export_to_xml(a.out / "cross_sections.xml")
        text = (a.out / "cross_sections.xml").read_text().replace(str(a.out.resolve()) + "/", "")
        (a.out / "cross_sections.xml").write_text(text)
        return
    warnings.filterwarnings("ignore")
    openmc.config["cross_sections"] = str(lib)
    openmc.data.atomic_mass("U235")               # lazy loading is not thread safe
    if a.step == "tracks":
        if "test" in a.sets and not (vera.HERE / "lock.json").exists():
            p.error("Freeze before generating test cells.")
        tracks(a.sets, lib, a.openmc, a.jobs, a.smoke)
    elif a.step == "reference":
        cases = [c for s in a.sets for c in vera.design(s, a.smoke)]
        with ThreadPoolExecutor(a.jobs) as pool:
            list(pool.map(lambda c: reference(c, lib, a.openmc, a.histories * (5 if c["case"].startswith("vera") else 1)),
                          cases))
        print("references done:", len(cases), flush=True)
    else:
        keff(lib, a.openmc, a.jobs, a.smoke)


if __name__ == "__main__":
    main()
