"""Run the frozen VERA 1B models against new VERA 1C-state pin cells."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np

HERE = Path(__file__).resolve().parent
FOLLOWUP = HERE.parent / "19_VERA_Outcome_Followup"
STUDY = HERE.parent / "17_VERA_Usecase/studies/17_VERA_Pin"
sys.dont_write_bytecode = True
sys.path.insert(0, str(FOLLOWUP))

from evaluate import paired_interval, validate_archived
from protocol import check_lock, digest, import_study, read, write
from reference import library_manifest

ARMS = ("hybrid", "interpolated_table")
PRIMARY = ("fuel_thermal_flux", "fuel_absorption", "fuel_fission")
PARENT_LOCK = "18727ddceaf85cdbfc9f7e46510598170b43acbbe66c9daefc09f8bcc2137a79"


def parents():
    if digest(FOLLOWUP / "fresh_lock.json") != PARENT_LOCK:
        raise ValueError("The archived VERA 1B follow-up lock has changed.")
    parent = check_lock(STUDY, FOLLOWUP)
    if parent["candidate"] != "termination+energy":
        raise ValueError("The frozen hybrid differs from the intended candidate.")
    return parent


def freeze(vera, parent, out, index, exe):
    if any((out / name).exists() for name in ("transfer_lock.json", "openmc", "rollouts")):
        raise ValueError("Protocol or data already exist in this output directory.")
    validate_archived(STUDY)
    if digest(index) != parent["reference_index"] or library_manifest(index) != parent["reference_data"]:
        raise ValueError("The cross-section files differ from the frozen 1B data.")
    if digest(exe) != parent["openmc_executable"]:
        raise ValueError("The OpenMC executable differs from the frozen 1B evaluation.")
    vera.SETS["transfer"] = (12, 203051, 20310000)
    cases = [{**c, "state": "1C"} for c in vera.design("transfer")]
    old = [c for name in ("train", "validation", "develop", "test", "vera") for c in vera.design(name)]
    old += parent["cases"]
    key = lambda c: (c["enrichment"], c["pitch"], c["fuel_radius"])
    occupied = {c["seed"] + offset for c in old for offset in (0, 901)}
    for c in cases:
        if key(c) in {key(r) for r in old} or occupied.intersection((c["seed"], c["seed"] + 901)):
            raise ValueError("Fresh inputs overlap prior cases or OpenMC seeds.")
    if len({key(c) for c in cases}) != len(cases):
        raise ValueError("Fresh geometries are duplicated.")
    write(out / "transfer_lock.json", {
        "parent_lock": PARENT_LOCK, "source": digest(Path(__file__)),
        "candidate": parent["candidate"], "arms": ARMS, "cases": cases,
        "fuel_K": 900, "moderator_K": 600, "fixed_source_batches": 20,
        "openmc_histories": 300000, "rollout_histories": 60000, "rollout_repeats": 2,
        "rollout_seed_base": 20320000, "primary_endpoints": PRIMARY,
        "primary_metric": "Mean across cells of the absolute two-repeat mean relative error for each endpoint.",
        "comparison": "Hybrid minus table, paired cell bootstrap. An interval entirely below zero favors "
                      "the hybrid, entirely above zero favors the table, otherwise unresolved. "
                      "Intervals are descriptive and unadjusted; no equivalence or overall pass claim.",
        "secondary_endpoints": ["three-group nine-bin flux MAPE", "matched-isotope folded fission error"],
        "reference_fission": "Direct integrated all-nuclide OpenMC fission tally; same three nuclides "
                             "as the frozen 600 K fold also scored separately for the sensitivity check.",
    })


def reference(vera, parent, lock, out, index, exe, jobs):
    import openmc
    import transport

    if digest(index) != parent["reference_index"] or library_manifest(index) != parent["reference_data"]:
        raise ValueError("Cross-section files changed after freeze.")
    if digest(exe) != parent["openmc_executable"]:
        raise ValueError("OpenMC executable changed after freeze.")
    warnings.filterwarnings("ignore")
    transport.build = vera.build
    openmc.config["cross_sections"] = str(index)
    openmc.data.atomic_mass("U235")
    root = out / "openmc"
    root.mkdir(exist_ok=True)

    def run(case):
        track = transport.run(case, root, index, exe)
        if track["flights_beyond_surface"] or track["max_off_ray_cm"] > 1e-6:
            raise ValueError(f"Malformed tracks for {case['case']}")
        folder = root / case["case"]
        fixed = folder / "fixed"
        fixed.mkdir(exist_ok=True)
        result = folder / "direct.npz"
        if result.exists():
            return track
        with np.load(folder / "tracks.npz") as t:
            i = t["start"][:-1]
            births = list(zip(t["x"][i], t["u"][i], t["e"][i]))
        openmc.write_source_file([openmc.SourceParticle(r=tuple(x), u=tuple(u), E=float(e))
                                  for x, u, e in births], fixed / "source.h5")
        model, cells = vera.build({**case, "seed": case["seed"] + 901}, index)
        settings = model.settings
        settings.run_mode = "fixed source"
        settings.batches = lock["fixed_source_batches"]
        settings.particles = lock["openmc_histories"] // settings.batches
        settings.create_fission_neutrons = False
        settings.source = openmc.FileSource(fixed / "source.h5")

        fuel = openmc.CellFilter([cells[0]])
        grouped = openmc.Tally(name="grouped_flux_absorption")
        grouped.filters = [openmc.CellFilter([cells[0], cells[2], cells[3]]),
                           openmc.EnergyFilter(vera.GROUPS)]
        grouped.scores = ["flux", "absorption"]
        integrated = openmc.Tally(name="fuel_integrated")
        integrated.filters = [fuel]
        integrated.scores = ["absorption", "fission"]
        isotope = openmc.Tally(name="fuel_fission_by_nuclide")
        isotope.filters = [fuel]
        isotope.nuclides = list(vera.FISSILE)
        isotope.scores = ["fission"]
        model.tallies = openmc.Tallies([grouped, integrated, isotope])

        model.export_to_model_xml(fixed / "model.xml")
        with (fixed / "openmc.log").open("w") as log:
            subprocess.run([exe, "-s", "1"], cwd=fixed, stdout=log, stderr=subprocess.STDOUT, check=True)
        with openmc.StatePoint(fixed / f"statepoint.{settings.batches}.h5", autolink=False) as sp:
            g = sp.get_tally(name=grouped.name)
            i = sp.get_tally(name=integrated.name)
            n = sp.get_tally(name=isotope.name)
            flux, absorb = g.mean.reshape(3, 3, 2).transpose(2, 0, 1)
            flux_se, absorb_se = g.std_dev.reshape(3, 3, 2).transpose(2, 0, 1)
            absorption, fission = i.mean.ravel()
            absorption_se, fission_se = i.std_dev.ravel()
            by_nuclide = n.mean.ravel()
            if min(flux.min(), absorption, fission, by_nuclide.sum()) <= 0:
                raise ValueError(f"Unexpected direct tally for {case['case']}")
            if not np.isclose(absorption, absorb[0].sum(), rtol=0.002):
                raise ValueError(f"Energy groups omit a material absorption contribution for {case['case']}")
            target = result.with_suffix(".tmp.npz")
            np.savez(target, flux=flux, flux_se=flux_se, absorption_3group=absorb, absorption_3group_se=absorb_se,
                     fuel_absorption=absorption, fuel_absorption_se=absorption_se, fuel_fission=fission,
                     fuel_fission_se=fission_se, fission_by_nuclide=by_nuclide,
                     fission_by_nuclide_se=n.std_dev.ravel(), fission_nuclides=vera.FISSILE,
                     density=[vera.fuel_densities(case["enrichment"])[m] for m in vera.FISSILE],
                     births=len(births))
            target.replace(result)
        print(case["case"], "direct absorption", absorption, "direct fission", fission, flush=True)
        return track

    with ThreadPoolExecutor(jobs) as pool:
        tracks = list(pool.map(run, lock["cases"]))
    files = []
    for case in lock["cases"]:
        folder = root / case["case"]
        files.extend(folder / name for name in ("tracks.npz", "model.xml", "direct.npz", "fixed/model.xml",
                                                 "fixed/source.h5", f"fixed/statepoint.{lock['fixed_source_batches']}.h5"))
    write(out / "references.json", {
        "openmc": subprocess.check_output([exe, "--version"], text=True).strip(),
        "track_runs": tracks, "files": {str(path.relative_to(out)): digest(path) for path in files},
    })


def rollout(vera, lock, out, part, parts):
    import torch
    import ml
    import common
    from components import FuelOutcomes, Hybrid

    torch.set_num_threads(1)
    table = ml.kernels("interpolated table")[0]
    fuel = FuelOutcomes(table)
    nets = ml.kernels("network")
    models = {"hybrid": [Hybrid(k, fuel, lock["candidate"]) for k in nets], "interpolated_table": [table]}
    with np.load(vera.HERE / "development_sigma.npz") as data:
        sigma = data["sigma"]
    root = out / "openmc"
    refs = read(out / "references.json")["files"]
    for i, case in enumerate(lock["cases"]):
        if i % parts != part:
            continue
        folder = root / case["case"]
        for name in ("tracks.npz", "direct.npz"):
            f = folder / name
            if digest(f) != refs[str(f.relative_to(out))]:
                raise ValueError(f"Reference changed: {f}")
        with np.load(folder / "direct.npz") as data:
            ref = dict(data)
        for j in range(lock["rollout_repeats"]):
            for arm in lock["arms"]:
                target = out / "rollouts" / f"{case['case']}_{arm}_{j}.json"
                if target.exists():
                    continue
                seed = lock["rollout_seed_base"] + 100 * j + i
                flux, absorb, spectrum = common.model_tallies(models[arm], root, case, lock["rollout_histories"], seed)
                fission = common.fission_rate(spectrum, sigma, ref["density"])
                error = 100 * (flux / ref["flux"] - 1)
                write(target, {
                    "case": case["case"], "arm": arm, "repeat": j, "seed": seed,
                    "flux": flux.tolist(), "absorption": absorb.tolist(), "fuel_spectrum": spectrum.tolist(),
                    "folded_fission_rate": fission,
                    "fuel_fission_three_nuclides": float(100 * (fission / ref["fission_by_nuclide"].sum() - 1)),
                    "fuel_thermal_flux": float(error[0, 0]),
                    "fuel_absorption": float(100 * (absorb[0].sum() / ref["fuel_absorption"] - 1)),
                    "fuel_fission": float(100 * (fission / ref["fuel_fission"] - 1)),
                    "flux_mape": float(np.abs(error).mean()),
                })
                print(case["case"], arm, j, f"{np.abs(error).mean():.3f}% flux MAPE", flush=True)


def summarize(lock, out):
    arrays, result = {}, {}
    metrics = (*PRIMARY, "fuel_fission_three_nuclides", "flux_mape")
    for arm in lock["arms"]:
        rows = [[read(out / "rollouts" / f"{c['case']}_{arm}_{j}.json")
                 for j in range(lock["rollout_repeats"])] for c in lock["cases"]]
        arrays[arm] = {m: np.array([[r[m] for r in cell] for cell in rows]).mean(axis=1) for m in metrics}
        result[arm] = {m: {"mean_absolute_percent": float(np.abs(a).mean()), "mean_signed_percent": float(a.mean())}
                       for m, a in arrays[arm].items()}
    paired = {}
    for name in metrics:
        delta = np.abs(arrays["hybrid"][name]) - np.abs(arrays["interpolated_table"][name])
        paired[name] = {"hybrid_minus_table_pp": float(delta.mean()), "bootstrap_95_pp": paired_interval(delta),
                        "cells_favoring_hybrid": int((delta < 0).sum())}
    write(out / "summary.json", {"cells": len(lock["cases"]), "models": result, "comparisons": paired})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("freeze", "reference", "rollout", "summarize"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cross-sections", type=Path)
    p.add_argument("--openmc", type=Path)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    a = p.parse_args()
    out = a.out.resolve()
    if out.is_relative_to(STUDY.parent.parent) or out.is_relative_to(FOLLOWUP):
        p.error("The output must be outside both frozen study trees.")
    parent = parents()
    vera = import_study(STUDY)
    if a.step in ("freeze", "reference"):
        if not (a.openmc and a.cross_sections):
            p.error("Provide --openmc and --cross-sections.")
        index, exe = (f.resolve(strict=True) for f in (a.cross_sections, a.openmc))
    if a.step == "freeze":
        freeze(vera, parent, out, index, exe)
    else:
        lock = read(out / "transfer_lock.json")
        if lock["source"] != digest(Path(__file__)) or lock["parent_lock"] != PARENT_LOCK:
            p.error("The transfer protocol or parent lock has changed.")
        if a.step == "reference":
            reference(vera, parent, lock, out, index, exe, a.jobs)
        elif a.step == "rollout":
            if not 0 <= a.part < a.parts:
                p.error("--part must be in [0, --parts).")
            rollout(vera, lock, out, a.part, a.parts)
        else:
            summarize(lock, out)


if __name__ == "__main__":
    main()
