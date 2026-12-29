"""Evaluate fuel interventions, freeze a development-selected model, or score fresh cells."""
import argparse
from pathlib import Path
import platform

import numpy as np

from protocol import (
    ARMS, DEV_HISTORIES, FRESH_HISTORIES, ORIGINAL_INDEX, ORIGINAL_LOCK, REFERENCE_HISTORIES,
    REPEATS, check_lock, code_hashes, digest, fresh_cases, import_study, path_guard, read, write,
)


def paired_interval(values):
    """Percentile bootstrap over whole paired cells."""
    rng = np.random.default_rng(1912900)
    sampled = rng.integers(len(values), size=(20000, len(values)))
    return np.quantile(values[sampled].mean(axis=1), [0.025, 0.975]).tolist()


def summarize(rows, control="network"):
    by_arm = {}
    for row in rows:
        by_arm.setdefault(row["arm"], {}).setdefault(row["case"], []).append(row)
    scores = {}
    base = by_arm[control]
    metrics = ("flux_mape", "fuel_thermal_flux", "fuel_absorption", "fission")
    for arm, cells in by_arm.items():
        cell_names = sorted(cells)
        means = lambda source, metric: np.array([np.mean([r[metric] for r in source[c]]) for c in cell_names])
        errors, original = means(cells, "flux_mape"), means(base, "flux_mape")
        delta = errors - original
        scores[arm] = {metric: float(means(cells, metric).mean()) for metric in metrics}
        for metric in metrics[1:]:
            scores[arm][f"{metric}_mape"] = float(np.abs(means(cells, metric)).mean())
        scores[arm]["worst_flux"] = max(r["worst_flux"] for c in cells.values() for r in c)
        scores[arm]["flux_mape_change"] = float(delta.mean())
        scores[arm]["paired_cell_bootstrap_95"] = paired_interval(delta)
        scores[arm]["cells_improved"] = int((delta < 0).sum())
        scores[arm]["by_repeat_flux_mape"] = [
            float(np.mean([r["flux_mape"] for c in cells.values() for r in c if r["repeat"] == j]))
            for j in range(REPEATS)
        ]
        counts = [r["counts"] for c in cells.values() for r in c]
        scores[arm]["counts"] = {k: sum(d.get(k, 0) for d in counts)
                                 for k in ("fuel_survivors", "energy_fallback", "angle_fallback")}
    return scores


def gather(folder, cases, arms):
    return [read(folder / f"{c['case']}_{arm}_{repeat}.json")
            for c in cases for arm in arms for repeat in range(REPEATS)]


def validate_archived(study):
    lock = read(study / "lock.json")
    for name, expected in lock["sha256"].items():
        if name == "nuclear_data/cross_sections.xml":
            continue
        if digest(study.parent.parent / name) != expected:
            raise ValueError(f"Archived input changed: {name}")


def freeze(vera, study, out, index, exe):
    from reference import library_manifest

    locked = out / "fresh_lock.json"
    if locked.exists() or (out / "fresh_data").exists():
        raise ValueError("Fresh protocol is already frozen or fresh data already exist.")
    validate_archived(study)
    cases = vera.design("develop")
    summary = summarize(gather(out / "development", cases, ARMS))
    # Single prespecified criterion. A candidate stays experimental even when
    # its average error is lower, until evaluated on the independently seeded cells.
    candidate = min((arm for arm in ARMS if arm != "network"),
                    key=lambda arm: (summary[arm]["flux_mape"], sum(ARMS[arm]), arm))
    manifest = digest(index)
    if manifest != ORIGINAL_INDEX:
        raise ValueError("Fresh evaluation requires the archived ENDF/B-VIII.0 index.")
    write(out / "development_summary.json", summary)
    write(locked, {"candidate": candidate,
                   "selection": "Lowest development flux MAPE across all six cells and two repeats; "
                                "ties favor fewer substitutions, then lexicographic order.",
                   "original_lock": ORIGINAL_LOCK, "reference_index": manifest,
                   "reference_index_matches_original": manifest == ORIGINAL_INDEX,
                   "reference_data": library_manifest(index),
                   "openmc_executable": digest(exe),
                   "surrogate_histories_per_repeat": FRESH_HISTORIES,
                   "reference_histories": REFERENCE_HISTORIES,
                   "repeats": REPEATS, "cases": fresh_cases(vera),
                   "arms": ["network", candidate, "interpolated_table"],
                   "code": code_hashes(), "development_summary": digest(out / "development_summary.json")})
    print("Frozen candidate:", candidate, flush=True)


def evaluate(vera, study, out, phase, part, parts, repeat_override, arm_override):
    import torch
    import ml
    import common
    import datasets
    from components import FuelOutcomes, Hybrid

    torch.set_num_threads(1)
    datasets.ROOT = vera.DATA
    if phase in ("development", "angle_sensitivity"):
        cases = datasets.runs("develop")
        root, arms, histories, seedbase = vera.DATA, list(ARMS), DEV_HISTORIES, 19140000
        if phase == "angle_sensitivity":
            arms = ["angle"]
    else:
        lock = check_lock(study, out)
        references = read(out / "fresh_reference.json")
        for path, expected in references["sha256"].items():
            if digest(out / path) != expected:
                raise ValueError(f"Fresh reference input changed: {path}")
        cases, arms = lock["cases"], lock["arms"]
        root, histories, seedbase = out / "fresh_data", lock["surrogate_histories_per_repeat"], 19150000
    table = ml.kernels("interpolated table")[0]
    outcomes = FuelOutcomes(table)
    networks = ml.kernels("network")
    with np.load(study / "development_sigma.npz") as s:
        sigma = s["sigma"]
    for i, case in enumerate(cases):
        if i % parts != part:
            continue
        with np.load(root / f"ref_{case['case']}.npz") as ref:
            r = dict(ref)
        for j in range(REPEATS):
            if repeat_override is not None and j != repeat_override:
                continue
            for arm in arms:
                if arm_override and arm not in arm_override:
                    continue
                target = out / phase / f"{case['case']}_{arm}_{j}.json"
                if target.exists():
                    continue
                if arm == "network":
                    models = networks
                elif arm == "interpolated_table":
                    models = [table]
                else:
                    models = [Hybrid(model, outcomes, arm, nearest_angle=phase == "angle_sensitivity")
                              for model in networks]
                seed = seedbase + 100 * j + i
                flux, absorb, spectrum = common.model_tallies(models, root, case, histories, seed)
                err = 100 * (flux / r["flux"] - 1)
                rate = common.fission_rate(spectrum, sigma, r["density"])
                counts = [m.counts for m in models if isinstance(m, Hybrid)]
                write(target, {
                    "case": case["case"], "arm": arm, "repeat": j, "seed": seed,
                    "histories": histories, "flux_mape": float(np.abs(err).mean()),
                    "worst_flux": float(np.abs(err).max()), "fuel_thermal_flux": float(err[0, 0]),
                    "flux_signed_percent": err.tolist(),
                    "fuel_absorption": float(100 * (absorb[0].sum() / r["absorb"][0].sum() - 1)),
                    "fission": float(100 * (rate / r["fission"].sum() - 1)),
                    "flux": flux.tolist(), "absorption": absorb.tolist(), "fuel_spectrum": spectrum.tolist(),
                    "counts": {k: sum(d[k] for d in counts) for k in counts[0]} if counts else {},
                })
                print(phase, case["case"], j, arm, f"{np.abs(err).mean():.3f}%", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("development", "angle_sensitivity", "freeze", "fresh", "summarize"))
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cross-sections", type=Path)
    p.add_argument("--openmc", type=Path)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--repeat", type=int, choices=range(REPEATS))
    p.add_argument("--arms", nargs="+")
    a = p.parse_args()
    study, out = a.study.resolve(), a.out.resolve()
    path_guard(study, out)
    vera = import_study(study)
    if a.step == "freeze":
        if not (a.cross_sections and a.openmc):
            p.error("Freeze requires --cross-sections and --openmc.")
        freeze(vera, study, out, a.cross_sections.resolve(strict=True), a.openmc.resolve(strict=True))
    elif a.step == "summarize":
        import torch
        lock = check_lock(study, out)
        rows = gather(out / "fresh", lock["cases"], lock["arms"])
        write(out / "fresh_summary.json", {
            "candidate": lock["candidate"], "cells": len(lock["cases"]),
            "scores": summarize(rows), "python": platform.python_version(),
            "numpy": np.__version__, "torch": torch.__version__,
            "openmc_reference": read(out / "fresh_reference.json")["openmc_executable_version"],
        })
    else:
        if not 0 <= a.part < a.parts:
            p.error("Part must be in [0, parts).")
        evaluate(vera, study, out, a.step, a.part, a.parts, a.repeat, a.arms)


if __name__ == "__main__":
    main()
