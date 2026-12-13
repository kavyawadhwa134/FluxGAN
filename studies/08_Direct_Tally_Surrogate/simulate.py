"""Simulate the locked fresh-fuel design and record tally means, errors and CPU time."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from time import perf_counter, thread_time
from xml.etree import ElementTree

import numpy as np
import openmc
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parent
PIN_ROOT = ROOT.parent / "01_Pin_Cell_Validation"
sys.path.insert(0, str(PIN_ROOT))
from run_openmc import FUEL_VOLUME, build_model, write_json

PROTOCOL = json.loads((ROOT / "protocol.json").read_text())
BUDGETS = PROTOCOL["budgets"]
INPUTS = PROTOCOL["inputs"]
TARGETS = PROTOCOL["targets"]


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def case_manifest():
    rng = np.random.default_rng(PROTOCOL["design_seed"])
    designs = (
        ("train", "training_cases", "interior_bounds"),
        ("calibration", "calibration_cases", "interior_bounds"),
        ("interior", "interior_test_cases", "interior_bounds"),
        ("shifted", "shifted_test_cases", "shifted_bounds"),
    )
    cases = []
    for split, size_key, bounds_key in designs:
        size = PROTOCOL[size_key]
        bounds = np.array(PROTOCOL[bounds_key])
        unit = (qmc.LatinHypercube(d=len(INPUTS), seed=rng).random(size)
                if split == "train" else rng.random((size, len(INPUTS))))
        for index, coordinates in enumerate(qmc.scale(unit, *bounds.T), 1):
            cases.append({"id": f"{split}_{index:02}", "split": split,
                          **dict(zip(INPUTS, coordinates.tolist()))})
    return cases


def export_model(case, budget, seed, library, path):
    model = build_model(case, seed, library)
    for material in model.materials:
        if material.name == "Fresh UO2":
            material.temperature = case["fuel_temperature_k"]
        if material.name == "Light water":
            material.set_density("g/cm3", case["moderator_density_g_cm3"])
        if material.name != "Fresh UO2":
            material.temperature = 294
    model.settings.temperature = {"method": "interpolation", "range": (294., 1200.)}
    inactive = PROTOCOL["inactive_batches"]
    batches = inactive + budget["active_batches"]
    model.settings.inactive = inactive
    model.settings.batches = batches
    model.settings.particles = budget["particles"]
    model.settings.statepoint = {"batches": [batches]}
    flux = model.tallies[0]
    flux.name = "fuel_flux_by_energy"
    flux.filters = [*flux.filters, openmc.EnergyFilter([0., PROTOCOL["thermal_cutoff_ev"], 20.e6])]
    fission = openmc.Tally(name="fuel_fission")
    fission.estimator = "tracklength"
    fission.filters = [flux.filters[0]]
    fission.scores = ["fission"]
    model.tallies.append(fission)
    model.export_to_model_xml(path)
    material_names = {key for material in model.materials for key, *_ in material.nuclides}
    return batches, material_names | {"c_H_in_H2O"}


def library_digests(library, material_names):
    entries = ElementTree.parse(library).getroot()
    files = {str(entry.attrib["path"]): digest(library.parent / entry.attrib["path"])
             for entry in entries.findall("library")
             if material_names.intersection(entry.attrib["materials"].split())}
    return {"index": str(library), "index_sha256": digest(library), "tables_sha256": files}


def run_job(job, directory, executable, library, smoke):
    case, budget_name, repetition, seed = job
    budget = BUDGETS[budget_name]
    if smoke:
        budget = {**budget, "active_batches": 5, "particles": 100}
    folder = directory / "runs" / case["id"] / f"{budget_name}_{repetition}"
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / "result.json"
    if output.exists():
        return json.loads(output.read_text())
    start_wall = perf_counter()
    start_cpu = thread_time()
    batches, _ = export_model(case, budget, seed, library, folder / "model.xml")
    with (folder / "openmc.log").open("w") as log:
        process = subprocess.run(
            ["/usr/bin/time", "-p", executable, "-s", "1"],
            cwd=folder, stdout=log, stderr=subprocess.PIPE, text=True,
        )
    (folder / "timing.txt").write_text(process.stderr)
    if process.returncode:
        raise RuntimeError(f"OpenMC failed in {folder}. See openmc.log and timing.txt.")
    elapsed = {name: float(value) for name, value in re.findall(
        r"^(real|user|sys)\s+([\d.]+)$", process.stderr, flags=re.MULTILINE
    )}
    with openmc.StatePoint(folder / f"statepoint.{batches}.h5", autolink=False) as state:
        flux = state.get_tally(name="fuel_flux_by_energy")
        fission = state.get_tally(name="fuel_fission")
        mean = np.r_[flux.mean.ravel(), fission.mean.ravel()] / FUEL_VOLUME
        se = np.r_[flux.std_dev.ravel(), fission.std_dev.ravel()] / FUEL_VOLUME
        if not (len(mean) == len(TARGETS) and np.all(np.isfinite([mean, se]))
                and np.all(mean > 0) and np.all(se > 0)):
            raise ValueError(f"Invalid tally output in {folder}")
        runtime = float(state.runtime["total"])
        keff = [float(state.keff.nominal_value), float(state.keff.std_dev)]
    result = {
        "id": case["id"], "split": case["split"], "budget": budget_name,
        "repetition": repetition, "seed": seed,
        "active_histories": budget["active_batches"] * budget["particles"],
        "inactive_histories": PROTOCOL["inactive_batches"] * budget["particles"],
        "targets": dict(zip(TARGETS, mean.tolist())), "se": dict(zip(TARGETS, se.tolist())),
        "k_effective": keff,
        "openmc_cpu_s": elapsed["user"] + elapsed["sys"],
        "query_cpu_s": elapsed["user"] + elapsed["sys"] + thread_time() - start_cpu,
        "process_wall_s": elapsed["real"], "query_wall_s": perf_counter() - start_wall,
        "statepoint_runtime_s": runtime,
    }
    write_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cross-sections", required=True, type=Path)
    parser.add_argument("--openmc", default="openmc")
    parser.add_argument("--output", default=ROOT / "data", type=Path)
    parser.add_argument("--jobs", default=6, type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    library = args.cross_sections.resolve(strict=True)
    executable = shutil.which(args.openmc)
    if executable is None or args.jobs < 1:
        parser.error("Use an installed OpenMC executable and at least one worker.")
    os.environ["OPENMC_CROSS_SECTIONS"] = str(library)
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    cases = case_manifest()
    plan = []
    for index, case in enumerate(cases, 1):
        budget_names = ["train"] if case["split"] == "train" else [
            "reference", "direct_12k", "direct_36k", "direct_72k"
        ]
        for budget_name in budget_names:
            for rep in range(1, BUDGETS[budget_name]["repeats"] + 1):
                seed = PROTOCOL["transport_seed_base"] + index * 100 + list(BUDGETS).index(budget_name) * 10 + rep
                plan.append((case, budget_name, rep, seed))
    if args.smoke:
        case = next(case for case in cases if case["split"] == "shifted")
        cases = [case]
        plan = [job for job in plan if job[0] == case and job[1] == "direct_12k"]
    _, material_names = export_model(cases[0], BUDGETS["train"], 1, library, directory / "template.xml")
    provenance = {
        "protocol_sha256": digest(ROOT / "protocol.json"),
        "runner_sha256": digest(Path(__file__)),
        "pin_builder_sha256": digest(PIN_ROOT / "run_openmc.py"),
        "case_manifest_sha256": sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
        "openmc_version": subprocess.check_output([executable, "--version"], text=True).strip(),
        "openmc_binary_sha256": digest(Path(executable)),
        "openmc_python_version": openmc.__version__,
        "kernel": platform.platform(),
        "machine": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if platform.system() == "Darwin" else platform.processor(),
        "threads_per_run": 1, "max_parallel_jobs": args.jobs, "smoke": args.smoke,
        "nuclear_data": library_digests(library, material_names),
    }
    provenance_file = directory / "provenance.json"
    if provenance_file.exists() and json.loads(provenance_file.read_text()) != provenance:
        raise ValueError("Run settings changed. Use a new output directory.")
    write_json(provenance_file, provenance)
    write_json(directory / "cases.json", cases)
    write_json(directory / "jobs.json", [
        {"id": case["id"], "budget": budget, "repetition": rep, "seed": seed}
        for case, budget, rep, seed in plan
    ])
    if len({job[3] for job in plan}) != len(plan):
        raise ValueError("The simulation plan contains duplicate seeds.")
    print(f"Running {len(plan)} jobs with up to {args.jobs} single-threaded processes", flush=True)
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_job, job, directory, executable, library, args.smoke) for job in plan]
        for completed, future in enumerate(as_completed(futures), 1):
            row = future.result()
            print(f"{completed}/{len(plan)} {row['id']} {row['budget']} seed {row['seed']} "
                  f"{row['query_cpu_s']:.2f} CPU seconds", flush=True)
    write_json(directory / "completion.json", {"completed_jobs": len(plan), "wall_s": perf_counter() - start})


if __name__ == "__main__":
    main()
