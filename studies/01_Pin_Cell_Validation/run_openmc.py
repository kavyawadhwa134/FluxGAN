"""Generate a fresh-fuel pin-cell dataset with independent OpenMC repetitions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import time

import openmc

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "cases.csv"
PITCH = 1.26
HEIGHT = 1.0
FUEL_RADIUS = 0.39
FUEL_VOLUME = math.pi * FUEL_RADIUS ** 2 * HEIGHT
BATCHES = 100
INACTIVE = 20
PARTICLES = 1500
REPLICATES = 2
TALLY_NAME = "fuel_flux"


def build_model(case, seed, library):
    fuel = openmc.Material(name="Fresh UO2", temperature=300)
    fuel.set_density("g/cm3", 10.5)
    fuel.add_element("U", 1.0, enrichment=float(case["enrichment_wt_pct"]))
    fuel.add_element("O", 2.0)
    fuel.volume = FUEL_VOLUME

    clad = openmc.Material(name="Zirconium", temperature=300)
    clad.set_density("g/cm3", 6.55)
    clad.add_element("Zr", 1.0)

    water = openmc.Material(name="Light water", temperature=300)
    water.set_density("g/cm3", 0.997)
    water.add_nuclide("H1", 2.0)
    water.add_nuclide("O16", 1.0)
    water.add_s_alpha_beta("c_H_in_H2O")

    materials = openmc.Materials([fuel, clad, water])
    materials.cross_sections = str(library)

    fuel_surface = openmc.ZCylinder(r=FUEL_RADIUS)
    clad_inner = openmc.ZCylinder(r=0.40)
    clad_outer = openmc.ZCylinder(r=0.46)
    prism = openmc.model.RectangularPrism(PITCH, PITCH, boundary_type="reflective")
    z_lower = openmc.ZPlane(z0=-HEIGHT / 2, boundary_type="reflective")
    z_upper = openmc.ZPlane(z0=HEIGHT / 2, boundary_type="reflective")
    extent = -prism & +z_lower & -z_upper
    fuel_cell = openmc.Cell(name="Fuel", fill=fuel, region=-fuel_surface & extent)
    gap = openmc.Cell(name="Gap", region=+fuel_surface & -clad_inner & extent)
    cladding = openmc.Cell(name="Cladding", fill=clad, region=+clad_inner & -clad_outer & extent)
    moderator = openmc.Cell(name="Moderator", fill=water, region=+clad_outer & extent)
    geometry = openmc.Geometry([fuel_cell, gap, cladding, moderator])

    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.energy_mode = "continuous-energy"
    settings.batches = BATCHES
    settings.inactive = INACTIVE
    settings.particles = PARTICLES
    settings.seed = seed
    settings.statepoint = {"batches": [BATCHES]}
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box(
            (-FUEL_RADIUS, -FUEL_RADIUS, -HEIGHT / 2),
            (FUEL_RADIUS, FUEL_RADIUS, HEIGHT / 2),
        ),
        constraints={"fissionable": True},
    )

    tally = openmc.Tally(name=TALLY_NAME)
    tally.estimator = "tracklength"
    tally.filters = [openmc.CellFilter(fuel_cell)]
    tally.scores = ["flux"]
    return openmc.Model(geometry, materials, settings, openmc.Tallies([tally]))


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def run_case(job, executable):
    case, replicate, seed, folder = job
    result_path = folder / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())

    with (folder / "openmc.log").open("w") as log:
        start = time.perf_counter()
        run = subprocess.run([executable, "-s", "1"], cwd=folder, stdout=log, stderr=subprocess.STDOUT)
    if run.returncode:
        raise RuntimeError(f"{case['case_id']} replicate {replicate} failed. See {folder / 'openmc.log'}")

    statepoint = folder / f"statepoint.{BATCHES}.h5"
    with openmc.StatePoint(statepoint, autolink=False) as state:
        tally = state.get_tally(name=TALLY_NAME)
        mean = float(tally.mean.item())
        standard_error = float(tally.std_dev.item())
        runtime = float(state.runtime["total"])
    elapsed = time.perf_counter() - start

    if not (math.isfinite(mean) and mean > 0 and math.isfinite(standard_error) and standard_error > 0):
        raise ValueError(f"Invalid tally statistics for {case['case_id']} replicate {replicate}")

    result = {
        **case, "replicate": replicate, "seed": seed,
        "raw_fuel_flux": mean, "raw_fuel_flux_se": standard_error,
        "fuel_volume_cm3": FUEL_VOLUME, "flux_per_source_cm2": mean / FUEL_VOLUME,
        "flux_per_source_cm2_se": standard_error / FUEL_VOLUME,
        "relative_standard_error_pct": 100 * standard_error / mean,
        "openmc_runtime_s": runtime, "wall_including_tally_read_s": elapsed,
    }
    write_json(result_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cross-sections", type=Path, required=True, help="Path to OpenMC cross_sections.xml")
    parser.add_argument("--openmc", default="openmc", help="OpenMC executable")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4, help="Number of one-thread OpenMC processes")
    parser.add_argument("--smoke", action="store_true", help="Run the 3.50 wt%% case with one seed")
    args = parser.parse_args()

    library = args.cross_sections.resolve(strict=True)
    executable = shutil.which(args.openmc)
    if executable is None or args.jobs < 1:
        parser.error("Use an installed OpenMC executable and a positive number of jobs.")

    with CASES.open(newline="") as source:
        cases = list(csv.DictReader(source))
    if args.smoke:
        cases = [case for case in cases if case["case_id"] == "pin_350"]
    if not cases or len({row["case_id"] for row in cases}) != len(cases):
        raise ValueError("Case IDs must be nonempty and unique.")
    for row in cases:
        if not re.fullmatch(r"pin_\d+", row["case_id"]) or row["split"] not in {"train", "validation", "test"}:
            raise ValueError(f"Invalid case manifest row {row}")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata_path = output / "run_config.json"
    config = {
        "target": "energy-integrated fuel-volume-averaged neutron flux per source particle",
        "units": "particle / (cm^2 source particle)",
        "case_manifest_sha256": sha256(CASES.read_bytes()).hexdigest(),
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "cross_sections_xml": str(library),
        "cross_sections_xml_sha256": sha256(library.read_bytes()).hexdigest(),
        "openmc_executable": executable,
        "openmc_version": subprocess.check_output([executable, "--version"], text=True).strip(),
        "openmc_python_version": openmc.__version__,
        "platform": platform.platform(),
        "processor": (subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
                      if platform.system() == "Darwin" else platform.processor()),
        "threads_per_simulation": 1,
        "parallel_simulations": args.jobs,
        "batches": BATCHES, "inactive": INACTIVE, "particles_per_batch": PARTICLES,
        "replicates": 1 if args.smoke else REPLICATES, "smoke": args.smoke,
    }
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != config:
        raise ValueError("This output folder contains a different run configuration. Choose a new output folder.")
    if not metadata_path.exists():
        write_json(metadata_path, config)

    jobs = []
    for case in cases:
        for replicate in range(1, config["replicates"] + 1):
            folder = output / "statepoints" / case["case_id"] / f"seed_{replicate}"
            folder.mkdir(parents=True, exist_ok=True)
            seed = 20260000 + 10 * int(case["case_id"].removeprefix("pin_")) + replicate
            if not (folder / "result.json").exists():
                build_model(case, seed, library).export_to_model_xml(folder / "model.xml")
            jobs.append((case, replicate, seed, folder))

    start = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for result in pool.map(lambda job: run_case(job, executable), jobs):
            results.append(result)
            print(f"{len(results):02}/{len(jobs):02} {result['case_id']} seed {result['replicate']}"
                  f"  rel. SE {result['relative_standard_error_pct']:.3f}%", flush=True)

    temporary = output / "replicates.tmp"
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    temporary.replace(output / "replicates.csv")
    write_json(output / "run_timing.json", {"elapsed_wall_seconds_this_invocation": time.perf_counter() - start,
                                         "sum_wall_seconds_per_simulation": sum(r["wall_including_tally_read_s"] for r in results)})
    print(f"Saved {len(results)} verified tally rows to {output / 'replicates.csv'}", flush=True)


if __name__ == "__main__":
    main()
