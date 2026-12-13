"""Generate independent OpenMC fuel flux and primary particle track references."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import warnings

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "01_Pin_Cell_Validation"
sys.path.insert(0, str(PILOT))
from run_openmc import FUEL_VOLUME, build_model, openmc, write_json  # noqa: E402
from openmc.mixin import IDWarning  # noqa: E402

BATCHES = 65
INACTIVE = 25
PARTICLES = 800
TRACK_BATCHES = (30, 34, 38, 42, 46, 50, 54, 58)
TRACK_COUNT_IN_BATCH = 180


def save_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def run_transport(job, executable):
    case, seed, folder, expected = job
    result = folder / "result.json"
    if result.exists():
        row = json.loads(result.read_text())
        if not (folder / row["track_file"]).is_file() or not (folder / row["statepoint_file"]).is_file():
            raise ValueError(f"Incomplete cached simulation at {folder}.")
        return row
    start = time.perf_counter()
    with (folder / "openmc.log").open("w") as log:
        result_code = subprocess.run([executable, "-s", "1"], cwd=folder, stdout=log, stderr=subprocess.STDOUT)
    if result_code.returncode:
        raise RuntimeError(f"OpenMC failed for {case['case_id']}, seed {seed}. See {folder / 'openmc.log'}.")
    statepoint = f"statepoint.{BATCHES}.h5"
    with h5py.File(folder / statepoint) as data:
        if int(data["seed"][()]) != seed or data["energy_mode"][()] != b"continuous-energy":
            raise ValueError(f"Statepoint metadata mismatch at {folder}.")
    with openmc.StatePoint(folder / statepoint, autolink=False) as state:
        tally = state.get_tally(name="fuel_flux")
        raw = float(tally.mean.item())
        raw_se = float(tally.std_dev.item())
    if not np.isfinite([raw, raw_se]).all() or min(raw, raw_se) <= 0:
        raise ValueError(f"Invalid flux tally at {folder}.")
    with h5py.File(folder / "tracks.h5") as data:
        if set(data.keys()) != expected or int(data.attrs["version"][0]) != 3:
            raise ValueError(f"Unexpected track file contents at {folder}.")
    row = {**case, "seed": seed, "recorded_primary_histories": len(expected),
           "fuel_flux_per_source_cm2": raw / FUEL_VOLUME,
           "fuel_flux_se": raw_se / FUEL_VOLUME,
           "run_directory": str(folder.relative_to(HERE)), "track_file": "tracks.h5", "statepoint_file": statepoint,
           "elapsed_s": time.perf_counter() - start}
    write_json(result, row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cross-sections", type=Path, required=True)
    parser.add_argument("--openmc", default="openmc")
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    executable = shutil.which(args.openmc)
    if executable is None or args.jobs < 1:
        parser.error("Specify an OpenMC executable and a positive job count.")
    library = args.cross_sections.resolve(strict=True)
    manifest = HERE / "cases.csv"
    with manifest.open(newline="") as file:
        cases = list(csv.DictReader(file))
    if (len({r["enrichment_wt_pct"] for r in cases}) != len(cases) or
        len({r["case_id"] for r in cases}) != len(cases)):
        raise ValueError("Each enrichment and case ID must have a single split.")
    output = HERE / "data" / ("smoke" if args.smoke else "transport")
    output.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        cases = [cases[1]]
    config = {
        "cases_sha256": sha256(manifest.read_bytes()).hexdigest(),
        "pin_builder_sha256": sha256((PILOT / "run_openmc.py").read_bytes()).hexdigest(),
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "cross_section_index": str(library), "cross_section_index_sha256": sha256(library.read_bytes()).hexdigest(),
        "openmc_executable": executable, "openmc_version": subprocess.check_output([executable, "--version"], text=True),
        "batches": BATCHES, "inactive": INACTIVE, "particles": PARTICLES, "tracked_batches": TRACK_BATCHES,
        "recorded_histories_per_active_batch": 8 if args.smoke else TRACK_COUNT_IN_BATCH,
        "seeds_per_enrichment": 1 if args.smoke else 2,
        "fuel_volume_cm3": FUEL_VOLUME,
    }
    config_path = output / "config.json"
    config = json.loads(json.dumps(config))
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("The existing data directory uses a different run configuration.")
    if not config_path.exists():
        write_json(config_path, config)

    jobs = []
    for case in cases:
        for i in range(config["seeds_per_enrichment"]):
            seed = 80910000 + 10 * int(case["case_id"].removeprefix("pin_")) + i + 1
            folder = output / case["case_id"] / f"seed_{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(seed + 2080)
            selection = [(b, 1, int(p)) for b in TRACK_BATCHES
                         for p in sorted(rng.choice(np.arange(1, PARTICLES + 1),
                                                    config["recorded_histories_per_active_batch"], replace=False))]
            if not (folder / "result.json").exists():
                model = build_model(case, seed, library)
                model.settings.batches = BATCHES
                model.settings.inactive = INACTIVE
                model.settings.particles = PARTICLES
                model.settings.statepoint = {"batches": [BATCHES]}
                model.settings.max_tracks = len(selection)
                model.settings.track = selection
                model.export_to_model_xml(folder / "model.xml")
            expected = {f"track_{b}_{g}_{p}" for b, g, p in selection}
            jobs.append((case, seed, folder, expected))
    warnings.filterwarnings("ignore", category=IDWarning)
    rows = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_transport, job, executable) for job in jobs]
        for complete in as_completed(futures):
            row = complete.result()
            rows.append(row)
            print(f"{len(rows)}/{len(jobs)} {row['case_id']} {row['split']} seed {row['seed']}", flush=True)
    save_csv(output / "runs.csv", sorted(rows, key=lambda row: (row["case_id"], row["seed"])))


if __name__ == "__main__":
    main()
