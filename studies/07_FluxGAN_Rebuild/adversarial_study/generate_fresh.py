"""Generate the independent, frozen OpenMC trajectory holdout."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import warnings

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
from generate_tracks import (  # noqa: E402
    BATCHES, INACTIVE, PARTICLES, PILOT, TRACK_BATCHES, IDWarning, build_model, run_transport, save_csv, write_json,
)
from prepare_tracks import PREFIX, windows  # noqa: E402

OUTPUT = HERE / "data"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def extract(runs):
    records = []
    counts = []
    for row in runs:
        source = PROJECT / row["run_directory"] / row["track_file"]
        seed = int(row["seed"])
        recovered = list(windows(source, seed))
        if not recovered:
            raise ValueError(f"No usable primary histories at {source}")
        records.extend((row, history, start, states) for history, start, states in recovered)
        counts.append({**row, "eligible_windows": len(recovered)})
    temp = OUTPUT / "track_windows.tmp"
    with temp.open("wb") as file:
        np.savez_compressed(
            file, prefix=[s[:PREFIX] for _, _, _, s in records], target=[s[PREFIX:, :4] for _, _, _, s in records],
            seed=[int(r["seed"]) for r, _, _, _ in records], case=[r["case_id"] for r, _, _, _ in records],
            split=[r["split"] for r, _, _, _ in records],
            enrichment=[float(r["enrichment_wt_pct"]) for r, _, _, _ in records],
            history=[h for _, h, _, _ in records], start=[i for _, _, i, _ in records],
        )
    temp.replace(OUTPUT / "track_windows.npz")
    save_csv(OUTPUT / "window_counts.csv", counts)
    print(f"Extracted {len(records)} fresh windows from {len(runs)} independent runs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cross-sections", required=True, type=Path)
    parser.add_argument("--openmc", default="openmc")
    parser.add_argument("--jobs", default=5, type=int)
    args = parser.parse_args()
    executable = shutil.which(args.openmc)
    if executable is None or args.jobs < 1:
        parser.error("Provide an OpenMC executable and a positive job count.")
    library = args.cross_sections.resolve(strict=True)
    old = json.loads((PROJECT / "data/transport/config.json").read_text())
    if old["cross_section_index_sha256"] != digest(library) or old["pin_builder_sha256"] != digest(PILOT / "run_openmc.py"):
        raise ValueError("Fresh cases must use the original rebuilt pin and cross-section library.")
    version = subprocess.check_output([executable, "--version"], text=True)
    if version != old["openmc_version"]:
        raise ValueError("Use the OpenMC build recorded in the previous benchmark.")

    cases_path = HERE / "cases.csv"
    cases = read_csv(cases_path)
    historical = read_csv(PROJECT / "cases.csv")
    x = [float(r["enrichment_wt_pct"]) for r in cases]
    if (len(set(x)) != len(cases) or len({r["case_id"] for r in cases}) != len(cases) or
            set(x) & {float(r["enrichment_wt_pct"]) for r in historical}):
        raise ValueError("Holdout enrichments must be unique and disjoint from the previous experiment.")
    if set(r["split"] for r in cases) != {"test", "edge"}:
        raise ValueError("Fresh cases must belong to a test partition.")

    protocol = HERE / "protocol.json"
    design = json.loads(protocol.read_text())["fresh"]
    old_seeds = {int(r["seed"]) for r in read_csv(PROJECT / "data/transport/runs.csv")}
    config = {
        "cases_sha256": digest(cases_path), "protocol_sha256": digest(protocol),
        "pin_builder_sha256": old["pin_builder_sha256"], "cross_section_index": str(library),
        "cross_section_index_sha256": digest(library), "runner_sha256": digest(Path(__file__)),
        "openmc_build": version, "batches": BATCHES, "inactive": INACTIVE, "particles": PARTICLES,
        "tracked_batches": list(TRACK_BATCHES), **design,
    }
    OUTPUT.mkdir(exist_ok=True)
    path = OUTPUT / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("The holdout is already bound to a different simulation configuration.")
    write_json(path, config)

    jobs = []
    for i, case in enumerate(cases):
        for s in range(1, design["seeds_per_enrichment"] + 1):
            seed = design["seed_base"] + i * 10 + s
            if seed in old_seeds:
                raise ValueError("Transport seed overlaps the previous experiment.")
            folder = OUTPUT / case["case_id"] / f"seed_{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(seed + 2080)
            selection = [(b, 1, int(p)) for b in TRACK_BATCHES
                         for p in sorted(rng.choice(np.arange(1, PARTICLES + 1), design["tracks_per_active_batch"], replace=False))]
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
    finished = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for task in as_completed(pool.submit(run_transport, job, executable) for job in jobs):
            finished.append(task.result())
            print(f"{len(finished)}/{len(jobs)} fresh runs complete", flush=True)
    ordered = sorted(finished, key=lambda row: (row["case_id"], row["seed"]))
    save_csv(OUTPUT / "runs.csv", ordered)
    extract(ordered)


if __name__ == "__main__":
    main()
