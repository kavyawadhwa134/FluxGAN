"""Run the frozen preprint case design using the pilot's light-water pin model."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_openmc import BATCHES, INACTIVE, build_model, run_case, write_json  # noqa: E402


def read_design():
    with (HERE / "cases.csv").open(newline="") as source:
        return list(csv.DictReader(source))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cross-sections", type=Path, required=True)
    parser.add_argument("--openmc", default="openmc")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    library = args.cross_sections.resolve(strict=True)
    executable = shutil.which(args.openmc)
    if executable is None or args.jobs < 1:
        parser.error("Specify a valid OpenMC executable and a positive job count.")

    protocol = json.loads((HERE / "protocol.json").read_text())
    settings = protocol["openmc"]
    if (BATCHES, INACTIVE) != (settings["batches"], settings["inactive_batches"]):
        raise ValueError("Pilot model defaults no longer match the frozen study.")

    cases = read_design()
    design = protocol["design"]
    for split in ("train", "validation", "test", "edge"):
        if sum(case["split"] == split for case in cases) != design[split]:
            raise ValueError(f"The case manifest disagrees with the protocol for {split}.")
    if len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError("Case IDs must be unique.")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "cases_sha256": sha256((HERE / "cases.csv").read_bytes()).hexdigest(),
        "protocol_sha256": sha256((HERE / "protocol.json").read_bytes()).hexdigest(),
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "pin_model_sha256": sha256((HERE.parent / "run_openmc.py").read_bytes()).hexdigest(),
        "library_xml": str(library),
        "library_xml_sha256": sha256(library.read_bytes()).hexdigest(),
        "openmc_version": subprocess.check_output([executable, "--version"], text=True).strip(),
        "openmc_executable": executable,
        "platform": platform.platform(),
        "processor": (subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
                      if platform.system() == "Darwin" else platform.processor()),
        "parallel_simulations": args.jobs,
        "threads_per_simulation": 1,
        **settings,
    }
    config_path = output / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Use a different output directory for the changed simulation configuration.")
    if not config_path.exists():
        write_json(config_path, config)

    jobs = []
    for i, case in enumerate(cases):
        budget = "test_edge" if case["split"] in {"test", "edge"} else "train_validation"
        for rep in range(1, settings[f"{budget}_replicates"] + 1):
            seed = 90630001 + i * 10 + rep
            folder = output / "statepoints" / case["case_id"] / f"seed_{rep}"
            folder.mkdir(parents=True, exist_ok=True)
            if not (folder / "result.json").exists():
                model = build_model(case, seed, library)
                model.settings.particles = settings[f"{budget}_particles_per_batch"]
                model.export_to_model_xml(folder / "model.xml")
            jobs.append((case, rep, seed, folder))

    started = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_case, job, executable) for job in jobs]
        for future in as_completed(futures):
            results.append(future.result())
            if len(results) % 10 == 0 or len(results) == len(jobs):
                print(f"{len(results)}/{len(jobs)} runs complete", flush=True)
    results.sort(key=lambda row: (row["case_id"], row["replicate"]))
    temp = output / "replicates.tmp"
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    temp.replace(output / "replicates.csv")
    write_json(output / "run_timing.json", {"elapsed_wall_seconds_this_invocation": time.perf_counter() - started,
                                           "sum_wall_seconds_per_simulation": sum(row["wall_including_tally_read_s"] for row in results)})
    print(f"Saved {len(results)} replicate rows", flush=True)


if __name__ == "__main__":
    main()
