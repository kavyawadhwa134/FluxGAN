"""Repeat a fixed case in each interior block with a longer source settling phase."""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import openmc

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_openmc import FUEL_VOLUME, build_model  # noqa: E402
from evaluate import save_csv  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HERE / "results")
    args = parser.parse_args()
    root = args.run.resolve()
    config = json.loads((root / "run_config.json").read_text())
    executable = shutil.which(config["openmc_executable"])
    library = Path(config["library_xml"])
    with (HERE / "cases.csv").open(newline="") as f:
        cases = {r["case_id"]: r for r in csv.DictReader(f)}
    with (root / "evaluation/references.csv").open(newline="") as f:
        references = {r["case_id"]: r for r in csv.DictReader(f)}
    output = root / "source_sensitivity"
    output.mkdir(exist_ok=True)
    checks = []
    for i, j in enumerate((9, 23, 38, 55, 70), 1):
        case_id = f"study_{j:03d}"
        case, reference = cases[case_id], references[case_id]
        folder = output / case_id
        folder.mkdir(exist_ok=True)
        seed = 90639900 + i
        model = build_model(case, seed, library)
        model.settings.inactive = 80
        model.settings.batches = 160
        model.settings.particles = 2500
        model.settings.statepoint = {"batches": [160]}
        model.export_to_model_xml(folder / "model.xml")
        with (folder / "openmc.log").open("w") as log:
            subprocess.run([executable, "-s", "1"], cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
        with openmc.StatePoint(folder / "statepoint.160.h5", autolink=False) as state:
            tally = state.get_tally(name="fuel_flux")
            mean, se = float(tally.mean.item()) / FUEL_VOLUME, float(tally.std_dev.item()) / FUEL_VOLUME
        ref, ref_se = float(reference["reference"]), float(reference["reference_se"])
        checks.append({**case, "seed": seed, "long_source_flux": mean, "long_source_se": se,
                       "reference": ref, "reference_se": ref_se, "difference_pct": 100 * (mean - ref) / ref,
                       "difference_in_combined_se": (mean - ref) / math.hypot(se, ref_se)})
        print(f"{case_id}: {checks[-1]['difference_in_combined_se']:.3f} combined standard errors", flush=True)
    save_csv(output / "source_sensitivity.csv", checks)


if __name__ == "__main__":
    main()
