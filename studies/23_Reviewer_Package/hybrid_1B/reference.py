"""Produce independently seeded OpenMC tracks and fixed-source tallies after freezing."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import warnings
import xml.etree.ElementTree as ET

import numpy as np

from protocol import check_lock, digest, import_study, path_guard, write


def library_manifest(index):
    return {entry.attrib["path"]: digest(index.parent / entry.attrib["path"])
            for entry in ET.parse(index).getroot().iter("library")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cross-sections", type=Path, required=True)
    p.add_argument("--openmc", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=3)
    a = p.parse_args()
    study, out = a.study.resolve(), a.out.resolve()
    index, exe = a.cross_sections.resolve(strict=True), a.openmc.resolve(strict=True)
    path_guard(study, out)
    lock = check_lock(study, out)
    if digest(index) != lock["reference_index"]:
        p.error("Reference index differs from the frozen index.")
    if library_manifest(index) != lock["reference_data"]:
        p.error("Reference HDF5 files differ from the frozen files.")
    if digest(exe) != lock["openmc_executable"]:
        p.error("OpenMC executable differs from the frozen executable.")
    warnings.filterwarnings("ignore")
    openmc_version = subprocess.check_output([exe, "--version"], text=True).strip()
    vera = import_study(study)
    import gen
    import openmc
    import transport

    vera.HERE, vera.DATA = out, out / "fresh_data"
    vera.DATA.mkdir(exist_ok=True)
    openmc.config["cross_sections"] = str(index)
    openmc.data.atomic_mass("U235")

    def run(case):
        row = transport.run(case, vera.DATA, index, exe)
        if row["flights_beyond_surface"] or row["max_off_ray_cm"] > 1e-6:
            raise ValueError(f"Malformed tracks for {case['case']}")
        gen.reference(case, index, exe, lock["reference_histories"])
        with np.load(vera.DATA / f"ref_{case['case']}.npz") as ref:
            if ref["flux"].shape != (3, 3) or not np.all(ref["flux"] > 0):
                raise ValueError(f"Invalid OpenMC tallies for {case['case']}")
        print(case["case"], row["records"], "records", flush=True)
        return row

    with ThreadPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(run, lock["cases"]))
    files = [vera.DATA / f"ref_{c['case']}.npz" for c in lock["cases"]]
    files += [vera.DATA / c["case"] / "tracks.npz" for c in lock["cases"]]
    write(out / "fresh_reference.json", {"runs": rows, "openmc_executable_version": openmc_version,
                                        "openmc_python": openmc.__version__, "numpy": np.__version__,
                                        "sha256": {str(f.relative_to(out)): digest(f) for f in files}})


if __name__ == "__main__":
    main()
