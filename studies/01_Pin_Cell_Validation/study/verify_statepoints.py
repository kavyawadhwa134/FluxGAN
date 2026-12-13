"""Check the extracted flux rows against their original OpenMC statepoints."""
import argparse
import csv
import json
import math
from hashlib import file_digest, sha256
from pathlib import Path
import warnings
from xml.etree import ElementTree as ET

import h5py
import openmc
from openmc.mixin import IDWarning

HERE = Path(__file__).resolve().parent


def file_hash(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HERE / "results")
    parser.add_argument("--cross-sections", type=Path, help="Path to the benchmark cross-section index")
    args = parser.parse_args()
    run = args.run
    config = json.loads((run / "run_config.json").read_text())
    sources = {"cases_sha256": HERE / "cases.csv", "protocol_sha256": HERE / "protocol.json",
               "runner_sha256": HERE / "run_study.py", "pin_model_sha256": HERE.parent / "run_openmc.py"}
    for key, file in sources.items():
        if sha256(file.read_bytes()).hexdigest() != config[key]:
            raise ValueError(f"Source checksum mismatch: {file}")

    with (run / "replicates.csv").open(newline="") as f:
        records = list(csv.DictReader(f))
    seeds = set()
    tables = set()
    warnings.filterwarnings("ignore", category=IDWarning)
    for r in records:
        folder = run / "statepoints" / r["case_id"] / f"seed_{r['replicate']}"
        model = ET.parse(folder / "model.xml")
        tables.update(n.get("name") for tag in ("nuclide", "sab") for n in model.findall(f".//materials/material/{tag}"))
        budget = "test_edge" if r["split"] in ("test", "edge") else "train_validation"
        statepoint = folder / f"statepoint.{config['batches']}.h5"
        with h5py.File(statepoint, "r") as raw:
            seed = int(raw["seed"][()])
            if seed != int(r["seed"]) or seed in seeds:
                raise ValueError(f"Incorrect or non-unique seed in {statepoint}")
            seeds.add(seed)
            expected = {"energy_mode": b"continuous-energy", "n_batches": config["batches"],
                        "n_inactive": config["inactive_batches"],
                        "n_particles": config[f"{budget}_particles_per_batch"]}
            for k, v in expected.items():
                if raw[k][()] != v:
                    raise ValueError(f"Incorrect {k} in {statepoint}")
        with openmc.StatePoint(statepoint, autolink=False) as state:
            tally = state.get_tally(name="fuel_flux")
            if len(tally.filters) != 1 or not isinstance(tally.filters[0], openmc.CellFilter):
                raise ValueError(f"Unexpected fuel flux filters in {statepoint}")
            volume = float(r["fuel_volume_cm3"])
            mean, se = float(tally.mean.item()), float(tally.std_dev.item())
            observed = {"raw_fuel_flux": mean, "raw_fuel_flux_se": se, "flux_per_source_cm2": mean / volume,
                        "flux_per_source_cm2_se": se / volume}
            for k, v in observed.items():
                if not math.isclose(v, float(r[k]), rel_tol=1e-13):
                    raise ValueError(f"Incorrect {k} in {statepoint}")

    library = Path(args.cross_sections or openmc.config.get("cross_sections") or config["library_xml"])
    if file_hash(library) != config["library_xml_sha256"]:
        raise ValueError("Cross-section index checksum mismatch.")
    index = ET.parse(library).getroot()
    base = library.parent / index.findtext("directory", "")
    entries = {name: element.get("path") for element in index.findall("library")
               for name in element.get("materials", "").split()}
    with (run / "cross_section_manifest.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("table", "library_file", "sha256"))
        for table in sorted(tables):
            p = base / entries[table]
            writer.writerow((table, p.name, file_hash(p)))
    print(f"Verified {len(seeds)} statepoints and {len(tables)} cross-section tables.")


if __name__ == "__main__":
    main()
