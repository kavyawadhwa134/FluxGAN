"""Copy the study sources and case manifests into a clean experiment directory."""

import argparse
from pathlib import Path
import shutil

REPOSITORY = Path(__file__).resolve().parents[1]
STUDIES = REPOSITORY / "studies"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    destination = args.destination.resolve()
    if destination.is_relative_to(STUDIES):
        parser.error("Choose a destination outside the studies directory.")
    try:
        destination.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"{destination} already exists. Choose a new path.")

    for source in sorted(STUDIES.rglob("*")):
        if not source.is_file():
            continue
        relative = source.relative_to(STUDIES)
        if source.suffix not in {".py", ".md"} and source.name not in {"cases.csv", "protocol.json", "example_observed_prefix.csv"}:
            continue
        if {"data", "results", "historical_checkpoint_audit"}.intersection(relative.parts):
            continue
        target = destination / "studies" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    print(destination)


if __name__ == "__main__":
    main()
