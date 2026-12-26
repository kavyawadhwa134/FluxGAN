"""Validation-only extended collision-kernel fits using the original trainer."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    study, out = args.study.resolve(), args.out.resolve()
    if out.is_relative_to(study):
        parser.error("--out must be outside the locked study")
    out.mkdir(parents=True, exist_ok=True)
    lock = json.loads((study / "results/lock.json").read_text())
    for rel, digest in lock["sha256"].items():
        if hashlib.sha256((study / rel).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Changed frozen input: {rel}")
    sys.path.insert(0, str(study))
    from datasets import flights
    from fit_kernel import fit
    torch.set_num_threads(1)
    training, validation = flights("train"), flights("validation")
    for material, epochs, batch in ((0, 64, 4096), (2, 64, 4096), (3, 32, 8192)):
        for seed in (11, 12, 13):
            target = out / f"kernel_{seed}_{material}.pt"
            report_file = target.with_suffix(".json")
            if target.exists():
                if not report_file.exists():
                    report = torch.load(target, map_location="cpu", weights_only=False)["report"]
                    report_file.write_text(json.dumps(report, indent=2) + "\n")
                continue
            print(f"Starting material {material}, seed {seed}, {epochs} epochs", flush=True)
            start = time.monotonic()
            model, reports = fit(training, validation, seed, epochs, batch, only=material)
            report = reports[material]
            payload = {
                "hazard": model.hazard[material].state_dict(),
                "outcome": model.outcome[material].state_dict(),
                "edges": model.edges[material],
                "report": report,
                "seed": seed, "material": material, "epochs": epochs, "batch": batch,
                "torch": torch.__version__, "seconds_total": time.monotonic() - start,
            }
            tmp = target.with_suffix(".tmp")
            torch.save(payload, tmp)
            tmp.replace(target)
            report_file.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
