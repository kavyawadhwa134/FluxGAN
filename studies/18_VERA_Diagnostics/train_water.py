"""Refit water on the original VERA training and validation splits only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=96)
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13])
    a = p.parse_args()
    study, out = a.study.resolve(), a.out.resolve()
    if out.is_relative_to(study.parent):
        p.error("Output must be outside the VERA study tree")
    lock = json.loads((study / "lock.json").read_text())
    root = study.parent.parent
    for rel, digest in lock["sha256"].items():
        f = root / rel
        if f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen input differs: {rel}")
    sys.path.insert(0, str(study))
    import vera
    import datasets
    from fit_kernel import fit
    datasets.ROOT = vera.DATA
    torch.set_num_threads(1)
    train, valid = datasets.flights("train"), datasets.flights("validation")
    out.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        target = out / f"water_{seed}.pt"
        if target.exists():
            continue
        print(f"Fitting water seed {seed} for {a.epochs} epochs", flush=True)
        model, reports = fit(train, valid, seed, a.epochs, 8192, only=3)
        report = reports[3]
        tmp = target.with_suffix(".tmp")
        torch.save(dict(hazard=model.hazard[3].state_dict(), outcome=model.outcome[3].state_dict(),
                        edges=model.edges[3], report=report, epochs=a.epochs, seed=seed), tmp)
        tmp.replace(target)
        (out / f"water_{seed}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
