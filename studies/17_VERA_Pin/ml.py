"""Torch steps (needs torch, not openmc): fit the networks, freeze, run the surrogates."""
import argparse
from hashlib import sha256
import json
import os
import sys
import time

import numpy as np
import torch

import vera
import datasets                                   # study 12

sys.path.insert(0, str(vera.STUDY13))
import common as s13                              # noqa: E402  study 13: rollout, tables, cross-section folding
from fit_kernel import fit                        # noqa: E402
from kernel import MATERIALS, Learned             # noqa: E402

SEEDS = (11, 12, 13)
EPOCHS, BATCH = {0: 64, 2: 64, 3: 32}, {0: 4096, 2: 4096, 3: 8192}
MODELS = ("network", "interpolated table", "step table", "plain table", "original network", "original table")
MODEL_DIR = vera.HERE / "models"
VERA_HISTORIES, HISTORIES = 1_000_000, 200_000
CODE = ("vera.py", "gen.py", "ml.py", "analyse.py", "PROTOCOL.md")


def tag(model):
    return model.replace(" ", "_")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def kernels(name):
    if name == "network":
        return [Learned.load(MODEL_DIR / f"kernel_{s}.pt") for s in SEEDS]
    if name == "original network":                # study 12 models, fresh fuel in cold unborated water
        return s13.kernels("network")
    if name == "original table":
        datasets.ROOT = vera.STUDY12 / "data"
        return s13.kernels("interpolated table")
    datasets.ROOT = vera.DATA
    return s13.kernels(name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("fit", "merge", "freeze", "check", "roll"))
    p.add_argument("--seed", type=int)
    p.add_argument("--material", type=int)
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--sets", nargs="+")
    p.add_argument("--library", type=vera.Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    MODEL_DIR.mkdir(exist_ok=True)
    datasets.ROOT = vera.DATA
    if a.step == "fit":
        epochs = 1 if a.smoke else EPOCHS[a.material]
        k, r = fit(datasets.flights("train"), datasets.flights("validation"), a.seed, epochs, BATCH[a.material],
                   only=a.material)
        m = a.material
        torch.save({"hazard": k.hazard[m].state_dict(), "outcome": k.outcome[m].state_dict(), "edges": k.edges[m],
                    "report": r[m]}, MODEL_DIR / f"part_{a.seed}_{m}.pt")
    elif a.step == "merge":
        report = {}
        for s in SEEDS:
            parts = {m: torch.load(MODEL_DIR / f"part_{s}_{m}.pt", weights_only=False) for m in MATERIALS}
            torch.save({k: {m: parts[m][k] for m in MATERIALS} for k in ("hazard", "outcome", "edges")},
                       MODEL_DIR / f"kernel_{s}.pt")
            report[s] = {m: parts[m]["report"] for m in MATERIALS}
        (MODEL_DIR / "training.json").write_text(json.dumps(report, default=float))
    elif a.step == "freeze":
        if (vera.HERE / "lock.json").exists() or (vera.DATA / "test.json").exists():
            raise SystemExit("Already frozen or test cells exist.")
        refs = [dict(np.load(vera.DATA / f"ref_{c['case']}.npz")) for c in vera.design("develop", a.smoke)]
        np.savez(vera.HERE / "development_sigma.npz", sigma=s13.cross_sections_from(refs))
        files = [vera.HERE / f for f in CODE] + [vera.HERE / "development_sigma.npz", a.library.resolve()]
        files += [vera.STUDY12 / f for f in ("kernel.py", "pin.py", "datasets.py", "transport.py", "fit_kernel.py")]
        files += [vera.STUDY13 / f for f in ("common.py", "tables.py")]
        files += sorted(MODEL_DIR.glob("kernel_*.pt")) + [vera.DATA / "train.json"]
        files += sorted(vera.DATA.glob("train_*/tracks.npz"))
        files += [vera.STUDY12 / "results" / f"kernel_{s}.pt" for s in SEEDS]
        lock = {"time": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "smoke": a.smoke,
                "cells": {s: vera.design(s, a.smoke) for s in ("test", "vera")},
                "sha256": {os.path.relpath(f, vera.HERE.parent.parent): digest(f) for f in files}}
        (vera.HERE / "lock.json").write_text(json.dumps(lock, indent=1))
        print("frozen", len(files), "files", flush=True)
    elif a.step == "check":
        lock = json.loads((vera.HERE / "lock.json").read_text())
        bad = [f for f, h in lock["sha256"].items() if digest(vera.HERE.parent.parent / f) != h]
        if bad:
            raise SystemExit(f"Changed after freeze: {bad}")
        print("lock verified:", len(lock["sha256"]), "files", flush=True)
    else:
        models = kernels(a.model)
        datasets.ROOT = vera.DATA
        cases = [c for s in a.sets for c in datasets.runs(s)]   # the cells as actually generated
        for i, c in enumerate(cases):
            named = c["case"].startswith("vera")
            if a.model.startswith("original") and c["case"] != "vera_1B":
                continue
            out = vera.DATA / f"{tag(a.model)}_{c['case']}.npz"
            if out.exists():
                continue
            count = 6000 if a.smoke else VERA_HISTORIES if named else HISTORIES
            t = time.time()
            flux, absorb, spectrum = s13.model_tallies(models, vera.DATA, c, count,
                                                       17000 + 10 * i + MODELS.index(a.model))
            np.savez(out, flux=flux, absorb=absorb, spectrum=spectrum, seconds=time.time() - t)
            print(a.model, c["case"], round(time.time() - t, 1), "s", flush=True)


if __name__ == "__main__":
    main()
