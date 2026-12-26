"""The one-shot test. Steps: freeze, generate, reference, models (one model per process), then analyse.py.

Every output is written once, atomically. An interrupted step may be restarted under the same lock: finished
files are kept and the missing ones are computed from the same seeds. `--rehearse` uses one throwaway cell.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import time
import warnings

import numpy as np
from scipy.stats import qmc

from common import *

CONFIG = {"in_range": (40, 1301, 91300000, np.array([[2.0, 5.0], [1.15, 1.40], [0.36, 0.44]])),
          "shifted": (30, 1302, 91400000, np.array([[2.0, 5.0], [1.50, 1.70], [0.30, 0.34]]))}
REHEARSAL = {"in_range": (1, 4242, 90000000, CONFIG["in_range"][3])}
LIBRARY = Path("/Users/kavyawadhwa/openmc/mcnp_endfb70/cross_sections.xml")
OPENMC = "/Users/kavyawadhwa/.local/bin/openmc"


def folders(rehearse):
    base = HERE / ("work/rehearsal" if rehearse else "data")
    base.mkdir(parents=True, exist_ok=True)
    return base


def design(rehearse):
    out = []
    for name, (n, seed, base, box) in (REHEARSAL if rehearse else CONFIG).items():
        x = qmc.scale(qmc.LatinHypercube(3, seed=seed).random(n), *box.T)
        out += [{"set": name, "case": f"{name}_{i:02}", "enrichment": round(float(a), 4), "pitch": round(float(b), 4),
                 "fuel_radius": round(float(c), 4), "seed": base + i + 1} for i, (a, b, c) in enumerate(x)]
    return out


def save(path, **arrays):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def locked_files():
    here = [HERE / f for f in ("common.py", "tables.py", "run_test.py", "analyse.py", "PROTOCOL.md", "development_sigma.npz")]
    study = [STUDY / f for f in ("kernel.py", "pin.py", "datasets.py", "transport.py")]
    study += [STUDY / "results" / f"kernel_{s}.pt" for s in (11, 12, 13)]
    study += [STUDY / "data" / "train.json"] + sorted((STUDY / "data").glob("train_*/tracks.npz"))
    return here + study + [LIBRARY]


def freeze():
    if (HERE / "lock.json").exists() or (HERE / "data").exists():
        raise SystemExit("Already frozen, or test data exist.")
    refs = [dict(np.load(HERE / "work" / f"ref_{c['case']}.npz")) for c in datasets.runs("develop")]
    save(HERE / "development_sigma.npz", sigma=cross_sections_from(refs))
    lock = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "cells": design(False), "histories": HISTORIES,
            "sha256": {os.path.relpath(f, HERE): digest(f) for f in locked_files()}}
    with (HERE / "lock.json").open("x") as f:
        json.dump(lock, f, indent=1)
    print("frozen", len(lock["sha256"]), "files,", len(lock["cells"]), "cells")


def check():
    lock = json.loads((HERE / "lock.json").read_text())
    bad = [f for f, h in lock["sha256"].items() if digest(HERE / f) != h]
    if bad or lock["cells"] != design(False):
        raise SystemExit(f"Changed since the freeze: {bad}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("freeze", "check", "generate", "reference", "models"))
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--rehearse", action="store_true")
    a = p.parse_args()
    if a.step == "freeze":
        return freeze()
    if not a.rehearse:
        check()
    if a.step == "check":
        return print("lock verified")
    base, cases = folders(a.rehearse), design(a.rehearse)
    histories = 20_000 if a.rehearse else HISTORIES
    import torch
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    if a.step in ("generate", "reference"):
        import openmc
        openmc.config["cross_sections"] = str(LIBRARY)
        openmc.data.atomic_mass("U235")
        import transport
        for c in cases:
            t = time.time()
            if a.step == "generate":
                transport.run(c, base, LIBRARY, OPENMC)
            else:
                path = base / f"ref_{c['case']}.npz"
                if path.exists():
                    continue
                save(path, **reference(base, c, LIBRARY, OPENMC, HERE / "work" / "omc_test"))
            print(a.step, c["case"], round(time.time() - t, 1), "s", flush=True)
        return
    models = kernels(a.model)
    for i, c in enumerate(cases):
        path = base / f"{a.model.replace(' ', '_')}_{c['case']}.npz"
        if path.exists():
            continue
        t = time.time()
        flux, absorb, spectrum = model_tallies(models, base, c, histories, 7000 + 10 * i + MODELS.index(a.model))
        save(path, flux=flux, absorb=absorb, spectrum=spectrum)
        print(a.model, c["case"], round(time.time() - t, 1), "s", flush=True)


if __name__ == "__main__":
    main()
