"""Pilot on the six development cells (already used). Sets expectations and measures run time."""
import argparse
import time
import warnings

import numpy as np

from common import *


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step", choices=("reference", "models"), required=True)
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--cross-sections", type=Path)
    p.add_argument("--openmc", default="openmc")
    p.add_argument("--histories", type=int, default=HISTORIES)
    a = p.parse_args()
    out = HERE / "work"
    out.mkdir(exist_ok=True)
    run_dir = datasets.ROOT
    cases = datasets.runs("develop")
    if a.step == "reference":
        import openmc
        warnings.filterwarnings("ignore")
        openmc.config["cross_sections"] = str(a.cross_sections.resolve(strict=True))
        openmc.data.atomic_mass("U235")
        for c in cases:
            t = time.time()
            r = reference(run_dir, c, a.cross_sections.resolve(), a.openmc, out / "omc")
            np.savez(out / f"ref_{c['case']}.npz", **r)
            print(c["case"], round(time.time() - t, 1), "s", flush=True)
        return
    models = kernels(a.model)
    for i, c in enumerate(cases):
        t = time.time()
        flux, absorb, spectrum = model_tallies(models, run_dir, c, a.histories, 900 + i)
        np.savez(out / f"{a.model.replace(' ', '_')}_{c['case']}.npz", flux=flux, absorb=absorb, spectrum=spectrum)
        print(a.model, c["case"], round(time.time() - t, 1), "s", flush=True)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    main()
