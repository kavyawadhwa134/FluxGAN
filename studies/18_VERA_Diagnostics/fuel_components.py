"""Swap one material's learned collision kernel for the table on development cells."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--histories", type=int, default=30000)
    p.add_argument("--repeat", type=int, default=0)
    a = p.parse_args()
    study, out = a.study.resolve(), a.out.resolve()
    if out.is_relative_to(study.parent):
        p.error("Output must be outside the locked study tree")
    sys.path.insert(0, str(study))
    import vera
    import datasets
    import ml
    import common

    torch.set_num_threads(1)
    datasets.ROOT = vera.DATA
    net = ml.kernels("network")
    table = ml.kernels("interpolated table")[0]
    datasets.ROOT = vera.DATA

    class Mixed:
        def __init__(self, original, material, component):
            self.original, self.material, self.component = original, material, component

        def sigma(self, reg, loge, enrichment):
            base = self.original.sigma(reg, loge, enrichment)
            i = reg == self.material
            if self.component == "rate" and i.any():
                base[i] = table.sigma(reg[i], loge[i], enrichment[i])
            return base

        def collide(self, reg, loge, enrichment, rng):
            end = np.empty(len(reg), dtype=bool)
            new = np.empty(len(reg))
            mu = np.empty(len(reg))
            mask = (reg == self.material) if self.component == "outcome" else np.zeros(len(reg), dtype=bool)
            for choose, kernel in ((mask, table), (~mask, self.original)):
                if choose.any():
                    end[choose], new[choose], mu[choose] = kernel.collide(reg[choose], loge[choose], enrichment[choose], rng)
            return end, new, mu

    out.mkdir(parents=True, exist_ok=True)
    for i, case in enumerate(datasets.runs("develop")):
        with np.load(vera.DATA / f"ref_{case['case']}.npz") as r:
            ref = r["flux"]
        for label, material in (("rate", 0), ("outcome", 0)):
            target = out / f"{case['case']}_{label}.json"
            if target.exists():
                continue
            models = net if material is None else [Mixed(n, material, label) for n in net]
            flux, absorb, spectrum = common.model_tallies(models, vera.DATA, case, a.histories, 18800 + 100 * a.repeat + i)
            err = 100 * (flux / ref - 1)
            record = dict(case=case["case"], enrichment=case["enrichment"], intervention=label, repeat=a.repeat,
                          histories=3 * (a.histories // 3), flux_signed_percent=err.tolist(),
                          flux_mape=float(np.abs(err).mean()), worst_flux=float(np.abs(err).max()),
                          fuel_absorption=float(absorb[0].sum()))
            target.write_text(json.dumps(record, indent=2) + "\n")
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
