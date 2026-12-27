"""Evaluate frozen VERA collision components on the validation flights."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import ks_2samp
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(a.study.resolve()))
    import vera
    import datasets
    import ml

    torch.set_num_threads(1)
    datasets.ROOT = vera.DATA
    networks = ml.kernels("network")
    table = ml.kernels("interpolated table")[0]
    datasets.ROOT = vera.DATA
    flights = datasets.flights("validation")
    rng = np.random.default_rng(18001)
    result = []
    for material, name in ((0, "fuel"), (2, "cladding"), (3, "water")):
        for group, bounds in (("thermal", (-np.inf, np.log10(.625))), ("epithermal", (np.log10(.625), 5)), ("fast", (5, np.inf))):
            candidates = np.flatnonzero((flights["region"] == material) & (flights["event"] > 0)
                                        & (flights["loge"] >= bounds[0]) & (flights["loge"] < bounds[1]))
            if len(candidates) < 100:
                continue
            i = rng.choice(candidates, min(30000, len(candidates)), replace=False)
            reg, loge, enr = flights["region"][i], flights["loge"][i], flights["enrichment"][i]
            ref_end = flights["event"][i] == 2
            for label, kernels in (("network", networks), ("interpolated_table", [table])):
                parts = np.array_split(np.arange(len(i)), len(kernels))
                ends, outgoing, angles = np.empty(len(i), bool), np.empty(len(i)), np.empty(len(i))
                for model, part in zip(kernels, parts):
                    ends[part], outgoing[part], angles[part] = model.collide(reg[part], loge[part], enr[part], rng)
                ref_live, pred_live = ~ref_end, ~ends
                # Compare changes in log-energy, conditional on survival.
                energy_ks = ks_2samp((flights["loge_out"][i] - loge)[ref_live],
                                     (outgoing - loge)[pred_live]).statistic
                angle_ks = ks_2samp(flights["mu"][i][ref_live], angles[pred_live]).statistic
                result.append(dict(material=name, group=group, model=label, collisions=len(i),
                                   observed_termination=float(ref_end.mean()), generated_termination=float(ends.mean()),
                                   log_energy_change_ks=float(energy_ks), scattering_cosine_ks=float(angle_ks)))
    a.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
