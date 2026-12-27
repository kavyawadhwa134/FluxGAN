"""Compute integrated collision rate calibration on held-out validation flights."""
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
    rows = []
    for material, name in ((0, "fuel"), (2, "cladding"), (3, "water")):
        for group, (low, high) in (("thermal", (-np.inf, np.log10(.625))), ("epithermal", (np.log10(.625), 5)), ("fast", (5, np.inf))):
            i = np.flatnonzero((flights["region"] == material) & (flights["loge"] >= low) & (flights["loge"] < high))
            if not len(i):
                continue
            event = int(np.sum(flights["event"][i] > 0))
            for label, kernels in (("network", networks), ("interpolated_table", [table])):
                totals = []
                for model in kernels:
                    pred = 0.0
                    for indices in np.array_split(i, max(1, int(np.ceil(len(i) / 100000)))):
                        rate = model.sigma(flights["region"][indices], flights["loge"][indices], flights["enrichment"][indices])
                        pred += float(np.sum(rate * flights["length"][indices]))
                    totals.append(pred)
                rows.append(dict(material=name, group=group, model=label, flights=len(i), observed_collisions=event,
                                 predicted_collisions=float(np.mean(totals)),
                                 predicted_over_observed=float(np.mean(totals) / event)))
    a.out.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
