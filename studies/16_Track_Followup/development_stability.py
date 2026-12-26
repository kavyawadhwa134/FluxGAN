"""Compare the locked and extended collision kernels using development cells only."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comparison", required=True, type=Path)
    p.add_argument("--extended", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--histories", type=int, default=90_000)
    p.add_argument("--locked-only", action="store_true", help="write the locked-model rollouts while extended fits are running")
    p.add_argument("--case", help="run only one named development case")
    a = p.parse_args()
    sys.path.insert(0, str(a.comparison.resolve()))
    from common import STUDY, Learned, MATERIALS, datasets, kernels, model_tallies

    if a.out.resolve().is_relative_to(STUDY.parent):
        p.error("Use an output outside the locked study workspace")
    torch.set_num_threads(1)
    models = {"locked": kernels("network")}
    if not a.locked_only:
        longer = []
        for seed in (11, 12, 13):
            net = Learned()
            for m in MATERIALS:
                s = torch.load(a.extended / f"kernel_{seed}_{m}.pt", map_location="cpu", weights_only=False)
                net.hazard[m].load_state_dict(s["hazard"])
                net.outcome[m].load_state_dict(s["outcome"])
                net.edges[m] = s["edges"]
            longer.append(net)
        models["extended"] = longer
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    cases = datasets.runs("develop")
    if a.case and a.case not in {c["case"] for c in cases}:
        p.error("--case must be a development case")
    for i, c in enumerate(cases):
        if a.case and c["case"] != a.case:
            continue
        with np.load(a.comparison / "work" / f"ref_{c['case']}.npz") as r:
            ref = r["flux"]
        row = dict(case=c["case"], enrichment=c["enrichment"])
        for label, nets in models.items():
            path = a.out / f"{c['case']}_{label}.npz"
            if not path.exists():
                flux, absorb, spectrum = model_tallies(nets, STUDY / "data", c, a.histories, 9100 + i)
                np.savez(path, flux=flux, absorb=absorb, spectrum=spectrum)
            with np.load(path) as r:
                errors = 100 * (r["flux"] / ref - 1)
            row[label] = dict(flux_mape=float(np.abs(errors).mean()), thermal_fuel_signed=float(errors[0, 0]))
        rows.append(row)
        print(json.dumps(row), flush=True)
    if a.locked_only or a.case:
        return
    means = {name: float(np.mean([r[name]["flux_mape"] for r in rows])) for name in models}
    result = dict(histories=3 * (a.histories // 3), cells=rows, mean_mape=means,
                  difference_pp=means["extended"] - means["locked"])
    (a.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
