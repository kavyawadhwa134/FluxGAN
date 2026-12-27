"""Compare frozen and longer-trained water networks on development cells."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--water", type=Path, required=True)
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
    from kernel import Learned

    torch.set_num_threads(1)
    datasets.ROOT = vera.DATA
    baseline, extended = [], []
    for seed in (11, 12, 13):
        base = Learned.load(study / "models" / f"kernel_{seed}.pt")
        net = Learned.load(study / "models" / f"kernel_{seed}.pt")
        water = torch.load(a.water / f"water_{seed}.pt", map_location="cpu", weights_only=False)
        net.hazard[3].load_state_dict(water["hazard"])
        net.outcome[3].load_state_dict(water["outcome"])
        net.edges[3] = water["edges"]
        baseline.append(base)
        extended.append(net)
    out.mkdir(parents=True, exist_ok=True)
    for i, case in enumerate(datasets.runs("develop")):
        with np.load(vera.DATA / f"ref_{case['case']}.npz") as r:
            ref = r["flux"]
        for label, models in (("baseline", baseline), ("extended_water", extended)):
            target = out / f"{case['case']}_{label}.json"
            if target.exists():
                continue
            flux, absorb, spectrum = common.model_tallies(models, vera.DATA, case, a.histories, 19800 + 100 * a.repeat + i)
            error = 100 * (flux / ref - 1)
            record = dict(case=case["case"], enrichment=case["enrichment"], model=label, repeat=a.repeat,
                          histories=3 * (a.histories // 3), flux_mape=float(np.abs(error).mean()),
                          flux_signed_percent=error.tolist(), worst_flux=float(np.abs(error).max()))
            target.write_text(json.dumps(record, indent=2) + "\n")
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
