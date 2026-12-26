"""Compare the original and extended ray-point models on saved development origins."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", required=True, type=Path)
    p.add_argument("--extended", required=True, type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(args.study.resolve()))
    from datasets import windows
    from evaluate import DRAWS, fair_es
    from sequence import KINDS, sample

    torch.set_num_threads(1)
    w = windows("develop", 1, 3)
    with np.load(args.study / "work/oracle_develop.npz") as f:
        index = f["index"]
    w = {k: v[index] for k, v in w.items()}

    report = {}
    for label, base in (("locked", args.study / "results"), ("extended", args.extended / "work")):
        models, fits = [], []
        for seed in (1, 2):
            model = KINDS["raymlp"]()
            state = torch.load(base / f"raymlp_{seed}.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(state["state"])
            models.append(model.eval())
            fits.append(dict(seed=seed, epoch=state["epoch"], validation=state["validation"]))
        scores = fair_es(sample(models, w, "raymlp", DRAWS), w)
        report[label] = dict(validation_fits=fits, development_score=float(scores.mean()),
                             development_case_scores=[float(scores[w["case"] == c].mean()) for c in np.unique(w["case"])])
    print(json.dumps(dict(origins=len(index), draws=DRAWS, **report), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
