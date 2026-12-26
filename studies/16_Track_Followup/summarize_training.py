"""Compare the saved 4x training curves with the locked validation records."""
import argparse
import json
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", required=True, type=Path)
    p.add_argument("--extended", required=True, type=Path)
    a = p.parse_args()
    rows, missing = [], []
    for seed in (11, 12, 13):
        original = torch.load(a.study / "results" / f"kernel_{seed}.pt", map_location="cpu", weights_only=False)["report"]
        for material, label in ((0, "fuel"), (2, "cladding"), (3, "water")):
            file = a.extended / f"kernel_{seed}_{material}.json"
            if not file.exists():
                missing.append(dict(seed=seed, material=label))
                continue
            extended = json.loads(file.read_text())
            for loss in ("hazard", "outcome"):
                before, after = (r[f"{loss}_val"] for r in (original[material], extended))
                first_three_quarters = min(after[:3 * len(after) // 4])
                last_quarter_improvement = 100 * (first_three_quarters - min(after)) / abs(first_three_quarters)
                best_epoch = extended[f"{loss}_epoch"]
                rows.append(dict(seed=seed, material=label, component=loss,
                                 original_epochs=len(before), extended_epochs=len(after), original_best_epoch=original[material][f"{loss}_epoch"],
                                 new_best_epoch=best_epoch, original_loss=min(before), new_loss=min(after),
                                 last_quarter_improvement_percent=last_quarter_improvement,
                                 met_stopping_diagnostic=(best_epoch <= .95 * len(after) and last_quarter_improvement < .1)))
    print(json.dumps(dict(fits=rows, pending=missing), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
