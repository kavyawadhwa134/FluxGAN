"""Combine per-material fits into one kernel file per seed."""
import json
import torch
from datasets import HERE
from kernel import MATERIALS

for seed in (11, 12, 13):
    parts = {m: torch.load(HERE / "work" / f"kernel_{seed}_{m}.pt", weights_only=False) for m in MATERIALS}
    (HERE / "results").mkdir(exist_ok=True)
    torch.save({k: {m: parts[m][k] for m in MATERIALS} for k in ("hazard", "outcome", "edges", "report")},
               HERE / "results" / f"kernel_{seed}.pt")
    print(seed, json.dumps({m: {k: parts[m]["report"][k] for k in ("hazard_epoch", "outcome_epoch", "hazard_val", "outcome_val")}
                            for m in MATERIALS}))
