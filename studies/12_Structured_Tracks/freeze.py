"""Record hashes of every model and script before the holdout is generated."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

from datasets import HERE

FILES = ["pin.py", "kernel.py", "datasets.py", "transport.py", "oracle.py", "tally.py", "evaluate.py", "sequence.py",
         "fit_kernel.py", "merge.py"]
MODELS = [f"results/kernel_{s}.pt" for s in (11, 12, 13)] + [f"results/{k}_{s}.pt" for k in ("lstm", "raymlp") for s in (1, 2)]
# Written before any holdout data exist.
CLAIMS = [
    "Structured kernel forecast energy score is within 0.002 of the OpenMC restart on both holdouts.",
    "The LSTM forecast energy score is at least 0.01 above the structured kernel on both holdouts.",
    "Structured kernel flux per source has mean absolute error below 2% and worst below 6% on the in-box holdout.",
    "Structured kernel flux mean absolute error is lower than the enrichment-aware resampling table on the in-box holdout.",
    "On the shifted-geometry holdout, structured kernel flux mean absolute error stays below 3%.",
]


def main():
    path = HERE / "results" / "lock.json"
    if path.exists():
        raise SystemExit("Already frozen. The holdout may only be scored against this lock.")
    path.write_text(json.dumps({"frozen_utc": datetime.now(timezone.utc).isoformat(), "claims": CLAIMS,
                                "sha256": {f: sha256((HERE / f).read_bytes()).hexdigest() for f in FILES + MODELS}},
                               indent=1))
    print(path.read_text())


def check():
    lock = json.loads((HERE / "results" / "lock.json").read_text())
    bad = [f for f, h in lock["sha256"].items() if sha256((HERE / f).read_bytes()).hexdigest() != h]
    if bad:
        raise SystemExit(f"Changed since the freeze: {bad}")
    print("lock verified,", len(lock["sha256"]), "files")


if __name__ == "__main__":
    import sys
    check() if "--check" in sys.argv else main()
