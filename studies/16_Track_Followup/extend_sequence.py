"""Run the original ray-point sequence trainer for a longer validation-only fit."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--epochs", type=int, default=200)
    args = p.parse_args()
    study, out = args.study.resolve(), args.out.resolve()
    if out.is_relative_to(study):
        p.error("Keep new checkpoints outside the locked study")
    freeze = json.loads((study / "results/lock.json").read_text())
    for name in ("sequence.py", "datasets.py", "pin.py"):
        if hashlib.sha256((study / name).read_bytes()).hexdigest() != freeze["sha256"][name]:
            raise SystemExit(f"Changed frozen input: {name}")
    sys.path.insert(0, str(study))
    import sequence
    sequence.HERE = out
    (out / "work").mkdir(parents=True, exist_ok=True)
    for seed in (1, 2):
        if (out / "work" / f"raymlp_{seed}.pt").exists():
            continue
        print(f"Ray-point seed {seed}, {args.epochs} epochs", flush=True)
        sys.argv = [str(study / "sequence.py"), "--kind", "raymlp", "--seed", str(seed),
                    "--epochs", str(args.epochs)]
        sequence.main()


if __name__ == "__main__":
    main()
