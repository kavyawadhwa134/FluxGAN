"""Extract one observed-prefix and future window per complete primary history."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
PREFIX = 5
HORIZON = 3
# Dimensions are inherited from the rebuilt, reflective pin model.
BOUNDS_CM = np.array([0.63, 0.63, 0.50], dtype=np.float32)


def load_runs(root):
    config = json.loads((root / "config.json").read_text())
    manifest = HERE / "cases.csv"
    if config["cases_sha256"] != sha256(manifest.read_bytes()).hexdigest():
        raise ValueError("Transport output was generated for a different case manifest.")
    with manifest.open(newline="") as file:
        cases = {row["case_id"]: row for row in csv.DictReader(file)}
    with (root / "runs.csv").open(newline="") as file:
        runs = list(csv.DictReader(file))
    if len({int(r["seed"]) for r in runs}) != len(runs):
        raise ValueError("Transport seeds must be unique.")
    for r in runs:
        if any(r[key] != value for key, value in cases[r["case_id"]].items()):
            raise ValueError(f"Run metadata does not match the split manifest for {r['case_id']}.")
    return runs


def windows(path, seed):
    rng = np.random.default_rng(seed + 30000)
    with h5py.File(path, "r") as data:
        version = tuple(int(i) for i in data.attrs["version"])
        if data.attrs["filetype"] != b"track" or version not in {(3, 0), (3, 1)}:
            raise ValueError(f"Unsupported track format {version} at {path}.")
        neutron_code = 0 if version == (3, 0) else 2112
        for history in sorted(data):
            track = data[history]
            offsets = track.attrs["offsets"]
            if (offsets[0] != 0 or offsets[-1] != len(track) or
                    len(offsets) != len(track.attrs["particles"]) + 1):
                raise ValueError(f"Invalid primary/secondary offsets for {path.name} {history}.")
            if int(track.attrs["particles"][0]) != neutron_code:
                continue
            # The final record is usually termination. Exclude it because the
            # forecast is defined for continuing particles.
            eligible_starts = int(offsets[1]) - 1 - (PREFIX + HORIZON) + 1
            if eligible_starts < 1:
                continue
            start = int(rng.integers(eligible_starts))
            states = track[start:start + PREFIX + HORIZON]
            xyz = np.column_stack([states["r"][axis] for axis in "xyz"])
            direction = np.column_stack([states["u"][axis] for axis in "xyz"])
            energy = states["E"]
            if (not np.isfinite(np.c_[xyz, direction, energy, states["time"]]).all() or
                    np.any(energy <= 0) or np.any(np.diff(states["time"]) < 0) or
                    np.any(np.abs(xyz) > BOUNDS_CM + 1e-6)):
                raise ValueError(f"Invalid primary neutron states in {path.name} {history}.")
            if not np.allclose(np.linalg.norm(direction, axis=1), 1.0, atol=1e-6, rtol=0):
                raise ValueError(f"Invalid direction cosine in {path.name} {history}.")
            features = np.column_stack([xyz, np.log10(energy), direction]).astype(np.float32)
            yield history, start, features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = HERE / "data" / ("smoke" if args.smoke else "transport")
    runs = load_runs(root)
    prefix, target, groups, cases, split, enrichment, ids, starts = [], [], [], [], [], [], [], []
    counts = []
    for row in runs:
        track_file = HERE / row["run_directory"] / row["track_file"]
        count = 0
        for history, start, features in windows(track_file, int(row["seed"])):
            prefix.append(features[:PREFIX])
            target.append(features[PREFIX:, :4])
            groups.append(int(row["seed"]))
            cases.append(row["case_id"])
            split.append(row["split"])
            enrichment.append(float(row["enrichment_wt_pct"]))
            ids.append(history)
            starts.append(start)
            count += 1
        if count == 0:
            raise ValueError(f"No eligible source histories in {track_file}.")
        counts.append({"seed": row["seed"], "case_id": row["case_id"], "split": row["split"],
                       "recorded_histories": row["recorded_primary_histories"], "eligible_windows": count})
    output = root / "track_windows.npz"
    temp = output.with_suffix(".tmp")
    with temp.open("wb") as file:
        np.savez_compressed(file, prefix=prefix, target=target, seed=groups, case=cases,
                            split=split, enrichment=enrichment, history=ids, start=starts)
    temp.replace(output)
    with (root / "track_window_counts.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, list(counts[0]))
        writer.writeheader()
        writer.writerows(counts)
    for partition in sorted(set(split)):
        print(partition, sum(p == partition for p in split), "windows")
    print(output)


if __name__ == "__main__":
    main()
