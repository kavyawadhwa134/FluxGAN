"""Rebuild the saved neutron-track results and check the five locked claims."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
HOLDOUTS = ("holdout", "holdout_shift")
MODELS = {
    "openmc restart": "OpenMC restart",
    "structured": "Structured network",
    "resampler by enrichment": "Resampling table by enrichment",
    "resampler": "Resampling table",
    "raymlp": "Network with ray-traced points",
    "lstm": "LSTM",
    "ray trace": "Ray trace, no collisions",
    "persistence": "Persistence",
}


def load(path):
    return json.loads((HERE / path).read_text())


def verify_hashes(expected):
    for path, digest in expected.items():
        actual = hashlib.sha256((HERE / path).read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError(f"{path} differs from its recorded SHA-256")


def check_close(actual, saved, label):
    if not math.isclose(actual, saved, abs_tol=1e-11, rel_tol=1e-12):
        raise ValueError(f"{label}: recomputed {actual}, saved {saved}")


def flux_bins(values, cells):
    if len(values) != cells or any(len(cell) != 3 or any(len(row) != 3 for row in cell) for cell in values):
        raise ValueError("Expected three materials and three energy groups for every cell")
    return [value for cell in values for row in cell for value in row]


def summarize(split):
    saved = load(f"results/evaluation_{split}.json")
    cases = load(f"results/cases/{split}.json")["runs"]
    if saved["set"] != split or [r["case"] for r in cases] != [f"{split}_{i:02d}" for i in range(len(cases))]:
        raise ValueError(f"{split}: saved cell order does not match the case manifest")

    forecast = saved["forecast"]
    counts = forecast["windows_by_collisions"]
    origins = forecast["origins"]
    if len(counts) != 4 or any(n < 0 for n in counts) or sum(counts) != origins or origins <= 0:
        raise ValueError(f"{split}: invalid forecast origin counts")
    ref = flux_bins(saved["tally"]["openmc"]["flux"], len(cases))
    if any(not math.isfinite(x) or x <= 0 for x in ref):
        raise ValueError(f"{split}: invalid OpenMC reference flux")
    models = {}
    for name in MODELS:
        model = forecast["models"][name]
        score = math.fsum(n * model["by_collisions"][str(i)] for i, n in enumerate(counts) if n) / origins
        check_close(score, model["energy_score"], f"{split}/{name} fair energy score")
        row = {"energy_score": score}

        if name in saved["tally"]:
            tally = saved["tally"][name]
            flux = flux_bins(tally["flux"], len(cases))
            errors = [100 * (x / y - 1) for x, y in zip(flux, ref)]
            for actual, recorded in zip(errors, flux_bins(tally["percent_error"], len(cases))):
                check_close(actual, recorded, f"{split}/{name} cell-bin error")
            absolute = list(map(abs, errors))
            row.update(mean_absolute_percent_error=mean(absolute), worst_percent_error=max(absolute))
            for key in ("mean_absolute_percent_error", "worst_percent_error"):
                check_close(row[key], tally[key], f"{split}/{name} {key}")
        models[name] = row
    return {"cells": len(cases), "origins": origins, "models": models}


def check_claims(summaries, lock):
    inside, shifted = (summaries[split]["models"] for split in HOLDOUTS)
    oracle = [s["structured"]["energy_score"] - s["openmc restart"]["energy_score"] for s in (inside, shifted)]
    lstm = [s["lstm"]["energy_score"] - s["structured"]["energy_score"] for s in (inside, shifted)]
    mape = "mean_absolute_percent_error"
    inside_mean = inside["structured"][mape]
    inside_worst = inside["structured"]["worst_percent_error"]
    baseline_mean = inside["resampler by enrichment"][mape]
    shifted_mean = shifted["structured"][mape]
    checks = [(all(abs(gap) <= 0.002 for gap in oracle), oracle),
              (all(gap >= 0.01 for gap in lstm), lstm),
              (inside_mean < 2 and inside_worst < 6, [inside_mean, inside_worst]),
              (inside_mean < baseline_mean, [baseline_mean]),
              (shifted_mean < 3, [shifted_mean])]
    saved = load("results/holdout_claims.json")
    if len(saved) != len(checks) or len(lock["claims"]) != len(checks):
        raise ValueError("Expected five frozen claims and five saved decisions")
    for i, ((passed, values), record) in enumerate(zip(checks, saved), 1):
        if passed != record["passed"] or len(values) != len(record["values"]):
            raise ValueError(f"Claim {i} differs from the saved decision")
        for actual, recorded in zip(values, record["values"]):
            check_close(actual, recorded, f"claim {i}")
    return [{"claim": claim, "passed": passed, "values": values}
            for claim, (passed, values) in zip(lock["claims"], checks)]


def print_table(report):
    print(f"Verified {report['locked_files']} frozen files and {report['saved_inputs']} replay inputs.")
    for split, result in report["holdouts"].items():
        print(f"{split}: {result['cells']} cells, {result['origins']} forecast origins")
    print("\n| Model | In-range score | In-range flux mean / worst | Shifted score | Shifted flux mean / worst |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for key, label in MODELS.items():
        columns = []
        for split in HOLDOUTS:
            row = report["holdouts"][split]["models"][key]
            columns.append(f"{row['energy_score']:.4f}")
            if "mean_absolute_percent_error" in row:
                columns.append(f"{row['mean_absolute_percent_error']:.2f}% / {row['worst_percent_error']:.1f}%")
            else:
                columns.append("reference" if key == "openmc restart" else "—")
        print("| " + " | ".join([label, *columns]) + " |")
    for i, result in enumerate(report["claims"], 1):
        verdict = "passed" if result["passed"] else "did not pass"
        print(f"\n{i}. {result['claim']} **{verdict}**")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="write the report as JSON to stdout")
    args = parser.parse_args()
    try:
        inputs = load("results/replay-inputs.sha256.json")
        verify_hashes(inputs)
        lock = load("results/lock.json")
        verify_hashes(lock["sha256"])
        summaries = {split: summarize(split) for split in HOLDOUTS}
        report = dict(locked_files=len(lock["sha256"]), saved_inputs=len(inputs),
                      holdouts=summaries, claims=check_claims(summaries, lock))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Replay failed: {error}\n")
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print_table(report)


if __name__ == "__main__":
    main()
