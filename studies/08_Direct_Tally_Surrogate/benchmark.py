"""Lock the calibration decisions, then score fresh test cases and compute break-even."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
from time import process_time

import joblib
import numpy as np
import sklearn
from scipy.stats import beta, t
from threadpoolctl import threadpool_limits

from simulate import INPUTS, PROTOCOL, ROOT, TARGETS, digest, write_json
from surrogate import TallySurrogate

DIRECT_BUDGETS = ["direct_12k", "direct_36k", "direct_72k"]
REPEATS = PROTOCOL["budgets"]["reference"]["repeats"]
TOLERANCES = PROTOCOL["tolerances_pct"]
PASS_FRACTION = PROTOCOL["required_case_pass_fraction"]
MAX_FAIL_ALPHA = PROTOCOL["gate_alpha"]
REFERENCE_T = float(t.ppf(
    1 - PROTOCOL["reference_familywise_alpha"] / (2 * len(TARGETS)),
    PROTOCOL["budgets"]["reference"]["active_batches"] - 1,
))


class FreshData:
    def __init__(self, directory):
        self.directory = directory
        self.manifest_path = directory / "cases.json"
        cases = json.loads(self.manifest_path.read_text())
        provenance = json.loads((directory / "provenance.json").read_text())
        if (provenance["smoke"] or provenance["protocol_sha256"] != digest(ROOT / "protocol.json")
                or provenance["case_manifest_sha256"] != sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()):
            raise ValueError("Manifest and transport provenance do not match the full benchmark.")
        self.cases = {case["id"]: case for case in cases}
        self.jobs = {(job["id"], job["budget"], job["repetition"]): job
                     for job in json.loads((directory / "jobs.json").read_text())}
        self.used_files = {}

    def cases_for(self, split):
        return [case for case in self.cases.values() if case["split"] == split]

    def read(self, case, budget, repetition=1):
        path = self.directory / "runs" / case["id"] / f"{budget}_{repetition}" / "result.json"
        content = path.read_bytes()
        result = json.loads(content)
        expected = self.jobs[(case["id"], budget, repetition)]
        settings = PROTOCOL["budgets"][budget]
        if (any(result[key] != expected[key] for key in expected) or result["split"] != case["split"]
                or result["active_histories"] != settings["active_batches"] * settings["particles"]
                or result["inactive_histories"] != PROTOCOL["inactive_batches"] * settings["particles"]):
            raise ValueError(f"Run does not match the manifest in {path}")
        self.used_files[str(path.relative_to(self.directory))] = sha256(content).hexdigest()
        return result


def values(row, key="targets"):
    return np.array([row[key][target] for target in TARGETS])


def features(cases):
    return np.array([[case[name] for name in INPUTS] for case in cases])


def reference(data, case):
    runs = [data.read(case, "reference", repetition) for repetition in range(1, REPEATS + 1)]
    means = np.array([values(run) for run in runs])
    errors = np.array([values(run, "se") for run in runs])
    mean = means.mean(axis=0)
    se = np.linalg.norm(errors, axis=0) / REPEATS
    run_agreement_z = np.abs(means[0] - means[1]) / np.linalg.norm(errors, axis=0)
    return mean, se, run_agreement_z, sum(run["query_cpu_s"] for run in runs)


def error_components(prediction, mean, se):
    half_width = REFERENCE_T * se
    lo, hi = mean - half_width, mean + half_width
    if np.any(lo <= 0):
        raise ValueError("Reference interval contains a non-positive tally.")
    low_error = np.abs(prediction / lo - 1)
    high_error = np.abs(prediction / hi - 1)
    point_error = np.abs(prediction / mean - 1)
    worst_error = np.maximum(low_error, high_error)
    best_error = np.where((lo <= prediction) & (prediction <= hi), 0., np.minimum(low_error, high_error))
    return point_error, worst_error, best_error


def pass_fraction(errors, tolerance):
    return np.mean(np.array(errors) <= tolerance).item()


def code_hashes():
    names = ("benchmark.py", "surrogate.py", "protocol.json")
    return {name: digest(ROOT / name) for name in names}


def lock_model(data, output):
    lock_path = output / "model_lock.json"
    if lock_path.exists():
        raise FileExistsError(f"{lock_path} already exists. Use a new output folder for another fit.")
    training_cases = data.cases_for("train")
    calibration_cases = data.cases_for("calibration")
    train_rows = [data.read(case, "train") for case in training_cases]
    start = process_time()
    surrogate = TallySurrogate.fit(
        np.array(PROTOCOL["interior_bounds"]), features(training_cases),
        np.array([values(row) for row in train_rows]), np.array([values(row, "se") for row in train_rows]),
    )
    fit_cpu_s = process_time() - start

    ref_rows = [reference(data, case) for case in calibration_cases]
    direct = {budget: [data.read(case, budget) for case in calibration_cases] for budget in DIRECT_BUDGETS}
    start = process_time()
    ref_mean = np.array([row[0] for row in ref_rows])
    ref_se = np.array([row[1] for row in ref_rows])
    mean, std = surrogate.predict_log(features(calibration_cases))
    distance = np.maximum(
        np.abs(mean - np.log(ref_mean - REFERENCE_T * ref_se)),
        np.abs(mean - np.log(ref_mean + REFERENCE_T * ref_se)),
    )
    scores = np.max(distance / std, axis=1)
    index = math.ceil((len(scores) + 1) * (1 - MAX_FAIL_ALPHA))
    multiplier = float(np.sort(scores)[index - 1])
    direct_errors = {budget: [
        error_components(values(row), mean, se)[1].max().item()
        for row, (mean, se, *_) in zip(rows, ref_rows)
    ] for budget, rows in direct.items()}
    direct_cpu_s = {
        budget: statistics.mean(row["query_cpu_s"] for row in rows) for budget, rows in direct.items()
    }
    calibration = {}
    for percent in TOLERANCES:
        tolerance = percent / 100
        fractions = {budget: pass_fraction(errors, tolerance) for budget, errors in direct_errors.items()}
        eligible = [budget for budget in DIRECT_BUDGETS if fractions[budget] >= PASS_FRACTION]
        calibration[str(percent)] = {
            "direct_pass_fractions": fractions,
            "selected_direct": min(eligible, key=direct_cpu_s.get) if eligible else None,
            "surrogate_accept_fraction": np.mean(np.expm1(multiplier * std).max(axis=1) <= tolerance).item(),
        }
    calibration_cpu_s = process_time() - start
    model_path = output / "surrogate.joblib"
    joblib.dump(surrogate, model_path)
    write_json(lock_path, {
        "code_sha256": code_hashes(),
        "surrogate_sha256": digest(model_path),
        "cases_sha256": digest(data.manifest_path),
        "training_and_calibration_run_sha256": data.used_files,
        "sklearn_version": sklearn.__version__,
        "fitted_kernels": [str(model.kernel_) for model in surrogate.models],
        "gate_multiplier": multiplier,
        "reference_t_critical": REFERENCE_T,
        "training_openmc_cpu_s": sum(row["query_cpu_s"] for row in train_rows),
        "calibration_reference_openmc_cpu_s": sum(row[3] for row in ref_rows),
        "calibration_direct_openmc_cpu_s": sum(row["query_cpu_s"] for rows in direct.values() for row in rows),
        "fit_cpu_s": fit_cpu_s,
        "calibration_cpu_s": calibration_cpu_s,
        "calibration": calibration,
    })
    print(json.dumps(calibration, indent=2))


def cp_interval(successes, count):
    if count == 0:
        return None, None
    lo = beta.ppf(0.025, successes, count - successes + 1) if successes else 0.
    hi = beta.ppf(0.975, successes + 1, count - successes) if successes < count else 1.
    return float(lo), float(hi)


def metrics(rows, tolerance, prefix):
    flags = [row[f"{prefix}_conservative_pct"] <= tolerance for row in rows]
    point = [row[f"{prefix}_point_pct"] <= tolerance for row in rows]
    fails = [row[f"{prefix}_best_possible_pct"] > tolerance for row in rows]
    lo, hi = cp_interval(sum(flags), len(rows))
    return {
        "conservative_within": sum(flags),
        "point_within": sum(point),
        "conservative_outside": sum(fails),
        "unresolved": len(rows) - sum(flags) - sum(fails),
        "pass_fraction": sum(flags) / len(rows) if rows else None,
        "pass_ci95_low": lo,
        "pass_ci95_high": hi,
        "max_point_error_pct": max((row[f"{prefix}_point_pct"] for row in rows), default=None),
    }


def serialize_errors(prediction, mean, se, prefix):
    point, conservative, best = error_components(prediction, mean, se)
    return {
        f"{prefix}_point_pct": 100 * point.max().item(),
        f"{prefix}_conservative_pct": 100 * conservative.max().item(),
        f"{prefix}_best_possible_pct": 100 * best.max().item(),
        **{f"{prefix}_{k}_value": v for k, v in zip(TARGETS, prediction.tolist())},
        **{f"{prefix}_{k}_point_pct": 100 * v for k, v in zip(TARGETS, point.tolist())},
    }


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows(rows)


def inference_cpu_s(surrogate, inputs, multiplier, tolerance):
    timings = []
    for _ in range(7):
        start = process_time()
        for _ in range(15):
            for row in inputs:
                surrogate.decide(row, multiplier, tolerance)
        timings.append((process_time() - start) / (15 * len(inputs)))
    return statistics.median(timings)


def evaluate(data, output):
    lock = json.loads((output / "model_lock.json").read_text())
    model_path = output / "surrogate.joblib"
    if (lock["code_sha256"] != code_hashes() or lock["surrogate_sha256"] != digest(model_path)
            or lock["cases_sha256"] != digest(data.manifest_path) or lock["sklearn_version"] != sklearn.__version__):
        raise ValueError("Code, fitted model, manifest or software changed since calibration.")
    for name, checksum in lock["training_and_calibration_run_sha256"].items():
        if digest(data.directory / name) != checksum:
            raise ValueError(f"Training or calibration data changed since locking: {name}")
    surrogate = joblib.load(model_path)
    cases = [*data.cases_for("interior"), *data.cases_for("shifted")]
    multiplier = lock["gate_multiplier"]
    fixed_cost = sum(lock[key] for key in (
        "training_openmc_cpu_s", "calibration_reference_openmc_cpu_s",
        "calibration_direct_openmc_cpu_s", "fit_cpu_s", "calibration_cpu_s",
    ))
    test_rows = []
    diagnostics = []
    surrogate_only = []
    for case, inputs in zip(cases, features(cases)):
        mean, se, agreement_z, ref_cost = reference(data, case)
        diagnostics.append({
            **case, "reference_cpu_s": ref_cost,
            "max_reference_seed_difference_z": agreement_z.max().item(),
            **dict(zip((f"{key}_reference" for key in TARGETS), mean.tolist())),
            **dict(zip((f"{key}_reference_se" for key in TARGETS), se.tolist())),
            **dict(zip((f"{key}_reference_seed_difference_z" for key in TARGETS), agreement_z.tolist())),
        })
        if case["split"] == "interior":
            log_prediction, std = surrogate.predict_log(inputs)
            surrogate_only.append({
                **case,
                "gate_bound_pct": 100 * np.expm1(multiplier * std).max().item(),
                **serialize_errors(np.exp(log_prediction[0]), mean, se, "surrogate"),
            })
        for budget in DIRECT_BUDGETS:
            direct = data.read(case, budget)
            direct_values = values(direct)
            direct_errors = serialize_errors(direct_values, mean, se, "direct")
            for percent in TOLERANCES:
                prediction, gate_bound, gate = surrogate.decide(inputs, multiplier, percent / 100)
                hybrid_values = direct_values if prediction is None else prediction
                test_rows.append({
                    **case, "tolerance_pct": percent, "budget": budget,
                    "selected_on_calibration": lock["calibration"][str(percent)]["selected_direct"] == budget,
                    "gate": gate, "gate_bound_pct": 100 * gate_bound if gate_bound is not None else None,
                    "direct_cpu_s": direct["query_cpu_s"],
                    "direct_process_wall_s": direct["process_wall_s"],
                    "fallback_cpu_s": direct["query_cpu_s"] if prediction is None else 0.,
                    **direct_errors, **serialize_errors(hybrid_values, mean, se, "hybrid"),
                })

    comparison = []
    for scope in ("interior", "shifted", "combined"):
        scope_cases = [case for case in cases if scope == "combined" or case["split"] == scope]
        inputs = features(scope_cases)
        for percent in TOLERANCES:
            gate_cpu = inference_cpu_s(surrogate, inputs, multiplier, percent / 100)
            for budget in DIRECT_BUDGETS:
                rows = [row for row in test_rows if (scope == "combined" or row["split"] == scope)
                        and row["tolerance_pct"] == percent and row["budget"] == budget]
                direct = metrics(rows, percent, "direct")
                hybrid = metrics(rows, percent, "hybrid")
                accepted = metrics([row for row in rows if row["gate"] == "accepted"], percent, "hybrid")
                if scope == "combined":
                    for m in (direct, hybrid):
                        m["pass_ci95_low"] = m["pass_ci95_high"] = None
                if scope == "shifted":
                    accepted["pass_ci95_low"] = accepted["pass_ci95_high"] = None
                direct_cpu = statistics.mean(row["direct_cpu_s"] for row in rows)
                hybrid_cpu = gate_cpu + statistics.mean(row["fallback_cpu_s"] for row in rows)
                saving = direct_cpu - hybrid_cpu
                qualified = direct["pass_fraction"] >= PASS_FRACTION and hybrid["pass_fraction"] >= PASS_FRACTION
                comparison.append({
                    "scope": scope, "num_cases": len(rows), "tolerance_pct": percent, "budget": budget,
                    "selected_on_calibration": rows[0]["selected_on_calibration"],
                    "accept_count": sum(row["gate"] == "accepted" for row in rows),
                    "qualified_same_tolerance": qualified,
                    "direct_cpu_s_per_query": direct_cpu, "hybrid_cpu_s_per_query": hybrid_cpu,
                    "gate_cpu_s_per_query": gate_cpu, "fixed_cpu_s": fixed_cost,
                    "cpu_saved_per_query_s": saving,
                    "steady_state_cpu_speedup": direct_cpu / hybrid_cpu,
                    "first_cpu_saving_query": math.floor(fixed_cost / saving) + 1 if saving > 0 and qualified else None,
                    **{f"{kind}_{key}": value for kind, m in (
                        ("direct", direct), ("hybrid", hybrid), ("accepted", accepted)
                    ) for key, value in m.items()},
                })
    write_csv(output / "case_results.csv", test_rows)
    write_csv(output / "surrogate_predictions.csv", surrogate_only)
    write_csv(output / "reference_diagnostics.csv", diagnostics)
    write_csv(output / "compute_comparison.csv", comparison)
    write_json(output / "evaluation_provenance.json", {
        "surrogate_sha256": digest(model_path),
        "model_lock_sha256": digest(output / "model_lock.json"),
        "heldout_run_sha256": data.used_files,
        "test_reference_cpu_s": sum(row["reference_cpu_s"] for row in diagnostics),
    })
    summary = [row for row in comparison if row["selected_on_calibration"]]
    for row in summary:
        print(f"{row['scope']:8} {row['tolerance_pct']}% {row['budget']} "
              f"direct {row['direct_conservative_within']}/{row['num_cases']}  "
              f"hybrid {row['hybrid_conservative_within']}/{row['num_cases']}  "
              f"accepted {row['accept_count']}  "
              f"break-even query {row['first_cpu_saving_query']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["fit", "evaluate"])
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        data = FreshData(args.data)
        (lock_model if args.phase == "fit" else evaluate)(data, args.output)


if __name__ == "__main__":
    main()
