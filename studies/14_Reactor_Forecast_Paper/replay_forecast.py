"""Regenerate and check the Annals forecasting results from the saved run."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
PAPER = HERE / "reference"
STUDY = HERE
IDS = [f"P{i}" for i in range(1, 7)]


def compare_outputs(relative, out):
    saved, replayed = PAPER / relative, out / relative
    expected = {p.name for p in saved.iterdir() if p.is_file()}
    actual = {p.name for p in replayed.iterdir() if p.is_file()}
    if not expected or expected != actual:
        raise SystemExit(f"{relative}: missing {sorted(expected - actual)}, extra {sorted(actual - expected)}")
    return sorted(name for name in actual if (saved / name).read_bytes() != (replayed / name).read_bytes())


def check_saved_hashes():
    macros = (PAPER / "supplement-hashes.tex").read_text()
    digests = {}
    for file, macro in (("lock.json", "HashLockTwo"), ("final.csv", "HashFinalCsv")):
        match = re.search(rf"^\\newcommand\{{\\{macro}\}}\{{\\texttt\{{([a-f0-9]{{64}})\}}\}}$", macros, re.M)
        path = STUDY / "stage6" / file
        if file == "final.csv":
            stream = gzip.open(path.with_suffix(".csv.gz"), "rb")
        else:
            stream = path.open("rb")
        with stream:
            digests[file] = hashlib.file_digest(stream, "sha256").hexdigest()
        if not match or match[1] != digests[file]:
            raise SystemExit(f"{file} does not match the SHA-256 recorded for the supplement.")
    return digests


def check_statistics(report):
    freeze = report["freeze"]
    if (freeze["mismatched"] or not freeze["models_dir_equals_locked"]
            or not freeze["started_lock_sha_matches"] or not all(freeze["copies_identical"].values())
            or len(set(freeze["runs"])) != 1 or len(set(freeze["first_seed"])) != 1):
        raise SystemExit("Frozen inputs, run marker or copies disagree. See independent/results.json.")

    differences = report["difference_from_stored"]
    if list(differences) != IDS:
        raise SystemExit("Expected six independently recomputed contrasts.")
    for pid, diff in differences.items():
        tolerances = dict(ratio=1e-10, lo=1e-10, hi=1e-10, p_rel=1e-8, df=1e-8,
                          se_runs=1e-10, se_seeds=1e-10)
        if (not all(abs(diff[key]) <= tol for key, tol in tolerances.items())
                or not all(diff[key] for key in ("verdict_equal", "runs_equal", "log_line_ratio_interval_verdict"))):
            raise SystemExit(f"{pid} differs from the frozen contrasts or run log. See independent/results.json.")

    log = report["log_table"]
    if log["mismatches"] or log["entries"] != log["keys"]:
        raise SystemExit("Pooled values differ from the run log. See independent/results.json.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new directory for replay outputs (default: a temporary directory)")
    args = parser.parse_args()
    if args.out is None:
        out = Path(tempfile.mkdtemp(prefix="fluxgan-forecast-replay-"))
    else:
        out = args.out.resolve()
        if out.is_relative_to(HERE):
            parser.error("--out must be outside the study folder")
        out.mkdir(parents=True, exist_ok=False)
    print(f"Replay outputs in {out}", flush=True)

    digests = check_saved_hashes()
    env = os.environ.copy()
    env.update(FORECAST_STUDY=str(STUDY), MPLCONFIGDIR=str(out / "mpl"),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with (out / "independent.log").open("w") as log:
        subprocess.run([sys.executable, "-B", str(HERE / "verify.py"), "--out", str(out / "independent")],
                       check=True, env=env, stdout=log)
    report = json.loads((out / "independent" / "results.json").read_text())
    check_statistics(report)

    subprocess.run([sys.executable, "-B", str(HERE / "results_forecast.py"), "--out", str(out)],
                   check=True, env=env)
    tables = compare_outputs("generated/forecast", out)
    figures = compare_outputs("figures/forecast", out)

    summary = dict(locked_files=report["freeze"]["locked"], score_rows=report["rows"]["rows"],
                   final_scores_sha256=digests["final.csv"], lock_sha256=digests["lock.json"],
                   pooled_log_entries=report["log_table"]["entries"],
                   outcomes={r["id"]: r["met"] for r in report["contrasts"]},
                   different_tex_files=tables, different_pdf_files=figures)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if tables:
        raise SystemExit("Regenerated LaTeX differs from the saved manuscript snapshot.")


if __name__ == "__main__":
    main()
