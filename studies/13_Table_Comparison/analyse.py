"""Per-cell errors, paired differences and the pre-specified criteria. `--set pilot` uses development cells."""
import argparse
import json

import numpy as np
from scipy.stats import t as student

from common import *

MARGIN = 0.25                        # percentage points

def cell_errors(folder, cases, sigma_for):
    """errors[model][quantity] -> one value per cell, in percent."""
    out = {m: {"flux": [], "flux_worst": [], "absorb": [], "fission": [], "flux_bins": []} for m in MODELS}
    noise, fold = [], []
    for c in cases:
        ref = np.load(folder / f"ref_{c['case']}.npz")
        sigma = sigma_for(c)
        big = ref["absorb"] / ref["absorb"].sum() >= .01     # absorption bins holding at least 1% of absorptions
        true_f = ref["fission"].sum()
        fold.append(100 * (fission_rate(ref["spectrum"], sigma, ref["density"]) / true_f - 1))
        noise.append(100 * np.sqrt(2 / np.pi) * np.mean(ref["flux_se"] / ref["flux"]))
        for m in MODELS:
            r = np.load(folder / f"{m.replace(' ', '_')}_{c['case']}.npz")
            e = 100 * (r["flux"] / ref["flux"] - 1)
            a = 100 * (r["absorb"][big] / ref["absorb"][big] - 1)
            o = out[m]
            o["flux"].append(np.abs(e).mean()); o["flux_worst"].append(np.abs(e).max()); o["flux_bins"].append(e)
            o["absorb"].append(np.abs(a).mean())
            o["fission"].append(abs(100 * (fission_rate(r["spectrum"], sigma, ref["density"]) / true_f - 1)))
    return {m: {k: np.array(v) for k, v in o.items()} for m, o in out.items()}, np.array(noise), np.array(fold)


def interval(d, level):
    d = np.asarray(d)
    se = d.std(ddof=1) / np.sqrt(len(d))
    q = student.ppf(.5 + level / 2, len(d) - 1)
    return float(d.mean()), float(d.mean() - q * se), float(d.mean() + q * se), float(d.std(ddof=1))


def verdict(lo, hi):
    v = []
    if hi < 0:
        v.append("network better")
    if lo > 0:
        v.append("table better")
    if lo >= -MARGIN and hi <= MARGIN:
        v.append("equivalent")
    return " and ".join(v) or "unresolved"


def summary(folder, cases, sigma_for, label):
    E, noise, fold = cell_errors(folder, cases, sigma_for)
    print(f"\n{label}: {len(cases)} cells; Monte Carlo floor about {noise.mean():.2f}% flux; fission folding error {np.abs(fold).mean():.2f}%")
    print(f"{'':20s}{'flux mean':>10s}{'worst bin':>10s}{'absorption':>11s}{'fission*':>9s}")
    res = {"cells": len(cases), "noise_flux_percent": float(noise.mean()), "folding_error_percent": float(np.abs(fold).mean()), "models": {}, "paired": []}
    for m in MODELS:
        row = {"flux": float(E[m]["flux"].mean()), "flux_worst": float(E[m]["flux_worst"].max()), "absorb": float(E[m]["absorb"].mean()),
               "fission": float(E[m]["fission"].mean()), "flux_by_group": np.abs(E[m]["flux_bins"]).mean((0, 1)).tolist(),
               "per_cell": {q: E[m][q].tolist() for q in ("flux", "absorb", "fission")}}
        res["models"][m] = row
        print(f"{m:20s}{row['flux']:10.2f}{row['flux_worst']:10.2f}{row['absorb']:11.2f}{row['fission']:9.2f}")
    for other, level in (("interpolated table", 1 - .05 / 3), ("step table", .95)):
        for q in ("flux", "absorb", "fission"):
            mean, lo, hi, sd = interval(E["network"][q] - E[other][q], level)
            r = {"other": other, "quantity": q, "mean": mean, "low": lo, "high": hi, "level": level, "cell_sd": sd}
            if other == "interpolated table":
                r["verdict"] = verdict(lo, hi)
            res["paired"].append(r)
            print(f"network minus {other:18s} {q:8s} {mean:+.3f} [{lo:+.3f}, {hi:+.3f}]  {r.get('verdict', '')}")
    return res


def criteria(inside, shifted):
    n = inside["models"]["network"]
    step = next(r for r in inside["paired"] if r["other"] == "step table" and r["quantity"] == "flux")
    return {"S1 in-range flux mean < 2% and worst < 6%": bool(n["flux"] < 2 and n["flux_worst"] < 6),
            "S2 lower flux error than the step table": bool(step["high"] < 0),
            "S3 shifted flux mean < 3%": bool(shifted["models"]["network"]["flux"] < 3)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--set", choices=("pilot", "test"), default="pilot")
    a = p.parse_args()
    if a.set == "pilot":
        folder, cases = HERE / "work", datasets.runs("develop")
        refs = {c["case"]: dict(np.load(folder / f"ref_{c['case']}.npz")) for c in cases}
        loo = lambda c: cross_sections_from([v for k, v in refs.items() if k != c["case"]])   # never the cell being scored
        summary(folder, cases, loo, "Development cells (already used; for expectations only)")
        return
    lock = json.loads((HERE / "lock.json").read_text())
    sigma = np.load(HERE / "development_sigma.npz")["sigma"]
    out = {}
    for name, label in (("in_range", "PRIMARY: unseen in-range cells"), ("shifted", "SECONDARY: unseen shifted-geometry cells")):
        out[name] = summary(HERE / "data", [c for c in lock["cells"] if c["set"] == name], lambda c: sigma, label)
    out["criteria"] = criteria(out["in_range"], out["shifted"])
    for k, v in out["criteria"].items():
        print("MET    " if v else "NOT MET", k)
    (HERE / "results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
