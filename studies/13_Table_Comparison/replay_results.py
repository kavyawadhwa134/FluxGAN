"""Recompute the locked table comparison and report saved reaction-rate and bias diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
MODELS = ("network", "plain table", "step table", "interpolated table")
QUANTITIES = ("flux", "absorb", "fission")
SPLITS = {"in_range": 40, "shifted": 30}
MATERIALS = ("fuel", "cladding", "water")
GROUPS = ("thermal", "epithermal", "fast")


def load_npz(path):
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def verify_manifest():
    expected = json.loads((ROOT / "replay-inputs.sha256.json").read_text())
    for name, digest in expected.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Saved input hash mismatch: {name}")
    return len(expected)


def verdict(low, high):
    claims = []
    if high < 0:
        claims.append("network better")
    if low > 0:
        claims.append("table better")
    if low >= -0.25 and high <= 0.25:
        claims.append("equivalent")
    return " and ".join(claims) or "unresolved"


def fission(spectrum, sigma, density):
    return float(np.sum(spectrum[:, None] * sigma * density))


def compare(actual, expected, name):
    if not np.allclose(actual, expected, rtol=1e-12, atol=1e-12):
        raise ValueError(f"{name} differs from the saved summary")


def evaluate(cases, sigma, recorded):
    per_cell = {m: {q: [] for q in QUANTITIES} for m in MODELS}
    worst = {m: [] for m in MODELS}
    rates, thermal = {m: [] for m in MODELS}, {m: [] for m in MODELS}
    for case in cases:
        code = case["case"]
        ref = load_npz(ROOT / "data" / f"ref_{code}.npz")
        true_f = float(ref["fission"].sum())
        important = ref["absorb"] / ref["absorb"].sum() >= 0.01
        for model in MODELS:
            pred = load_npz(ROOT / "data" / f"{model.replace(' ', '_')}_{code}.npz")
            flux = 100 * (pred["flux"] / ref["flux"] - 1)
            fission_est = fission(pred["spectrum"], sigma, ref["density"])
            metrics = per_cell[model]
            metrics["flux"].append(float(np.abs(flux).mean()))
            worst[model].append(float(np.abs(flux).max()))
            metrics["absorb"].append(float(np.abs(100 * (pred["absorb"][important] / ref["absorb"][important] - 1)).mean()))
            metrics["fission"].append(abs(100 * (fission_est / true_f - 1)))
            thermal[model].append((case["enrichment"], float(flux[0, 0])))
            rates[model].append((pred["absorb"] - ref["absorb"], fission_est - true_f))

    for model, metrics in per_cell.items():
        compare(max(worst[model]), recorded["models"][model]["flux_worst"], f"{model} worst flux bin")
        for quantity, values in metrics.items():
            stored = recorded["models"][model]
            compare(values, stored["per_cell"][quantity], f"{model} per-cell {quantity}")
            compare(np.mean(values), stored[quantity], f"{model} mean {quantity}")

    paired = []
    for contrast in recorded["paired"]:
        q, other, level = (contrast[k] for k in ("quantity", "other", "level"))
        difference = np.asarray(per_cell["network"][q]) - per_cell[other][q]
        mean, sd = float(difference.mean()), float(difference.std(ddof=1))
        half = float(t.ppf((1 + level) / 2, len(cases) - 1)) * sd / np.sqrt(len(cases))
        low, high = map(float, (mean - half, mean + half))
        compare((mean, low, high, sd), [contrast[k] for k in ("mean", "low", "high", "cell_sd")], f"{other} {q} interval")
        row = dict(other=other, quantity=q, difference_pp=mean, low=low, high=high)
        if "verdict" in contrast:
            row["verdict"] = verdict(low, high)
            if row["verdict"] != contrast["verdict"]:
                raise ValueError(f"{other} {q} decision differs from the lock")
        paired.append(row)

    reaction_rates = {}
    for model, values in rates.items():
        absorb = np.stack([a for a, _ in values])
        fission_error = [f for _, f in values]
        reaction_rates[model] = {
            "absorption_mean_signed_per_source": absorb.mean(axis=0).tolist(),
            "absorption_mean_absolute_per_source": np.abs(absorb).mean(axis=0).tolist(),
            "fuel_total_absorption_mean_absolute_per_source": float(np.abs(absorb[:, 0, :].sum(axis=1)).mean()),
            "derived_fission_mean_absolute_per_source": float(np.abs(fission_error).mean()),
        }
    return dict(cells=len(cases), paired=paired, reaction_rates=reaction_rates, thermal_fuel_flux_percent=thermal,
                network_flux_mape=float(np.mean(per_cell["network"]["flux"])),
                network_worst_flux_error=max(worst["network"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    files = verify_manifest()
    lock = json.loads((ROOT / "lock.json").read_text())
    recorded = json.loads((ROOT / "results.json").read_text())
    sigma = load_npz(ROOT / "development_sigma.npz")["sigma"]
    report = {}
    for split, count in SPLITS.items():
        cases = [case for case in lock["cells"] if case["set"] == split]
        if len(cases) != count or len({case["case"] for case in cases}) != count:
            raise ValueError(f"Unexpected {split} cell manifest")
        report[split] = evaluate(cases, sigma, recorded[split])
    inside, shifted = (report[split] for split in SPLITS)
    step = next(c for c in inside["paired"] if c["other"] == "step table" and c["quantity"] == "flux")
    checks = (inside["network_flux_mape"] < 2 and inside["network_worst_flux_error"] < 6,
              step["high"] < 0, shifted["network_flux_mape"] < 3)
    criteria = dict(zip(recorded["criteria"], checks, strict=True))
    if criteria != recorded["criteria"]:
        raise ValueError("Secondary criteria differ from the saved decisions")
    print(json.dumps(dict(verified_files=files, materials=MATERIALS, energy_groups=GROUPS,
                          criteria=criteria, **report), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
