"""Recompute, from the saved tallies and scores only: the fuel-spectrum table, the 20-cell pass counts and the
two hybrid follow-up comparisons. No transport is run. Needs NumPy. Run: python replay.py"""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
V, S = H / "spectra_vera", H / "spectra_shifted"
fold = lambda spec, dens, sig: float((spec[:, None] * sig * dens[None]).sum())

print("== fuel flux error (%) / contribution to derived fission error (points), by energy band")
F = np.logspace(-5, np.log10(2e7), 201); mid = np.sqrt(F[1:] * F[:-1])
E = [0, .0015, .03, .1, .625, 30, 1e4, 1e5, 1e6, 1e9]
for folder, names in ((V, ["vera_1B"]), (S, [f"shifted_{i:02}" for i in range(30)])):
    sig = np.load(folder / "development_sigma.npz")["sigma"]
    for m in ("network", "interpolated_table"):
        a_, r_, c_ = [], [], []
        for n in names:
            r, a = np.load(folder / f"ref_{n}.npz"), np.load(folder / f"{m}_{n}.npz")
            w = (sig * r["density"]).sum(1)
            a_.append(a["spectrum"]); r_.append(r["spectrum"])
            c_.append(100 * (a["spectrum"] * w - r["fission"].sum(1)) / r["fission"].sum())
        print(names[0].split("_")[0], m)
        for lo, hi in zip(E, E[1:]):
            k = (mid >= lo) & (mid < hi)
            flux = 100 * (np.mean([x[k].sum() / y[k].sum() for x, y in zip(a_, r_)]) - 1)
            print(f"   {lo:g}-{hi:g} eV: {flux:+.1f} / {np.mean(c_, 0)[k].sum():+.2f}")

print("== 20 VERA 1B cells meeting every pin mark (marks applied post hoc)")
sig = np.load(V / "development_sigma.npz")["sigma"]
for m in ("interpolated_table", "step_table", "network", "plain_table"):
    ok = 0
    for i in range(20):
        r, a = np.load(V / f"ref_test_{i:02}.npz"), np.load(V / f"{m}_test_{i:02}.npz")
        e = np.abs(100 * (a["flux"] / r["flux"] - 1))
        ok += (e.mean() < 2 and e.max() < 6
               and abs(a["absorb"][0].sum() / r["absorb"][0].sum() - 1) < .02
               and abs(fold(a["spectrum"], r["density"], sig) / r["fission"].sum() - 1) < .02)
    print(f"   {m}: {ok}/20")

def scores(folder, metrics):
    rows = {}
    for f in sorted(folder.glob("*.json")):
        case, arm = f.stem.rsplit("_", 1)[0], None
        for name in ("interpolated_table", "termination+energy", "network", "hybrid"):
            if f.stem.rsplit("_", 1)[0].endswith("_" + name):
                case, arm = f.stem.rsplit("_", 1)[0][:-len(name) - 1], name
        rows.setdefault(arm, {}).setdefault(case, []).append(json.loads(f.read_text()))
    return {arm: {m: np.array([np.mean([r[m] for r in c[k]]) for k in sorted(c)]) for m in metrics} for arm, c in rows.items()}

for title, folder, hyb, metrics in (
        ("1B follow-up, 12 cells", H / "hybrid_1B/fresh", "termination+energy", ("flux_mape", "fuel_thermal_flux", "fuel_absorption", "fission")),
        ("1C (900 K) transfer, 12 cells", H / "hybrid_1C/rollouts", "hybrid", ("flux_mape", "fuel_thermal_flux", "fuel_absorption", "fuel_fission"))):
    s = scores(folder, metrics)
    print("==", title, "(mean over cells of |two-repeat mean|, %)")
    for arm in s:
        print("  ", arm, {m: round(float(np.abs(s[arm][m]).mean()), 3) for m in metrics})
    print("   hybrid minus interpolated table:", {m: round(float((np.abs(s[hyb][m]) - np.abs(s["interpolated_table"][m])).mean()), 3) for m in metrics})
