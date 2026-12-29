"""Scores the post-hoc checks against the saved OpenMC references. Needs NumPy and SciPy."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t as student
H = Path(__file__).resolve().parent
R = H.parent                                    # the repository's studies/ folder
V, T = R / "17_VERA_Pin", R / "13_Table_Comparison"
if not V.exists():                              # the author's working layout
    V = R / "17_VERA_Usecase/studies/17_VERA_Pin"
    T = Path.home() / ".codex/worktrees/fluxgan-rebuild/FluxGAN/studies/13_Table_Comparison"
sv, sc = np.load(V / "development_sigma.npz")["sigma"], np.load(T / "development_sigma.npz")["sigma"]
F = np.logspace(-5, np.log10(2e7), 201); low = np.sqrt(F[1:] * F[:-1]) < .0015
VN = ["vera_1B"] + [f"test_{i:02}" for i in range(20)]
CN = {s: [f"{s}_{i:02}" for i in range(n)] for s, n in (("in_range", 40), ("shifted", 30))}


def score(a, r, sig):
    e = 100 * (a["flux"] / r["flux"] - 1)
    big = r["absorb"] / r["absorb"].sum() >= .01
    w = (sig * r["density"]).sum(1); true = r["fission"].sum()
    return dict(flux=np.abs(e).mean(), worst=np.abs(e).max(), absorb=np.abs(100 * (a["absorb"][big] / r["absorb"][big] - 1)).mean(),
                fuelabs=100 * (a["absorb"][0].sum() / r["absorb"][0].sum() - 1), fission=100 * ((a["spectrum"] * w).sum() / true - 1),
                thfuel=e[0, 0], lowflux=a["spectrum"][low].sum() / r["spectrum"][low].sum(),
                lowfis=100 * ((a["spectrum"] * w - r["fission"].sum(1))[low].sum()) / true)


def arm(data, name, cases):
    base, sig = (V / "data", sv) if data == "vera" else (T / "data", sc)
    return [score(np.load(H / "tallies" / f"{data}_{name}_{c}.npz"), np.load(base / f"ref_{c}.npz"), sig) for c in cases]


def mean(rows, k, absolute=False):
    x = np.array([r[k] for r in rows]); return float(np.abs(x).mean() if absolute else x.mean())


print("== pipeline check: rerun frozen ensemble minus saved tallies, largest relative flux difference (%)")
for data, names, base in (("vera", VN, V / "data"), ("cold", CN["in_range"] + CN["shifted"], T / "data")):
    d = max(np.abs(np.load(H / "tallies" / f"{data}_frozen_{c}.npz")["flux"] / np.load(base / f"network_{c}.npz")["flux"] - 1).max() for c in names)
    print("  ", data, round(100 * float(d), 6))
out = {}
print("== VERA pin (signed fuel absorption and fission)")
table = score(np.load(V / "data/interpolated_table_vera_1B.npz"), np.load(V / "data/ref_vera_1B.npz"), sv)
for n in ("frozen", "water", "seed11", "seed12", "seed13", "fine"):
    s = arm("vera", n, ["vera_1B"])[0]; out["pin_" + n] = s
    print(f"  {n:7s} " + "  ".join(f"{k} {s[k]:.2f}" for k in ("flux", "worst", "fuelabs", "fission", "thfuel", "lowflux", "lowfis")))
print("== VERA 20 unseen cells (means; abs of signed fission)")
tab = [score(np.load(V / f"data/interpolated_table_{c}.npz"), np.load(V / f"data/ref_{c}.npz"), sv) for c in VN[1:]]
for n, rows in [("table", tab)] + [(n, arm("vera", n, VN[1:])) for n in ("frozen", "water", "seed11", "seed12", "seed13", "fine")]:
    row = dict(flux=mean(rows, "flux"), absorb=mean(rows, "absorb"), fission=mean(rows, "fission", True), fission_signed=mean(rows, "fission"), thfuel=mean(rows, "thfuel"), lowfis=mean(rows, "lowfis"))
    ok = sum(r["flux"] < 2 and r["worst"] < 6 and abs(r["fuelabs"]) < 2 and abs(r["fission"]) < 2 for r in rows)
    out["cells_" + n] = {**row, "pass_all": ok}
    extra = ""
    if n != "table":
        for k, ab in (("flux", False), ("absorb", False), ("fission", True)):
            d = np.array([(abs(a[k]) if ab else a[k]) - (abs(b[k]) if ab else b[k]) for a, b in zip(rows, tab)])
            h = student.ppf(1 - .05 / 6, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
            out["cells_" + n][k + "_minus_table"] = [float(d.mean()), float(d.mean() - h), float(d.mean() + h)]
            extra += f" | {k}-table {d.mean():+.2f} [{d.mean()-h:+.2f},{d.mean()+h:+.2f}]"
    print(f"  {n:7s} " + " ".join(f"{k} {v:.2f}" for k, v in row.items()) + f" pass {ok}/20" + extra)
print("== cold water (means over cells)")
for s, names in CN.items():
    tab = [score(np.load(T / f"data/interpolated_table_{c}.npz"), np.load(T / f"data/ref_{c}.npz"), sc) for c in names]
    for n, rows in [("table", tab)] + [(n, arm("cold", n, names)) for n in ("frozen", "seed11", "seed12", "seed13", "fine")]:
        row = dict(flux=mean(rows, "flux"), absorb=mean(rows, "absorb"), fission=mean(rows, "fission", True), fission_signed=mean(rows, "fission"), lowflux=mean(rows, "lowflux"), lowfis=mean(rows, "lowfis"))
        out[f"{s}_{n}"] = row
        print(f"  {s:8s} {n:7s} " + " ".join(f"{k} {v:.2f}" for k, v in row.items()))
(H / "results.json").write_text(json.dumps(out, indent=1, default=float))

print("== paired cold-water differences, network arm minus interpolated table, 98.33% t interval (post hoc)")
for s, names in CN.items():
    tab = [score(np.load(T / f"data/interpolated_table_{c}.npz"), np.load(T / f"data/ref_{c}.npz"), sc) for c in names]
    for n in ("frozen", "seed11", "seed12", "seed13", "fine"):
        rows = arm("cold", n, names)
        for k, ab in (("flux", False), ("absorb", False), ("fission", True)):
            d = np.array([(abs(a[k]) if ab else a[k]) - (abs(b[k]) if ab else b[k]) for a, b in zip(rows, tab)])
            h = student.ppf(1 - .05 / 6, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
            out[f"{s}_{n}"][k + "_minus_table"] = [float(d.mean()), float(d.mean() - h), float(d.mean() + h)]
            print(f"  {s:8s} {n:7s} {k:8s} {d.mean():+.2f} [{d.mean()-h:+.2f}, {d.mean()+h:+.2f}]")
(H / "results.json").write_text(json.dumps(out, indent=1, default=float))
