"""Sub-bin edges from training collisions for check 3. Usage: quantiles.py STUDIES17_DIR STUDIES12_DIR OUT.npz"""
import sys
from pathlib import Path
import numpy as np
v17, s12, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(s12))
import datasets
from kernel import Learned, THERMAL, MATERIALS
res = {}
for label, data, model in (("vera", v17 / "data", v17 / "models" / "kernel_{}.pt"), ("cold", s12 / "data", s12 / "results" / "kernel_{}.pt")):
    datasets.ROOT = data
    import pin
    pin.GAP, pin.CLAD = (0.418 - 0.4096, 0.475 - 0.418) if label == "vera" else (0.01, 0.06)
    runs = datasets.runs("train")
    parts = {m: [] for m in MATERIALS}
    from pin import radii, region
    for r in runs:
        t = datasets.tracks(r)
        i = np.flatnonzero((t["event"] == 1))
        le = np.log10(t["e"])
        reg = region(t["x"][i], t["u"][i], np.repeat(radii(r["fuel_radius"])[None], len(i), 0), 1e-8)
        keep = le[i] < THERMAL
        for m in MATERIALS:
            parts[m].append(le[i + 1][keep & (reg == m)])
    for seed in (11, 12, 13):
        edges = Learned.load(str(model).format(seed)).edges
        for m in MATERIALS:
            vals, th = np.concatenate(parts[m]), edges[m][1]
            q = np.empty((len(th) - 1, 17))
            for b in range(len(th) - 1):
                x = vals[(vals >= th[b]) & (vals < th[b + 1])]
                q[b] = np.quantile(x, np.linspace(0, 1, 17)) if len(x) >= 16 else np.linspace(th[b], th[b + 1], 17)
                q[b, 0], q[b, -1] = th[b], th[b + 1]
            res[f"{label}_{seed}_{m}"] = q
    print(label, "runs", len(runs), "thermal collisions", {m: int(sum(map(len, parts[m]))) for m in MATERIALS})
np.savez(out, **res)
