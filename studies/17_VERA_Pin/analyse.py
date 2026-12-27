"""Errors against the OpenMC references and the criteria of PROTOCOL.md."""
import json

import numpy as np
from scipy.stats import t as student

import vera

MARGIN = 0.25
MODELS = ("network", "interpolated table", "step table", "plain table", "original network", "original table")


def errors(model, case, sigma):
    ref = np.load(vera.DATA / f"ref_{case}.npz")
    r = np.load(vera.DATA / f"{model.replace(' ', '_')}_{case}.npz")
    e = 100 * (r["flux"] / ref["flux"] - 1)
    big = ref["absorb"] / ref["absorb"].sum() >= .01
    true_f = ref["fission"].sum()
    fission = float((r["spectrum"][:, None] * sigma * ref["density"][None]).sum())
    return {"flux": float(np.abs(e).mean()), "worst": float(np.abs(e).max()),
            "absorb": float(np.abs(100 * (r["absorb"][big] / ref["absorb"][big] - 1)).mean()),
            "fuel_absorb": float(100 * (r["absorb"][0].sum() / ref["absorb"][0].sum() - 1)),
            "fission": float(100 * (fission / true_f - 1)), "signed_flux": e.tolist(),
            "noise": float(100 * np.sqrt(2 / np.pi) * np.mean(ref["flux_se"] / ref["flux"])),
            "seconds": float(r["seconds"])}


def main():
    lock = json.loads((vera.HERE / "lock.json").read_text())
    sigma = np.load(vera.HERE / "development_sigma.npz")["sigma"]
    out = {"vera": {}, "test": {}, "paired": []}
    for c in lock["cells"]["vera"]:
        out["vera"][c["state"]] = {m: errors(m, c["case"], sigma) for m in MODELS
                                   if (vera.DATA / f"{m.replace(' ', '_')}_{c['case']}.npz").exists()}
        print(f"\nVERA {c['state']}" + ("  (training state)" if c["state"] == "1B" else "  (not trained on)"))
        print(f"{'':20s}{'flux':>7s}{'worst':>7s}{'absorb':>8s}{'fuel abs':>9s}{'fission':>8s}")
        for m, v in out["vera"][c["state"]].items():
            print(f"{m:20s}{v['flux']:7.2f}{v['worst']:7.2f}{v['absorb']:8.2f}{v['fuel_absorb']:+9.2f}{v['fission']:+8.2f}")
    cells = lock["cells"]["test"]
    E = {m: [errors(m, c["case"], sigma) for c in cells] for m in MODELS[:4]}
    print(f"\nUnseen cells at the training state: {len(cells)}")
    for m in MODELS[:4]:
        row = {q: float(np.mean([v[q] for v in E[m]])) for q in ("flux", "absorb")}
        row["fission"] = float(np.mean([abs(v["fission"]) for v in E[m]]))
        row["worst"] = float(max(v["worst"] for v in E[m]))
        out["test"][m] = {**row, "per_cell": {q: [v[q] for v in E[m]] for q in ("flux", "absorb", "fission")}}
        print(f"{m:20s}" + "".join(f"  {q} {row[q]:.2f}" for q in ("flux", "worst", "absorb", "fission")))
    for other, level in (("interpolated table", 1 - .05 / 3), ("step table", .95)):
        for q in ("flux", "absorb", "fission"):
            d = np.array([abs(a[q]) - abs(b[q]) for a, b in zip(E["network"], E[other])])
            if len(d) < 2:
                continue
            h = student.ppf(.5 + level / 2, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            lo, hi = float(d.mean() - h), float(d.mean() + h)
            words = (["network better"] if hi < 0 else []) + (["table better"] if lo > 0 else [])
            words += ["equivalent"] if lo >= -MARGIN and hi <= MARGIN else []
            row = {"other": other, "quantity": q, "mean": float(d.mean()), "low": lo, "high": hi, "level": level,
                   "verdict": " and ".join(words) or "unresolved"}
            out["paired"].append(row)
            print(f"network minus {other:18s} {q:8s} {row['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]  {row['verdict']}")
    out["acceptance_VERA_1B"] = {m: {"flux mean < 2% and worst < 6%": v["flux"] < 2 and v["worst"] < 6,
                                     "fuel absorption within 2%": abs(v["fuel_absorb"]) < 2,
                                     "derived fission within 2%": abs(v["fission"]) < 2}
                                 for m, v in out["vera"]["1B"].items()}
    for m, v in out["acceptance_VERA_1B"].items():
        print(m, v)
    out["keff"] = json.loads((vera.DATA / "keff.json").read_text())
    (vera.HERE / "results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
