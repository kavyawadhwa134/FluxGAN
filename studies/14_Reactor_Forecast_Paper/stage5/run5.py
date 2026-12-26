"""Stage 5: repaired filters, equal grids, corrections built on the best filter, and fresh development runs."""
import argparse
import csv
from itertools import product
import json
from multiprocessing import Pool

import numpy as np
import torch

import adaptive5 as A
import sys
sys.modules["adaptive"] = A
import run4 as R4
from plant4 import make
import plant4
from evaluate import load_prior, score
from study import ORIGINS, SEEN, SPLIT, Net, ahead, inputs, tag, train_net, train_ridge
from pathlib import Path

HERE = Path(__file__).resolve().parent
B = [(0, 0), (.1, .003), (.3, .003), (.3, .01), (1., .003), (1., .03), (3., .003), (3., .01), (3., .03), (10., .003), (10., .01)]
GRID = {"estimating": [dict(f_sd=.15, w_sd=.06, bias_sd=b, walk=k) for b, k in B],
        "estimating+conductance": [dict(f_sd=.15, w_sd=.06, g_sd=.06, bias_sd=b, walk=k) for b, k in B],
        "offset": [("rod", max(b, .03), k) for b, k in B]}
POPS, SEEDS, DEV = ("varied", "structural"), (1, 2, 3, 4, 5), (1500000, 100)
ONE = {"conductance only": "g", "delay only": "tau", "curvature only": "curve"}


def plants(first, n, family, kind):
    """Adds plants with one structural error at a time; feedback and removal still vary."""
    if kind not in ONE:
        return make(range(first, first + n), family, kind)
    old = plant4.draw

    def draw(rng):
        c = old(rng)
        keep = ONE[kind]
        return {**c, **{k: v for k, v in dict(g=1., tau=.5, curve=0.).items() if k != keep}}
    plant4.draw = draw
    try:
        return make(range(first, first + n), family, "structural")
    finally:
        plant4.draw = old


def tune(job):
    kind, i, pop = job
    e = []
    for f in SEEN:
        d = make(range(SPLIT["val"][0], SPLIT["val"][0] + 40), f, pop)
        _, U, y = R4.truth(d, ORIGINS)
        e.append(score(R4.physics(kind, GRID[kind][i], d["packets"]["poor"], ORIGINS, load_prior(), U), y))
    return kind, i, pop, float(np.mean(e)), A.assimilate.at_bound if kind != "offset" and hasattr(A.assimilate, "at_bound") else 0.


def extra(pk, O, fut, p):
    x, e, last = inputs(pk, O, 160, fut)
    return x, np.c_[e, (p - last[:, :1]) / 2].astype(np.float32)


def correct(job):
    """Learned remainder (network and ridge) on one filter for one population."""
    torch.set_num_threads(1)
    pop, name, kind, setting = job
    prior, sets = load_prior(), []
    for split, stride in (("train", 10), ("val", 12)):
        O, parts, (first, n) = np.arange(159, 310, stride), [], SPLIT[split]
        for f in SEEN:
            d = make(range(first, first + n), f, pop)
            _, U, y = R4.truth(d, O)
            for tel in ("clean", "poor"):
                p = R4.physics(kind, setting, d["packets"][tel], O, prior, U)
                parts.append((*extra(d["packets"][tel], O, ahead(d["rod"], O), p), (y - p).astype(np.float32)))
        sets.append([np.concatenate(q) for q in zip(*parts)])
    torch.save(train_ridge(*sets), HERE / "models" / f"ridge_{name}_{pop}.pt")
    for s in SEEDS:
        torch.save(train_net("mlp", *sets, 160, s), HERE / "models" / f"net_{name}_{pop}_{s}.pt")
    print("corrected", pop, name, flush=True)


def one(job):
    torch.set_num_threads(1)
    plant, family, tel, C = job
    n = DEV[1]
    d, prior = plants(*DEV, family, plant), load_prior()
    pk = d["packets"][tel]
    Y, U, _ = R4.truth(d, ORIGINS)
    fut, res = ahead(d["rod"], ORIGINS), {}
    for pop in POPS:
        for name, (kind, setting) in C[pop]["filters"].items():
            p = R4.physics(kind, setting, pk, ORIGINS, prior, U)
            res[name, pop, 1] = p
            if name in C[pop]["bases"]:
                x, e = extra(pk, ORIGINS, fut, p)
                W = torch.load(HERE / "models" / f"ridge_{name}_{pop}.pt", weights_only=False)["W"]
                res[f"{name} + linear correction", pop, 1] = p + np.c_[x.reshape(len(x), -1), e, np.ones(len(x))] @ W
                for s in SEEDS:
                    m = torch.load(HERE / "models" / f"net_{name}_{pop}_{s}.pt", weights_only=False)
                    net = Net("mlp", 160, e.shape[1]); net.load_state_dict(m["state"])
                    with torch.inference_mode():
                        res[f"{name} + network correction", pop, s] = p + net.eval()(torch.tensor(x), torch.tensor(e)).double().numpy() * m["sd"]
        for s in SEEDS:
            res["network alone (MLP 160)", pop, s] = R4.learned(tag("mlp", 160, True, "power", pop, s), 160)(pk, ORIGINS, U)
            res["average of filter and network", pop, s] = (res["network alone (MLP 160)", pop, s] + res["estimating", pop, 1]) / 2
        for s in (1, 2, 3):
            res["network alone (LSTM 160)", pop, s] = R4.learned(tag("lstm", 160, True, "power", pop, s), 160)(pk, ORIGINS, U)
        res["linear alone (ridge 40)", pop, 1] = R4.learned(tag("ridge", 40, True, "power", pop, 1), 40)(pk, ORIGINS, U)
    print(plant, family, tel, flush=True)
    return [(plant, family, tel, m, pop, s, r, (e**2).mean(), e.mean()) for (m, pop, s), p in res.items() for r, e in enumerate((p - Y)[:, -1].reshape(n, -1))]


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--step", choices=("tune", "correct", "score"), required=True); a = a.parse_args()
    (HERE / "models").mkdir(exist_ok=True)
    with Pool(6) as pool:
        if a.step == "tune":
            T, C = pool.map(tune, [(k, i, p) for k in GRID for i in range(len(GRID[k])) for p in POPS], chunksize=1), {}
            for p in POPS:
                v = {k: {t[1]: t[3] for t in T if t[0] == k and t[2] == p} for k in GRID}
                b = {k: min(v[k], key=v[k].get) for k in GRID}
                free = min((i for i in v["estimating"] if B[i][0] >= 1), key=v["estimating"].get)
                fs = {k: (k, GRID[k][b[k]]) for k in GRID}
                fs["estimating, bias kept free"] = ("estimating", GRID["estimating"][free])
                bases = {min(("estimating", "offset"), key=lambda k: v[k][b[k]]), "estimating, bias kept free"}
                C[p] = {"filters": fs, "bases": sorted(bases), "validation": {k: {str(B[i]): round(x, 4) for i, x in v[k].items()} for k in v}}
            (HERE / "settings.json").write_text(json.dumps(C, indent=1)); print(json.dumps(C, indent=1)); print("largest share at a bound", max(t[4] for t in T))
        C = json.loads((HERE / "settings.json").read_text())
        if a.step == "correct":
            pool.map(correct, [(p, b, *C[p]["filters"][b]) for p in POPS for b in C[p]["bases"]], chunksize=1)
        if a.step == "score":
            jobs = [(p, f, "poor", C) for p, f in product(("varied", "structural"), ("sine", "step", "ramp", "load", "noise"))] + [(p, f, "poor", C) for p, f in product(ONE, ("sine", "step", "load"))]
            rows = [r for q in pool.imap_unordered(one, jobs, chunksize=1) for r in q]
            with open(HERE / "dev.csv", "w", newline="") as f:
                w = csv.writer(f); w.writerow("plant family telemetry method developed_on seed run mse20 bias20".split()); w.writerows(rows)
