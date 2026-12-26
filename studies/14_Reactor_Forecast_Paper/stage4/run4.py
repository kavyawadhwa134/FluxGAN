"""Stage 4: what if the physics equations are wrong? Future rod path known exactly; at most 160 s of packets.

Populations: 'varied' (filter equations correct, coefficients vary) and 'structural' (equations wrong too).
Every method is reported with a recent-error correction off (0) and at full strength (1).
"""
import argparse
import csv
from itertools import product
import json
from multiprocessing import Pool

import numpy as np
import torch

import adaptive as A
from plant4 import HERE, make
import study
import filters as F3
from evaluate import BACK, load_prior, score
from study import ORIGINS, SEEN, Net, ahead, inputs, run_model, tag, train_net, train_ridge

study.make = make                                                # stage 3 training code, new plants
MODELS3, SEEDS = study.HERE / "models", {"ridge": (1,), "mlp": (1, 2, 3, 4, 5), "lstm": (1, 2, 3)}
DEV = (1400000, 100)
GRID = {"estimating": [dict(f_sd=.15, w_sd=.06, bias_sd=b, walk=k) for b, k in ((0, 0), (.1, 0), (.1, .003), (.3, .003), (.3, .01), (1., .03))],
        "estimating+conductance": [dict(f_sd=.15, w_sd=.06, g_sd=.06, bias_sd=b, walk=k) for b, k in ((0, 0), (.1, 0), (.1, .003), (.3, .003), (.3, .01), (1., .03))],
        "offset": [("rod", b, k) for b, k in ((.1, .003), (.3, .003), (1., .01), (1., .03), (1., .06), (1., .12), (3., .06))] + [("heat", b, k) for b, k in ((.03, .0003), (.1, .001), (.3, .003), (.3, .01))]}


def physics(kind, setting, pk, O, prior, future, history=160):
    if kind == "offset":
        return F3.project(F3.assimilate(pk, O, history, *setting, prior), future, setting[0])
    return A.project(A.assimilate(pk, O, history, prior, **setting), future)


def truth(d, O):
    return ahead(d["clean"], O).reshape(-1, 20), ahead(d["rod"], O).reshape(-1, 20), ahead(d["packets"]["clean"][..., 0], O).reshape(-1, 20)


def tune(job):
    kind, i, pop = job
    e = []
    for f in SEEN:
        d = make(range(1200000, 1200030), f, pop)
        _, U, y = truth(d, ORIGINS)
        e.append(score(physics(kind, GRID[kind][i], d["packets"]["poor"], ORIGINS, load_prior(), U), y))
    return kind, i, pop, float(np.mean(e))


def recent(fn, pk, O):
    """Average recent error, from forecasts issued inside the window with 40 s of history. fn(pk, origins, future)."""
    m, rod = F3.tables(pk)
    n, out, cnt = len(pk), np.zeros((len(pk), len(O))), np.zeros((len(pk), len(O)))
    for j, o in enumerate(O):
        cut = pk[:, o, 3].astype(int)
        for b in BACK:
            q, t = o + b, np.arange(o + b + 1, o + b + 21)[None]
            fut = np.where(t <= cut[:, None], rod[:, q + 1:q + 21], rod[np.arange(n), cut][:, None])
            y, ok = m[:, q + 1:q + 21, 0], None
            ok = np.isfinite(y) & (t <= cut[:, None])
            p = fn(pk, [q], fut)
            out[:, j] += np.where(ok, y - p, 0).sum(1); cnt[:, j] += ok.sum(1)
    return (out / np.maximum(cnt, 1)).reshape(-1, 1)


def learned(path_tag, history):
    def fn(pk, O, fut):
        x, e, last = inputs(pk, O, history, np.asarray(fut).reshape(len(pk), len(O), 20))
        return run_model(path_tag, x, e) + last[:, :1]
    return fn


def fit(job):
    torch.set_num_threads(1)
    kind, h, seed, S = job
    out = MODELS3 / f"{tag(kind, h, True, 'power', 'structural', seed)}.pt"
    if kind != "hybrid":
        if not out.exists():
            a, b = [study.training(s, "structural", h, True, "power", k) for s, k in (("train", 10), ("val", 12))]
            torch.save(train_ridge(a, b) if kind == "ridge" else train_net(kind, a, b, h, seed), out)
    print(out.stem, flush=True)


def fit_hybrid(job):
    """Learned remainder on top of each population's validation-chosen filter."""
    torch.set_num_threads(1)
    pop, (kind, setting), prior, sets = *job, load_prior(), []
    for split, stride in (("train", 10), ("val", 12)):
        O, parts, (first, n) = np.arange(159, 310, stride), [], study.SPLIT[split]
        for f in SEEN:
            d = make(range(first, first + n), f, pop)
            _, U, y = truth(d, O)
            for tel in ("clean", "poor"):
                pk = d["packets"][tel]
                p = physics(kind, setting, pk, O, prior, U)
                x, e, last = inputs(pk, O, 160, ahead(d["rod"], O))
                parts.append((x, np.c_[e, (p - last[:, :1]) / 2].astype(np.float32), (y - p).astype(np.float32)))
        sets.append([np.concatenate(q) for q in zip(*parts)])
    for s in (1, 2, 3, 4, 5):
        torch.save(train_net("mlp", *sets, 160, s), HERE / f"hybrid_{pop}_{s}.pt")
    print("hybrid", pop, flush=True)


def one(job):
    torch.set_num_threads(1)
    plant, family, tel, C = job
    n = DEV[1]
    d, prior = make(range(DEV[0], DEV[0] + n), family, plant), load_prior()
    pk = d["packets"][tel]
    Y, U, _ = truth(d, ORIGINS)
    res = {}
    for pop in ("varied", "structural"):
        for kind in GRID:
            s = C[pop][kind]
            p = physics(kind, s, pk, ORIGINS, prior, U)
            res[f"filter: {kind}", pop, 1, 0] = p
            if tel == "poor":
                res[f"filter: {kind}", pop, 1, 1] = p + recent(lambda a, O, f: physics(kind, s, a, O, prior, f, 40), pk, ORIGINS)
        k, s = C[pop]["best"]
        x, e, last = inputs(pk, ORIGINS, 160, ahead(d["rod"], ORIGINS))
        p = physics(k, s, pk, ORIGINS, prior, U)
        e2 = np.c_[e, (p - last[:, :1]) / 2].astype(np.float32)
        for q in (1, 2, 3, 4, 5):
            m = torch.load(HERE / f"hybrid_{pop}_{q}.pt", weights_only=False)
            net = Net("mlp", 160, e2.shape[1]); net.load_state_dict(m["state"])
            with torch.inference_mode():
                res["hybrid", pop, q, 0] = p + net.eval()(torch.tensor(x), torch.tensor(e2)).double().numpy() * m["sd"]
        for kind, h in product(SEEDS, (40, 160)):
            if kind == "lstm" and h == 40:
                continue
            for q in SEEDS[kind]:
                fn = learned(tag(kind, h, True, "power", pop, q), h)
                res[f"{kind} {h}", pop, q, 0] = fn(pk, ORIGINS, U)
                if h == 40:
                    res[f"{kind} {h}", pop, q, 1] = res[f"{kind} {h}", pop, q, 0] + recent(fn, pk, ORIGINS)
    print(plant, family, tel, flush=True)
    return [(plant, family, tel, m, pop, c, q, r, (e**2).mean(), e.mean()) for (m, pop, q, c), p in res.items()
            for r, e in enumerate((p - Y)[:, -1].reshape(n, -1))]


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--step", choices=("fit", "hybrid", "score"), required=True); a = a.parse_args()
    with Pool(6) as pool:
        if a.step == "fit":
            C = {"varied": {}, "structural": {}}
            T = pool.map(tune, [(k, i, p) for k in GRID for i in range(len(GRID[k])) for p in C], chunksize=1)
            for p in C:
                best = {k: min((t for t in T if t[0] == k and t[2] == p), key=lambda t: t[3]) for k in GRID}
                C[p] = {k: GRID[k][b[1]] for k, b in best.items()}
                w = min(("offset", "estimating"), key=lambda k: best[k][3])       # the conductance filter is a labelled extra
                C[p]["best"] = (w, GRID[w][best[w][1]]); C[p]["validation"] = {k: b[3] for k, b in best.items()}
            (HERE / "settings.json").write_text(json.dumps(C, indent=1)); print(json.dumps(C), flush=True)
            jobs = [("lstm", 160, s, None) for s in SEEDS["lstm"]] + [(k, h, s, None) for k, h in product(("mlp", "ridge"), (160, 40)) for s in SEEDS[k]]
            pool.map(fit, jobs, chunksize=1)
        C = json.loads((HERE / "settings.json").read_text())
        if a.step == "hybrid":
            pool.map(fit_hybrid, [(p, C[p]["best"]) for p in ("varied", "structural")], chunksize=1)
        if a.step == "score":
            jobs = [(p, f, t, C) for p, f, t in product(("varied", "structural"), ("sine", "step", "ramp", "load", "noise"), ("poor",))]
            rows = [r for q in pool.imap_unordered(one, jobs, chunksize=1) for r in q]
            with open(HERE / "dev.csv", "w", newline="") as f:
                w = csv.writer(f); w.writerow("plant family telemetry method developed_on correction seed run mse20 bias20".split()); w.writerows(rows)
