"""Stage 3 development comparison. Every method may use at most the last 160 s of delivered packets.

Filter settings and the correction strength of learned models are chosen on validation runs of the population each
was developed for (nominal or varied plants), against delivered noisy readings.
"""
import argparse
import csv
from itertools import product
import json
from multiprocessing import Pool

import numpy as np
import torch

from filters import assimilate, project, tables
from plant import FAMILIES, HERE, KINDS, make
from study import ORIGINS, SEEDS, SEEN, SPLIT, ahead, inputs, run_model, tag

FILTERS = [("none", 0., 0.)] + [("rod", s, w) for s, w in product((.1, .3, 1.), (0., .003, .01))] + [("heat", s, w) for s, w in product((.01, .03, .1), (0., .0003, .001))]
STRENGTH = (0., .25, .5, .75, 1.)
BACK = np.arange(-120, -19, 10)


def score(p, y):
    e = (p - y)**2
    return .5 * e.mean() + .5 * e[:, -1].mean()


def predict(name, packets, origins, history, future):
    x, e, last = inputs(packets, origins, history, future)
    return run_model(name, x, e) + last[:, :1]


def recent_error(name, packets, origins, known):
    """Mean of (delivered reading - own earlier forecast) per lead, from 40 s windows inside the last 160 s."""
    m, rod = tables(packets)
    n = len(packets)
    total, count = np.zeros((n, len(origins), 20)), np.zeros((n, len(origins), 20))
    for j, o in enumerate(origins):
        for b in BACK:
            q = o + b
            cut = packets[:, o, 3].astype(int)                                   # newest source time delivered by o
            t = np.arange(q + 1, q + 21)[None]
            fut = np.where(t <= cut[:, None], rod[:, q + 1:q + 21], rod[np.arange(n), cut][:, None])   # nothing undelivered
            p = predict(name, packets, [q], 40, fut[:, None] if known else None)
            y = m[:, q + 1:q + 21, 0]
            ok = np.isfinite(y) & (np.arange(q + 1, q + 21)[None] <= cut[:, None])
            total[:, j] += np.where(ok, y - p, 0); count[:, j] += ok
    return (total.sum(2, keepdims=True) / np.maximum(count.sum(2, keepdims=True), 1)).repeat(20, 2).reshape(-1, 20)


def load_prior():
    f = np.load(HERE / "prior.npz")
    return {"mean": f["mean"], "cov": f["cov"]}


def tune(population):
    first, n = SPLIT["val"]
    D = [make(range(first, first + n), f, population) for f in SEEN]
    Y = [ahead(d["packets"]["clean"][..., 0], ORIGINS).reshape(-1, 20) for d in D]
    U = [ahead(d["rod"], ORIGINS).reshape(-1, 20) for d in D]
    prior, out = load_prior(), {}
    for h in (40, 160):
        for bias in ("none", "rod", "heat"):
            v = {c: np.mean([score(project(assimilate(d["packets"]["poor"], ORIGINS, h, *c, prior), u, c[0]), y)
                             for d, u, y in zip(D, U, Y)]) for c in FILTERS if c[0] == bias}
            out[f"filter_{bias}_{h}"] = min(v, key=v.get)
    for kind, known in product(SEEDS, (False, True)):
        t = tag(kind, 40, known, "power", population, 1)
        P = [predict(t, d["packets"]["poor"], ORIGINS, 40, ahead(d["rod"], ORIGINS) if known else None) for d in D]
        E = [recent_error(t, d["packets"]["poor"], ORIGINS, known) for d in D]
        out[f"correct_{kind}_{'known' if known else 'unknown'}"] = min(STRENGTH, key=lambda c: np.mean([score(p + c * e, y) for p, e, y in zip(P, E, Y)]))
    return population, out


def disturbed(rod, origins, rng):
    """Planned path that differs from the executed one: amplitude 0.85-1.15 and timing +/-3 s."""
    n, T = rod.shape
    out = np.empty((n, len(origins), 20))
    for r in range(n):
        for j, o in enumerate(origins):
            a, s = rng.uniform(.85, 1.15), rng.uniform(-3, 3)
            t = np.clip(np.arange(o + 1, o + 21) + s, o, T - 1)
            out[r, j] = rod[r, o] + a * (np.interp(t, np.arange(T), rod[r]) - rod[r, o])
    return out


def one(job):
    torch.set_num_threads(1)
    plant, family, tel, split, S = job
    first, n = SPLIT[split]
    d = make(range(first, first + n), family, plant)
    pk, truth = d["packets"][tel], ahead(d["clean"], ORIGINS).reshape(-1, 20)
    exact = ahead(d["rod"], ORIGINS)
    plan = disturbed(d["rod"], ORIGINS, np.random.default_rng(77))
    last, prior, res = pk[:, ORIGINS].reshape(-1, 4), load_prior(), {}
    res["persistence", "-", "unknown", 1] = np.repeat(last[:, :1], 20, 1)
    rods = {("held", 1): np.repeat(last[:, 2:3], 20, 1)}
    x, e, _ = inputs(pk, ORIGINS, 160, None)
    for kind, seeds in SEEDS.items():
        for s in seeds:
            rods[kind, s] = run_model(tag(kind, 160, False, "rod", "nominal", s), x, e) + last[:, 2:3]
    for pop in ("nominal", "varied"):
        for bias, h in product(("none", "rod", "heat"), (40, 160)):
            c = S[pop][f"filter_{bias}_{h}"]
            if bias == "none" and pop == "varied":
                continue
            st = assimilate(pk, ORIGINS, h, *c, prior)
            res[f"filter {bias} {h}", pop, "exact", 1] = project(st, exact.reshape(-1, 20), c[0])
            if h == 160:
                res[f"filter {bias} {h}", pop, "plan", 1] = project(st, plan.reshape(-1, 20), c[0])
                for (k, s), u in rods.items():
                    res[f"filter {bias} + {k} rod", pop, "unknown", s] = project(st, u, c[0])
        for kind, seeds in SEEDS.items():
            for s in seeds:
                for known in (False, True):
                    word = "known" if known else "unknown"
                    for label, fut in ((("exact", exact), ("plan", plan)) if known else (("unknown", None),)):
                        for h in (40, 160):
                            res[f"{kind} {h}", pop, label, s] = predict(tag(kind, h, known, "power", pop, s), pk, ORIGINS, h, fut)
                        if label == "exact" or not known:
                            fix = recent_error(tag(kind, 40, known, "power", pop, s), pk, ORIGINS, known)
                        res[f"{kind} 40 corrected", pop, label, s] = res[f"{kind} 40", pop, label, s] + S[pop][f"correct_{kind}_{word}"] * fix
    rows = []
    for (m, pop, rod, s), p in res.items():
        q = (p - truth).reshape(n, len(ORIGINS), 20)
        for r in range(n):
            rows.append((plant, family, tel, m, pop, rod, s, r, (q[r, :, -1]**2).mean(), q[r, :, -1].mean(), (q[r]**2).mean()))
    print(plant, family, tel, flush=True)
    return rows


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--split", default="dev"); a.add_argument("--jobs", type=int, default=5)
    a = a.parse_args()
    st = np.concatenate([make(range(1000000, 1000040), f)["states"][:, ::10].reshape(-1, 8) for f in SEEN])    # the filter's own nominal model
    np.savez(HERE / "prior.npz", mean=st.mean(0), cov=np.cov(st.T))
    with Pool(a.jobs) as pool:
        S = dict(pool.map(tune, ("nominal", "varied")))
        (HERE / "settings.json").write_text(json.dumps(S, indent=1)); print(json.dumps(S), flush=True)
        jobs = [(k, f, t, a.split, S) for k, f, t in product(KINDS, FAMILIES, ("clean", "poor")) if k in ("nominal", "varied") or (f in ("sine", "step", "load") and t == "clean")]
        rows = [r for q in pool.imap_unordered(one, jobs, chunksize=1) for r in q]
    with open(HERE / f"{a.split}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow("plant family telemetry method developed_on rod seed run mse20 bias20 mse_all".split()); w.writerows(rows)
