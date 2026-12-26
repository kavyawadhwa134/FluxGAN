"""Selection, training, development check, freeze and one-shot final test. Run the steps in this order:

filters -> learn -> choose -> seeds -> devcheck -> power -> freeze -> final -> report --split final
Everything before `final` uses training, validation and development seeds only.
"""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
import os
import sys
from multiprocessing import Pool

from common6 import *

MODELS, CACHE = HERE / "models", HERE / "cache"
FILTERS = ("estimating", "estimating+conductance", "offset", "independent")
SD, WALK = (.1, .3, 1., 3., 10.), (.0003, .001, .003, .01, .03, .1)
STRENGTH, LAMBDAS = (0., .5, 1.), (.001, .003, .01, .03, .1, .3, 1., 3., 10., 30., 100.)


def grid(kind):
    pairs = [(0., 0.)] + [(b, w) for b in SD for w in WALK]
    if kind == "offset":
        return [("rod", b, w) for b, w in pairs[1:]]
    if kind == "independent":
        return [dict(bias_sd=b, walk=w) for b, w in pairs]
    extra = dict(g_sd=.06) if kind == "estimating+conductance" else {}
    return [dict(f_sd=.15, w_sd=.06, bias_sd=b, walk=w, **extra) for b, w in pairs]


def seen_data(split, pop):
    first, n = study.SPLIT[split]
    return [plants(range(first, first + n), f, pop) for f in SEEN]


def labels(d, origins=ORIGINS):
    """(noisy readings used for all selection, exact future rod)"""
    return ahead(d["packets"]["clean"][..., 0], origins).reshape(-1, 20), ahead(d["rod"], origins).reshape(-1, 20)


def read(path):
    return json.loads((HERE / path).read_text())


def write(path, data):
    (HERE / path).write_text(json.dumps(data, indent=1) + "\n")


# ---------------- step 1: filters and window fit, validation only ----------------
def tune_filter(job):
    kind, i, pop = job
    torch.set_num_threads(1)
    e, bound = [], []
    for d in seen_data("val", pop):
        y, u = labels(d)
        e.append(score(filter_forecast(kind, grid(kind)[i], d["packets"]["poor"], ORIGINS, u, load_prior()), y))
        bound.append(A.assimilate.at_bound if kind.startswith("estimating") else 0.)
    return kind, i, pop, float(np.mean(e)), bound


def tune_window(job):
    lam, pop = job
    e = []
    for d in seen_data("val", pop):
        y, u = labels(d)
        e.append(score(window_fit(d["packets"]["poor"], ORIGINS, u, lam, window_centre()), y))
    return lam, pop, float(np.mean(e))


def step_filters(pool):
    out = {p: {} for p in POPS}
    res = pool.map(tune_filter, [(k, i, p) for k in FILTERS for i in range(len(grid(k))) for p in POPS], chunksize=1)
    win = pool.map(tune_window, list(product(LAMBDAS, POPS)), chunksize=1)
    for p in POPS:
        for k in FILTERS:
            best = min((r for r in res if r[0] == k and r[2] == p), key=lambda r: r[3])
            s = grid(k)[best[1]]
            bias, walk = (s[1], s[2]) if k == "offset" else (s["bias_sd"], s["walk"])
            out[p][k] = {"setting": s, "val": best[3], "share_at_bound_by_family": best[4],
                         "on_grid_edge": bool(bias in (SD[0], SD[-1]) or walk in (WALK[0], WALK[-1]))}
        out[p]["chosen"] = min(FILTERS, key=lambda k: out[p][k]["val"])
        lam, _, v = min((w for w in win if w[1] == p), key=lambda w: w[2])
        out[p]["window"] = {"lambda": lam, "val": v, "on_grid_edge": lam in (LAMBDAS[0], LAMBDAS[-1])}
    write("filters.json", out)
    print(json.dumps(out, indent=1))


# ---------------- step 2: learned methods at 450 training runs per family ----------------
def best_cfg(kind, pop):
    rows = [r for r in csv.DictReader(open(ROOT / "stage5" / "search.csv")) if r["kind"] == kind and r["population"] == pop]
    r = min(rows, key=lambda r: float(r["val"]))
    return (int(r["hidden"]), int(r["depth"]), float(r["dropout"]), float(r["lr"]), float(r["weight_decay"]), int(r["batch"]))


def mode(known):
    return "known" if known else "unknown"


def fit_one(job):
    """(kind, pop, what, history, seed); what: known, unknown (power forecasts) or rod."""
    kind, pop, what, h, seed = job
    torch.set_num_threads(1)
    out = MODELS / f"{kind}_{pop}_{what}_{h}_{seed}.pt"
    if out.exists():
        return
    known, target = what == "known", "rod" if what == "rod" else "power"
    a, b = [study.training(s, pop, h, known, target, k) for s, k in (("train", 10), ("val", 12))]
    if kind == "ridge":
        m = study.train_ridge(a, b)
    elif h == 160:
        m = search.train(kind, a, b, best_cfg(kind, pop), seed, cap=150, patience=10)
    else:
        m = study.train_net(kind, a, b, h, seed)
    torch.save(m, out)
    print(out.stem, flush=True)


def step_learn(pool):
    jobs = []
    for pop, what in product(POPS, ("known", "unknown")):
        jobs += [(k, pop, what, 160, s) for k in ("mlp", "lstm") for s in (1, 2, 3)] + [("ridge", pop, what, 160, 1)]
        jobs += [(k, pop, what, 40, 1) for k in ("mlp", "lstm", "ridge")]
    jobs += [("mlp", pop, "rod", 160, s) for pop in POPS for s in range(1, 6)]
    jobs.sort(key=lambda j: (j[0] != "lstm", -j[3]))
    pool.map(fit_one, jobs, chunksize=1)


def predict(path, pk, origins, history, known_rod):
    """Power forecast of one saved model. known_rod: (runs, origins, 20) or None."""
    x, e, last = inputs(pk, origins, history, known_rod)
    m = torch.load(path, weights_only=False)
    if "W" in m:
        return np.c_[x.reshape(len(x), -1), e, np.ones(len(x))] @ m["W"] + last[:, :1]
    kind = path.stem.split("_")[0]
    if history == 160:
        net = search.Net(kind, e.shape[1], *m["cfg"][:3])
    else:
        net = study.Net(kind, history, e.shape[1])
    net.load_state_dict(m["state"])
    with torch.inference_mode():
        out = np.concatenate([net.eval()(a, b).double().numpy() for a, b in zip(torch.tensor(x).split(2048), torch.tensor(e).split(2048))])
    return out * m["sd"] + last[:, :1]


def learned(kind, pop, what, seed, d, tel, rod, strength):
    """rod: (runs, origins, 20) planned path when what == 'known'."""
    pk = d["packets"][tel]
    p = predict(MODELS / f"{kind}_{pop}_{what}_160_{seed}.pt", pk, ORIGINS, 160, rod if what == "known" else None)
    if strength:
        short = lambda z, o, fut: predict(MODELS / f"{kind}_{pop}_{what}_40_1.pt", z, o, 40, fut[:, None] if what == "known" else None)
        p = p + strength * R4.recent(short, pk, ORIGINS)
    return p


def learned_rod(pop, d, tel):
    x, e, last = inputs(d["packets"][tel], ORIGINS, 160, None)
    u = []
    for s in range(1, 6):
        m = torch.load(MODELS / f"mlp_{pop}_rod_160_{s}.pt", weights_only=False)
        net = search.Net("mlp", e.shape[1], *m["cfg"][:3]); net.load_state_dict(m["state"])
        with torch.inference_mode():
            u.append(net.eval()(torch.tensor(x), torch.tensor(e)).double().numpy() * m["sd"])
    return np.mean(u, 0) + last[:, 2:3]


def chosen_filter(pop, pk, future, prior_scale=1.):
    F = read("filters.json")[pop]
    kind, s = F["chosen"], F[F["chosen"]]["setting"]
    if prior_scale != 1 and isinstance(s, dict) and "f_sd" in s:
        s = {**s, "f_sd": s["f_sd"] * prior_scale, "w_sd": s["w_sd"] * prior_scale}
    return filter_forecast(kind, s, pk, ORIGINS, future, load_prior())


def unknown_path(name, pop, d, tel):
    pk = d["packets"][tel]
    if name == "held":
        return np.repeat(pk[:, ORIGINS, 2].reshape(-1, 1), 20, 1)
    if name == "trend":
        return trend_rod(pk, ORIGINS)
    return learned_rod(pop, d, tel)


# ---------------- step 3: choose comparators and build corrections, validation only ----------------
def correction_data(pop, split, stride):
    first, n = study.SPLIT[split]
    O = np.arange(159, 310, stride)
    path = CACHE / f"corr_{pop}_{split}.npz"
    if path.exists():
        return list(np.load(path).values())
    F = read("filters.json")[pop]
    parts = []
    for f in SEEN:
        d = plants(range(first, first + n), f, pop)
        y = ahead(d["packets"]["clean"][..., 0], O).reshape(-1, 20)
        u = ahead(d["rod"], O)
        for tel in ("clean", "poor"):
            pk = d["packets"][tel]
            p = filter_forecast(F["chosen"], F[F["chosen"]]["setting"], pk, O, u.reshape(-1, 20), load_prior())
            x, e, last = inputs(pk, O, 160, u)
            parts.append((x, np.c_[e, (p - last[:, :1]) / 2].astype(np.float32), (y - p).astype(np.float32)))
    out = [np.concatenate(q) for q in zip(*parts)]
    np.savez(path, *out)
    return out


def fit_correction(job):
    pop, name, seed = job              # name: ('net', config index) or ('ridge',)
    torch.set_num_threads(1)
    a, b = correction_data(pop, "train", 10), correction_data(pop, "val", 12)
    if name[0] == "ridge":
        torch.save(study.train_ridge(a, b), MODELS / f"corrridge_{pop}.pt")
        return pop, name, 0.
    m = search.train("mlp", a, b, search.MLP[name[1]], seed, cap=150, patience=10)
    torch.save(m, MODELS / f"corrnet{name[1]}_{pop}_{seed}.pt")
    print("correction", pop, name, m["val"], flush=True)
    return pop, name, m["val"]


def corrected(pop, pk, d, rod, base, which, seed=1, cfg=None):
    x, e, last = inputs(pk, ORIGINS, 160, rod)
    e2 = np.c_[e, (base - last[:, :1]) / 2].astype(np.float32)
    if which == "linear":
        W = torch.load(MODELS / f"corrridge_{pop}.pt", weights_only=False)["W"]
        return base + np.c_[x.reshape(len(x), -1), e2, np.ones(len(x))] @ W
    m = torch.load(MODELS / f"corrnet{cfg}_{pop}_{seed}.pt", weights_only=False)
    net = search.Net("mlp", e2.shape[1], *m["cfg"][:3]); net.load_state_dict(m["state"])
    with torch.inference_mode():
        return base + net.eval()(torch.tensor(x), torch.tensor(e2)).double().numpy() * m["sd"]


def choose_for(pop):
    torch.set_num_threads(1)
    D = seen_data("val", pop)
    Y = [labels(d)[0] for d in D]
    rod = [ahead(d["rod"], ORIGINS) for d in D]
    table = {"known": {}, "unknown": {}}
    for what in ("known", "unknown"):
        for kind in ("mlp", "lstm", "ridge"):
            seeds = (1,) if kind == "ridge" else (1, 2, 3)
            for c in STRENGTH:
                v = [score(learned(kind, pop, what, s, d, "poor", u, c), y) for d, y, u in zip(D, Y, rod) for s in seeds]
                table[what][f"{kind}|{c}"] = float(np.mean(v))
    for name in ("held", "trend", "learned rod"):
        table["unknown"][f"filter+{name}"] = float(np.mean([score(chosen_filter(pop, d["packets"]["poor"], unknown_path(name, pop, d, "poor")), y) for d, y in zip(D, Y)]))
    out = {w: min(t, key=t.get) for w, t in table.items()}
    out["strength"] = {f"{w}|{k}": min(STRENGTH, key=lambda c: table[w][f"{k}|{c}"]) for w in table for k in ("mlp", "lstm", "ridge")}
    out["validation"] = table
    return pop, out


def unknown_filter_path(choice):
    """Select a path using only validation scores for the same physics filter."""
    table = choice["validation"]["unknown"]
    names = ("held", "trend", "learned rod")
    if not all(np.isfinite(table[f"filter+{name}"]) for name in names):
        raise ValueError("Unknown-path validation scores must be finite.")
    return min(names, key=lambda name: table[f"filter+{name}"])


def step_choose(pool):
    CACHE.mkdir(exist_ok=True)
    out = dict(pool.map(choose_for, POPS, chunksize=1))
    for pop in POPS:                                                     # build the cache once, then fit in parallel
        correction_data(pop, "train", 10), correction_data(pop, "val", 12)
    res = pool.map(fit_correction, [(p, ("net", i), 1) for p in POPS for i in range(len(search.MLP))] + [(p, ("ridge",), 0) for p in POPS], chunksize=1)
    for p in POPS:
        best = min((r for r in res if r[0] == p and r[1][0] == "net"), key=lambda r: r[2])
        out[p]["correction_config"] = best[1][1]
    write("choices.json", out)
    print(json.dumps({p: {k: out[p][k] for k in ("known", "unknown", "correction_config")} for p in POPS}))


def step_seeds(pool):
    C = read("choices.json")
    jobs, corr = [], []
    for pop in POPS:
        for what in ("known", "unknown"):
            kind = C[pop][what].split("|")[0]
            if kind in ("mlp", "lstm"):
                jobs += [(kind, pop, what, 160, s) for s in range(4, 11)]
        corr += [(pop, ("net", C[pop]["correction_config"]), s) for s in range(2, 11)]
    pool.map(fit_one, jobs, chunksize=1)
    pool.map(fit_correction, corr, chunksize=1)


# ---------------- steps 4-7: evaluation ----------------
PRIMARY = [(p, "poor", r) for p in POPS for r in ("exact", "unknown")]
SECONDARY = [(p, "clean", "exact") for p in POPS] + [(p, "poor", "imperfect") for p in POPS] + \
            [(k, "poor", "exact") for k in (*ONE, "poison", "outside")]


def one_condition(job):
    (plant, tel, rodmode), family, first, n = job
    torch.set_num_threads(1)
    F, C = read("filters.json"), read("choices.json")
    d = plants(range(first, first + n), family, plant)
    pk, truth = d["packets"][tel], ahead(d["clean"], ORIGINS).reshape(-1, 20)
    exact = ahead(d["rod"], ORIGINS)
    res = {}
    for pop in POPS:
        if plant in POPS and pop != plant:
            continue                                                     # primary conditions: matched development
        c = C[pop]
        if rodmode == "unknown":
            name = c["unknown"]
            if name.startswith("filter+"):
                res["best without the rod plan", pop, 1] = chosen_filter(pop, pk, unknown_path(name[7:], pop, d, tel))
            else:
                kind, s = name.split("|")
                for q in (range(1, 2) if kind == "ridge" else range(1, 11)):
                    res["best without the rod plan", pop, q] = learned(kind, pop, "unknown", q, d, tel, exact, float(s))
            for other in ("held", "trend", "learned rod"):
                res[f"filter + {other}", pop, 1] = chosen_filter(pop, pk, unknown_path(other, pop, d, tel))
            winner = unknown_filter_path(c)
            res["filter with validation-chosen unknown path", pop, 1] = res[f"filter + {winner}", pop, 1]
            continue
        plan = disturbed(d["rod"], ORIGINS, np.random.default_rng(first + 5)) if rodmode == "imperfect" else exact
        flat = plan.reshape(-1, 20)
        base = chosen_filter(pop, pk, flat)
        res["filter", pop, 1] = base
        res["filter + linear correction", pop, 1] = corrected(pop, pk, d, plan, base, "linear")
        for s in range(1, 11):
            res["filter + network correction", pop, s] = corrected(pop, pk, d, plan, base, "net", s, c["correction_config"])
        kind, strength = c["known"].split("|")
        for s in (range(1, 2) if kind == "ridge" else range(1, 11)):
            res["best learned", pop, s] = learned(kind, pop, "known", s, d, tel, plan, float(strength))
        for other in ("mlp", "lstm", "ridge"):
            for s in ((1,) if other == "ridge" else (1, 2, 3)):
                res[f"{other} (all)", pop, s] = learned(other, pop, "known", s, d, tel, plan, c["strength"][f"known|{other}"])
        for other in FILTERS:
            if other != F[pop]["chosen"]:
                res[f"filter: {other}", pop, 1] = filter_forecast(other, F[pop][other]["setting"], pk, ORIGINS, flat, load_prior())
        res["window fit", pop, 1] = window_fit(pk, ORIGINS, flat, F[pop]["window"]["lambda"], window_centre())
        res["average of filter and best learned", pop, 1] = (base + res["best learned", pop, 1]) / 2
        chosen = F[pop]["chosen"]
        if "f_sd" in F[pop][chosen]["setting"]:                          # the independent filter has fixed priors
            for scale in (.5, 2.):
                res[f"filter, priors x{scale}", pop, 1] = chosen_filter(pop, pk, flat, scale)
        else:
            for scale in (.5, 2.):
                s = F[pop]["estimating"]["setting"]
                res[f"filter: estimating, priors x{scale}", pop, 1] = filter_forecast(
                    "estimating", {**s, "f_sd": s["f_sd"] * scale, "w_sd": s["w_sd"] * scale}, pk, ORIGINS, flat, load_prior())
    rows = []
    for (method, pop, seed), p in res.items():
        err = (p - truth)[:, -1].reshape(n, -1)
        rows += [(plant, tel, rodmode, family, method, pop, seed, r, (e**2).mean()) for r, e in enumerate(err)]
    print(plant, tel, rodmode, family, flush=True)
    return rows


HEADER = "plant telemetry rod family method developed_on seed run mse20".split()


def save_csv(path, rows):
    """Write to a temporary file and rename, so that a file is either complete or absent."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(HEADER); w.writerows(rows)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def part_job(item):
    path, job = item
    save_csv(path, one_condition(job))


def evaluate_split(pool, split, first, n, resume=False):
    three = ("sine", "step", "load")
    jobs = [(c, f, first, n) for c in PRIMARY + SECONDARY for f in (FAMILIES if c in PRIMARY else three)]
    folder = HERE / f"{split}_parts"
    folder.mkdir(exist_ok=True)
    paths = [folder / f"{i:03d}.csv" for i in range(len(jobs))]
    todo = [(p, j) for p, j in zip(paths, jobs) if not (resume and p.exists())]
    for _ in pool.imap_unordered(part_job, todo, chunksize=1):
        pass
    tmp = HERE / f"{split}.csv.{os.getpid()}.tmp"
    with open(tmp, "w", newline="") as out:
        out.write(",".join(HEADER) + "\r\n")
        for p in paths:                                   # fixed job order, streamed to keep memory low
            with open(p, newline="") as f:
                next(f)
                out.writelines(f)
    os.replace(tmp, HERE / f"{split}.csv")


# ---------------- contrasts ----------------
CONTRASTS = [
    ("P1 same filter, known / unknown rod", ("varied", "poor", "exact", "filter"), ("varied", "poor", "unknown", "filter with validation-chosen unknown path"), "below", .5),
    ("P2 filter / best learned, equations right", ("varied", "poor", "exact", "filter"), ("varied", "poor", "exact", "best learned"), "below", .90),
    ("P3 filter / best learned, equations wrong", ("structural", "poor", "exact", "filter"), ("structural", "poor", "exact", "best learned"), "below", .95),
    ("P4 network correction / none, equations right", ("varied", "poor", "exact", "filter + network correction"), ("varied", "poor", "exact", "filter"), "within", .05),
    ("P5 linear correction / none, equations wrong", ("structural", "poor", "exact", "filter + linear correction"), ("structural", "poor", "exact", "filter"), "below", 1.0),
    ("P6 network / linear correction, equations wrong", ("structural", "poor", "exact", "filter + network correction"), ("structural", "poor", "exact", "filter + linear correction"), "within", .05),
]


def load_rows(split):
    D = {}
    for r in csv.DictReader(open(HERE / f"{split}.csv")):
        D.setdefault((r["plant"], r["telemetry"], r["rod"], r["method"], r["developed_on"]), {}).setdefault(r["family"], {}).setdefault(int(r["seed"]), {})[int(r["run"])] = float(r["mse20"])
    return {k: {f: np.array([[v[s][i] for i in sorted(v[s])] for s in sorted(v)]) for f, v in fam.items()} for k, fam in D.items()}


def matched(key):
    return (*key, key[0])                                                # primary rows were developed on the same population


def boot(X, Y, B=4000, seed=12, runs=True, seeds=True):
    """Bootstrap of log(RMSE ratio). Runs are shared between the two methods; one seed draw per method."""
    rng, out = np.random.default_rng(seed), np.empty(B)
    for b in range(B):
        sx = rng.integers(len(X["sine"]), size=len(X["sine"])) if seeds else np.arange(len(X["sine"]))
        sy = rng.integers(len(Y["sine"]), size=len(Y["sine"])) if seeds else np.arange(len(Y["sine"]))
        x = y = 0.
        for f in X:
            n = X[f].shape[1]
            i = rng.integers(n, size=n) if runs else np.arange(n)
            x += X[f][sx][:, i].mean(); y += Y[f][sy][:, i].mean()
        out[b] = .5 * np.log(x / y)
    return out


def point(X, Y):
    return .5 * float(np.log(sum(X[f].mean() for f in X) / sum(Y[f].mean() for f in Y)))


def p_value(est, se, kind, margin, df):
    from scipy.stats import t
    if kind == "below":
        return float(t.cdf((est - np.log(margin)) / se, df))
    return float(max(t.sf((est - np.log(1 - margin)) / se, df), t.cdf((est - np.log(1 + margin)) / se, df)))


def welch_df(se_runs, se_seeds, runs, seeds):
    """Welch-Satterthwaite degrees of freedom for independent run and training-seed components."""
    v = se_runs**2 + se_seeds**2
    d = se_runs**4 / (runs - 1) + (se_seeds**4 / (seeds - 1) if seeds > 1 else 0.)
    return v**2 / d if d > 0 else runs - 1


def analyse(split, show=True):
    M = load_rows(split)
    res = []
    for name, a, b, kind, margin in CONTRASTS:
        X, Y = M[matched(a)], M[matched(b)]
        est, d = point(X, Y), boot(X, Y)
        se, n = float(d.std()), X["sine"].shape[1]
        se_runs, se_seeds = float(boot(X, Y, seeds=False).std()), float(boot(X, Y, runs=False).std())
        df = welch_df(se_runs, se_seeds, n, max(len(X["sine"]), len(Y["sine"])))
        res.append({"contrast": name, "df": df, "ratio": float(np.exp(est)), "interval95": [float(np.exp(q)) for q in np.quantile(d, (.025, .975))],
                    "test": f"{'upper limit below' if kind == 'below' else 'equivalent within'} {margin}", "p": p_value(est, se, kind, margin, df),
                    "se_runs": se_runs, "se_seeds": se_seeds, "runs": n, "kind": kind, "margin": margin})
    alive = True
    for rank, i in enumerate(np.argsort([r["p"] for r in res])):
        alive &= res[i]["p"] < .05 / (len(res) - rank)
        res[i]["met_after_holm"] = bool(alive)
    write(f"contrasts_{split}.json", res)
    if show:
        for r in res:
            print(f"{r['contrast']:50s}{r['ratio']:.3f} [{r['interval95'][0]:.3f}, {r['interval95'][1]:.3f}]  {r['test']:28s} p={r['p']:.2g} {'MET' if r['met_after_holm'] else 'not met'}")
    return res, M


def report(split):
    _, M = analyse(split)
    for cond in PRIMARY + SECONDARY:
        keys = [k for k in M if k[:3] == cond]
        print(f"\n{cond[0]} plants, {cond[1]} telemetry, rod {cond[2]}: pooled RMSE at +20 s (pp)")
        for k in sorted(keys, key=lambda k: (k[4] != k[0], sum(v.mean() for v in M[k].values()))):
            print(f"   {k[3]:42s}developed on {k[4]:11s}{np.sqrt(np.mean([v.mean() for v in M[k].values()])):.3f}")


def step_power():
    from scipy.stats import norm
    res = read("contrasts_dev.json")
    z, out = norm.isf(.05 / 6), {}
    for r in res:
        est = np.log(r["ratio"])
        if r["kind"] == "below":
            gaps = [np.log(r["margin"]) - est]
        else:
            gaps = [est - np.log(1 - r["margin"]), np.log(1 + r["margin"]) - est]
        gap = min(gaps)
        out[r["contrast"]] = {}
        for n in (100, 200, 400, 600, 800, 1200):
            sd = np.sqrt(r["se_runs"]**2 * r["runs"] / n + r["se_seeds"]**2)
            out[r["contrast"]][str(n)] = float(max(0., sum(norm.cdf(g / sd - z) for g in gaps) - (len(gaps) - 1)))
        out[r["contrast"]]["development_point_meets_margin"] = bool(gap > 0)
    reachable = [v for v in out.values() if v["development_point_meets_margin"]]
    n = next((n for n in (200, 400, 600, 800) if all(v[str(n)] >= .9 for v in reachable)), 800)
    write("power.json", {"runs_per_family": n, "by_contrast": out})
    print(json.dumps({"runs_per_family": n, "by_contrast": out}, indent=1))


def required_checkpoints(choices):
    paths = set()
    for pop in POPS:
        choice = choices[pop]
        for condition in ("known", "unknown"):
            for kind in ("ridge", "mlp", "lstm"):
                seeds = range(1, 2) if kind == "ridge" else range(1, 4)
                if kind == choice[condition].split("|")[0] and kind != "ridge":
                    seeds = range(1, 11)
                paths.update(MODELS / f"{kind}_{pop}_{condition}_160_{seed}.pt" for seed in seeds)
                paths.add(MODELS / f"{kind}_{pop}_{condition}_40_1.pt")
        paths.update(MODELS / f"mlp_{pop}_rod_160_{seed}.pt" for seed in range(1, 6))
        paths.add(MODELS / f"corrridge_{pop}.pt")
        cfg = choice["correction_config"]
        paths.update(MODELS / f"corrnet{cfg}_{pop}_{seed}.pt" for seed in range(1, 11))
    return paths


def preflight():
    """Reject incomplete or inconsistent development artifacts before freezing."""
    filters, choices = read("filters.json"), read("choices.json")
    for pop in POPS:
        selected = filters[pop]["chosen"]
        validation = filters[pop][selected]
        shares = np.asarray(validation["share_at_bound_by_family"], dtype=float)
        if (selected not in FILTERS or validation["on_grid_edge"] or
                shares.shape != (len(SEEN),) or not np.isfinite(shares).all() or
                np.any((shares < 0) | (shares > 1)) or not np.isfinite(validation["val"])):
            raise SystemExit(f"{pop}: selected filter grid and bound diagnostics need review.")
        unknown_filter_path(choices[pop])
    for pop in POPS:
        if filters[pop]["window"].get("on_grid_edge", True):
            raise SystemExit(f"{pop}: window-fit penalty is on a grid edge (re-run the filters step).")
    with open(ROOT / "stage5" / "search.csv") as f:
        trials = {(r["kind"], int(r["config"]), r["population"]) for r in csv.DictReader(f)}
    if trials != {(k, i, p) for k, c in (("mlp", search.MLP), ("lstm", search.LSTM)) for i in range(len(c)) for p in POPS}:
        raise SystemExit("The network search is incomplete.")
    missing = sorted(p.name for p in required_checkpoints(choices) if not p.is_file() or not p.stat().st_size)
    if missing:
        raise SystemExit(f"Missing or empty required checkpoints: {missing}")
    if not (HERE / "PROTOCOL.md").is_file():
        raise SystemExit("Copy the approved final-test protocol to stage6/PROTOCOL.md; it is hashed at the freeze.")
    power, dev = read("power.json"), read("contrasts_dev.json")
    expected = {name: (kind, margin) for name, _, _, kind, margin in CONTRASTS}
    if len(dev) != len(expected) or {r["contrast"]: (r["kind"], r["margin"]) for r in dev} != expected:
        raise SystemExit("Development contrasts differ from the frozen definitions. Re-run devcheck and power.")
    if set(power["by_contrast"]) != expected.keys() or power["runs_per_family"] not in (200, 400, 600, 800):
        raise SystemExit("Missing power calculation for the current contrasts or invalid run count.")
    dev_rows = load_rows("dev")
    for name, a, b, _, _ in CONTRASTS:
        for arm in (a, b):
            family_rows = dev_rows.get(matched(arm), {})
            if set(family_rows) != set(FAMILIES) or any(
                scores.shape[1] != study.SPLIT["dev"][1] or not np.isfinite(scores).all() or np.any(scores < 0)
                for scores in family_rows.values()
            ):
                raise SystemExit(f"{name}: missing or invalid development predictions for {arm}.")
    return power, dev


def locked_files():
    code = [HERE / f for f in ("common6.py", "final.py", "test6.py", "filters.json", "choices.json",
                              "power.json", "dev.csv", "contrasts_dev.json")]
    code += [ROOT / s for s in ("stage2/sim.py", "stage2/learn.py", "stage3/plant.py", "stage3/filters.py", "stage3/study.py", "stage3/evaluate.py",
                                "stage3/learn_net.py", "stage4/plant4.py", "stage4/run4.py", "stage5/adaptive5.py", "stage5/run5.py", "stage5/search.py",
                                "stage5/search.csv", "codex_review/independent.py", "stage3/prior.npz")]
    code.append(ROOT.parent / "13_Twin_Forecast_Review" / "physics20" / "generate.py")
    code.append(HERE / "PROTOCOL.md")
    return code + sorted(MODELS.glob("*.pt"))


def versions():
    import scipy
    return {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__}


def refuse_after_freeze(step, split):
    """Once frozen, no step may rewrite a hashed file."""
    if (HERE / "lock.json").exists() and not (step in ("freeze", "final", "check") or (step == "report" and split == "final")):
        raise SystemExit(f"Frozen: the {step} step would rewrite locked files.")


def step_freeze():
    path = HERE / "lock.json"
    if path.exists():
        raise SystemExit("Already frozen.")
    power, dev = preflight()
    files = locked_files()
    lock = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "runs_per_family": power["runs_per_family"],
            "final_seed_start": study.SPLIT["final"][0],
            "versions": versions(),
            "contrasts": [[c[0], c[3], c[4]] for c in CONTRASTS],
            "development_prediction": {r["contrast"]: {"ratio": r["ratio"], "met": r["met_after_holm"]} for r in dev},
            "sha256": {os.path.relpath(f, ROOT): sha256(f.read_bytes()).hexdigest() for f in files}}
    try:
        with path.open("x") as stream:
            json.dump(lock, stream, indent=1)
    except FileExistsError:
        raise SystemExit("Already frozen.")
    print("frozen", len(files), "files")


def check_lock():
    lock = read("lock.json")
    bad = [f for f, h in lock["sha256"].items()
           if not (ROOT / f).is_file() or sha256((ROOT / f).read_bytes()).hexdigest() != h]
    if bad:
        raise SystemExit(f"Changed since the freeze: {bad}")
    if lock["versions"] != versions():
        raise SystemExit(f"Software differs from the freeze: {lock['versions']} != {versions()}")
    print("lock verified,", len(lock["sha256"]), "files")
    return lock


def claim_final(lock):
    """Spend the final panel before generation, including if a worker later fails."""
    if (HERE / "final.csv").exists():
        raise SystemExit("The final test has already been run.")
    marker = HERE / "final_started.json"
    if not marker.exists() and (HERE / "final_parts").exists():
        raise SystemExit("final_parts exists without a start record. Do not reuse it; inspect where it came from.")
    if marker.exists():
        started = json.loads(marker.read_text())
        same = (started["lock_sha256"] == sha256((HERE / "lock.json").read_bytes()).hexdigest()
                and started["runs_per_family"] == lock["runs_per_family"])
        if not same:
            raise SystemExit("The final test was started under a different lock.")
        print("resuming the final test begun", started["started_utc"], "under the same lock", flush=True)
        return
    try:
        with marker.open("x") as stream:
            json.dump({"started_utc": datetime.now(timezone.utc).isoformat(),
                       "lock_sha256": sha256((HERE / "lock.json").read_bytes()).hexdigest(),
                       "first_seed": lock["final_seed_start"], "runs_per_family": lock["runs_per_family"],
                       "scheduler_job": os.environ.get("SLURM_JOB_ID")}, stream, indent=1)
    except FileExistsError:
        raise SystemExit("The final test has already started. Inspect its job record and saved outputs.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=("filters", "learn", "choose", "seeds", "devcheck", "power", "freeze", "final", "report", "check"))
    ap.add_argument("--split", default="dev"); ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    refuse_after_freeze(a.step, a.split)
    MODELS.mkdir(exist_ok=True)
    if search.DEVICE != "cpu":
        import multiprocessing
        multiprocessing.set_start_method("spawn", force=True)
    if a.step == "power":
        step_power()
    elif a.step == "freeze":
        step_freeze()
    elif a.step == "report":
        report(a.split)
    elif a.step == "check":
        check_lock()
    else:
        with Pool(a.jobs, maxtasksperchild=1 if a.step in ("final", "devcheck") else None) as pool:
            if a.step == "final":
                lock = check_lock()
                claim_final(lock)
                evaluate_split(pool, "final", lock["final_seed_start"], lock["runs_per_family"], resume=True)
                report("final")
            elif a.step == "devcheck":
                evaluate_split(pool, "dev", *study.SPLIT["dev"])
                report("dev")
            else:
                {"filters": step_filters, "learn": step_learn, "choose": step_choose, "seeds": step_seeds}[a.step](pool)
