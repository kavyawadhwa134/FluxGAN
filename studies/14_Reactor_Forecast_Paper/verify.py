"""Independent recomputation of the stage 6 final test from final.csv. Reads saved inputs and writes to --out (defaults to this directory).
Does not import final.py or common6.py."""
import argparse, csv, gzip, hashlib, json, re, sys
from pathlib import Path
import numpy as np
from scipy.stats import t as tdist

HERE = Path(__file__).resolve().parent
ROOT = HERE
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=HERE)
args = parser.parse_args()
OUT = args.out.resolve()
OUT.mkdir(parents=True, exist_ok=True)
S = ROOT / "stage6"
FAM = ("sine", "step", "ramp", "load", "noise"); THREE = ("sine", "step", "load")
POPS = ("varied", "structural"); N = 400
out = {}
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

# ---- freeze and one-run records
lock = json.loads((S / "lock.json").read_text()); st = json.loads((ROOT / "final_result" / "final_started.json").read_text())
bad = [f for f, h in lock["sha256"].items() if not (ROOT / f).is_file() or sha(ROOT / f) != h]
models = {f"stage6/models/{p.name}" for p in (S / "models").glob("*.pt")}
locked_models = {f for f in lock["sha256"] if f.startswith("stage6/models/")}
log = (ROOT / "final_result" / f"fluxgan-final-{st['scheduler_job']}.log").read_text().splitlines()
kinds = "varied|structural|conductance only|delay only|curvature only|poison|outside"
cond = [l for l in log if re.fullmatch(rf"({kinds}) (clean|poor) (exact|unknown|imperfect) (sine|step|ramp|load|noise)", l)]
out["freeze"] = dict(locked=len(lock["sha256"]), mismatched=bad, models_dir_equals_locked=models == locked_models,
                     started_lock_sha_matches=st["lock_sha256"] == sha(S / "lock.json"), started_file_in_stage6=(S / "final_started.json").is_file(),
                     frozen_utc=lock["frozen_utc"], started_utc=st["started_utc"], job=st["scheduler_job"],
                     runs=(lock["runs_per_family"], st["runs_per_family"]), first_seed=(lock["final_seed_start"], st["first_seed"]),
                     log_conditions=len(cond), log_unique=len(set(cond)),
                     log_resume_or_error=[l for l in log if re.search("resum|Traceback|Error|Killed|CANCEL", l)],
                     log_lock_lines=[l for l in log if "lock verified" in l or l.startswith("frozen")],
                     copies_identical={p.name: sha(p) == sha(S / p.name) for p in (ROOT / "final_result").iterdir() if p.is_file() and (S / p.name).is_file()})

# ---- rows
raw, order, nrows, jobs = {}, [], 0, []
with gzip.open(S / "final.csv.gz", "rt", newline="") as f:
    rd = csv.reader(f); header = next(rd)
    for plant, tel, rod, fam, meth, dev, seed, run, v in rd:
        nrows += 1
        j = (plant, tel, rod, fam)
        if not jobs or jobs[-1] != j: jobs.append(j)
        d = raw.setdefault((plant, tel, rod, meth, dev), {}).setdefault(fam, {})
        a = d.get(int(seed))
        if a is None: a = d[int(seed)] = np.full(N, np.nan)
        r = int(run); assert np.isnan(a[r]), "duplicate row"
        a[r] = float(v)
M, seedcount = {}, {}
for k, fams in raw.items():
    want = FAM if (k[0] in POPS and k[1] == "poor" and k[2] in ("exact", "unknown")) else THREE
    assert set(fams) == set(want), (k, list(fams))
    M[k] = {}
    for f in want:
        s = sorted(fams[f]); assert s == list(range(1, len(s) + 1))
        M[k][f] = np.stack([fams[f][i] for i in s]); assert np.isfinite(M[k][f]).all() and (M[k][f] >= 0).all()
    c = {len(v) for v in M[k].values()}; assert len(c) == 1
    seedcount[k] = c.pop()
del raw
table = {}
for k, n in seedcount.items(): table.setdefault(f"{k[3]}", set()).add(n)
out["rows"] = dict(rows=nrows, keys=len(M), job_blocks=len(jobs), unique_job_blocks=len(set(jobs)),
                   seeds_per_method={m: sorted(v) for m, v in sorted(table.items())}, runs_per_family=N)

# ---- contrasts
def mse(x, fams): return float(np.mean([x[f].mean() for f in fams]))
def ratio(a, b, fams): return float(np.sqrt(mse(a, fams) / mse(b, fams)))

def boot(X, Y, B=4000, seed=12, runs=True, seeds=True):
    """Draw order: seeds of X, seeds of Y, then runs family by family."""
    fams = list(X); rng = np.random.default_rng(seed); r = np.empty(B)
    ns, ms = len(X[fams[0]]), len(Y[fams[0]])
    for b in range(B):
        i = rng.integers(ns, size=ns) if seeds else np.arange(ns)
        j = rng.integers(ms, size=ms) if seeds else np.arange(ms)
        x = y = 0.
        for f in fams:
            k = rng.integers(N, size=N) if runs else np.arange(N)
            x += X[f][i].mean(0)[k].mean(); y += Y[f][j].mean(0)[k].mean()
        r[b] = .5 * np.log(x / y)
    return r

def multiboot(X, Y, B=40000, seed=20261226):
    """Separate implementation (multinomial weights, another seed, larger B) as a Monte Carlo check."""
    rng = np.random.default_rng(seed); fams = list(X); r = []
    ns, ms = len(X[fams[0]]), len(Y[fams[0]])
    for _ in range(B // 2000):
        wx = rng.multinomial(ns, np.ones(ns) / ns, 2000) / ns; wy = rng.multinomial(ms, np.ones(ms) / ms, 2000) / ms
        x = y = 0.
        for f in fams:
            w = rng.multinomial(N, np.ones(N) / N, 2000) / N
            x = x + ((wx @ X[f]) * w).sum(1); y = y + ((wy @ Y[f]) * w).sum(1)
        r.append(.5 * np.log(x / y))
    return np.concatenate(r)

def welch(sr, ss, ns):
    d = sr**4 / (N - 1) + (ss**4 / (ns - 1) if ns > 1 else 0)
    return (sr**2 + ss**2)**2 / d

def pval(est, se, kind, m, df):
    if kind == "below": return float(tdist.cdf((est - np.log(m)) / se, df))
    return float(max(tdist.sf((est - np.log(1 - m)) / se, df), tdist.cdf((est - np.log(1 + m)) / se, df)))

def K(plant, meth, rod="exact", tel="poor", dev=None): return (plant, tel, rod, meth, dev or plant)
CON = [("P1", K("varied", "filter"), K("varied", "filter with validation-chosen unknown path", "unknown"), "below", .5),
       ("P2", K("varied", "filter"), K("varied", "best learned"), "below", .9),
       ("P3", K("structural", "filter"), K("structural", "best learned"), "below", .95),
       ("P4", K("varied", "filter + network correction"), K("varied", "filter"), "within", .05),
       ("P5", K("structural", "filter + linear correction"), K("structural", "filter"), "below", 1.0),
       ("P6", K("structural", "filter + network correction"), K("structural", "filter + linear correction"), "within", .05)]
res = []
for pid, a, b, kind, m in CON:
    X, Y = M[a], M[b]; est = float(np.log(ratio(X, Y, FAM)))
    d = boot(X, Y); se = float(d.std()); sr = float(boot(X, Y, seeds=False).std()); ss = float(boot(X, Y, runs=False).std())
    nsd = max(seedcount[a], seedcount[b]); df = welch(sr, ss, nsd)
    d2 = multiboot(X, Y)
    # analytic delta-method s.e. of the run component
    xs = {f: X[f].mean(0) for f in FAM}; ys = {f: Y[f].mean(0) for f in FAM}
    Sx, Sy = sum(v.mean() for v in xs.values()), sum(v.mean() for v in ys.values())
    delta = float(np.sqrt(sum(np.var(.5 * (xs[f] / Sx - ys[f] / Sy), ddof=1) / N for f in FAM)))
    ssr = np.std([.5 * np.log(sum(X[f][i].mean() for f in FAM) / Sy) for i in range(len(X["sine"]))])
    res.append(dict(id=pid, ratio=float(np.exp(est)), lo=float(np.exp(np.quantile(d, .025))), hi=float(np.exp(np.quantile(d, .975))),
                    se=se, se_runs=sr, se_seeds=ss, df=float(df), p=pval(est, se, kind, m, df), kind=kind, margin=m,
                    seeds=(seedcount[a], seedcount[b]), runs=N, rmse_a=float(np.sqrt(mse(X, FAM))), rmse_b=float(np.sqrt(mse(Y, FAM))),
                    check_lo=float(np.exp(np.quantile(d2, .025))), check_hi=float(np.exp(np.quantile(d2, .975))), check_se=float(d2.std()),
                    delta_se_runs=delta, check_p=pval(est, float(d2.std()), kind, m, df)))
alive = True
for rank, i in enumerate(np.argsort([r["p"] for r in res], kind="stable")):
    thr = .05 / (6 - rank); alive = alive and res[i]["p"] < thr
    res[i].update(holm_rank=rank + 1, holm_threshold=thr, met=bool(alive))
stored = json.loads((S / "contrasts_final.json").read_text())
diff = {}
for r, s in zip(res, stored):
    assert s["contrast"].startswith(r["id"])
    diff[r["id"]] = dict(ratio=r["ratio"] - s["ratio"], lo=r["lo"] - s["interval95"][0], hi=r["hi"] - s["interval95"][1],
                         p_rel=(r["p"] - s["p"]) / s["p"], df=r["df"] - s["df"], se_runs=r["se_runs"] - s["se_runs"],
                         se_seeds=r["se_seeds"] - s["se_seeds"], verdict_equal=r["met"] == s["met_after_holm"], runs_equal=r["runs"] == s["runs"])
    line = next(l for l in log if l.startswith(r["id"] + " "))
    want = f"{r['ratio']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"
    diff[r["id"]]["log_line_ratio_interval_verdict"] = want in line and f"p={r['p']:.2g} " in line and line.endswith("not met" if not r["met"] else " MET")
out["contrasts"] = res; out["difference_from_stored"] = diff

# ---- pooled table values (the paper's definitions) and comparison with the log
def per_run(x): return np.sqrt(np.concatenate([x[f].mean(0) for f in FAM if f in x]))
rows = []
for k, x in M.items():
    r = per_run(x)
    rows.append(dict(plant=k[0], telemetry=k[1], rod=k[2], method=k[3], developed_on=k[4], seeds=seedcount[k], families=len(x),
                     pooled=float(np.sqrt(mse(x, x))), median=float(np.median(r)), p95=float(np.quantile(r, .95)),
                     **{f: float(np.sqrt(x[f].mean())) if f in x else "" for f in FAM},
                     pooled_sine_step_load=float(np.sqrt(mse(x, THREE)))))
with open(OUT / "pooled_table_values.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
logv, head = {}, None
for l in log:
    g = re.fullmatch(rf"({kinds}) plants, (\w+) telemetry, rod (\w+): pooled RMSE at \+20 s \(pp\)", l)
    if g: head = g.groups(); continue
    g = re.fullmatch(r"   (.+?)\s*developed on (\w+)\s+([\d.]+)", l)
    if g and head: logv[(*head, g[1], g[2])] = g[3]
mism = [k for k, v in logv.items() if k not in M or f"{np.sqrt(mse(M[k], M[k])):.3f}" != v]
out["log_table"] = dict(entries=len(logv), keys=len(M), mismatches=mism)
out["win_percent"] = {pid: float(100 * np.mean(per_run(M[a]) < per_run(M[b]))) for pid, a, b, _, _ in CON}
(OUT / "results.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
np.savez_compressed(OUT / "arrays.npz", **{"|".join(k) + "|" + f: v for k, x in M.items() for f, v in x.items()})
print(json.dumps(out, indent=1, default=str))
