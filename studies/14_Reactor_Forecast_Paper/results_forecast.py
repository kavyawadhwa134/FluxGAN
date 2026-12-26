"""Part II (power forecasting): macros, tables and figures from saved files. Run through make_results.py.

    python -B make_results.py                              # reads ../../14_Reactor_Forecast_Paper/stage6
    python -B make_results.py --source COPY --out SCRATCH  # test on a copy; refuses to write into the paper folder

Method constants are checked against the study's source files, so a changed pipeline stops the build.
Results are filled only from final.csv.gz and contrasts_final.json of a frozen final test;
otherwise every result is written as PENDING. Works before and after prefreeze_audit/prefreeze.patch.
"""
import argparse
import ast
import csv
import gzip
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re

HERE = Path(__file__).resolve().parent
STUDY = Path(os.environ.get("FORECAST_STUDY", HERE))
# Development run of the pipeline (cluster job 121): settings and validation choices for Methods only, never Results.
DEVRUN = STUDY / "cluster_run_121"
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mpl"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif"})
FAMILIES = ("sine", "step", "ramp", "load", "noise")
POPS = ("varied", "structural")
POPNAME = {"varied": "equations right", "structural": "equations wrong"}
PEND = r"\pending{}"
# descriptive names for the pipeline's internal filter labels
DISPLAY = {"estimating": "coefficient-state filter", "estimating+conductance": "conductance-state filter",
           "offset": "rod-offset filter", "independent": "log-coefficient filter"}
IDS = ["P1", "P2", "P3", "P4", "P5", "P6"]
WORD = dict(zip(IDS, ["Pone", "Ptwo", "Pthree", "Pfour", "Pfive", "Psix"]))


def source(rel):
    base = STUDY.parent if rel.startswith("13_") else STUDY
    return (base / rel).read_text()


def need(rel, *snippets):
    text = source(rel)
    for s in snippets:
        if s not in text:
            raise SystemExit(f"{rel} no longer contains {s!r}; revise the paper before building.")


def literal(rel, pattern):
    m = re.search(pattern, source(rel), re.S | re.M)
    if not m:
        raise SystemExit(f"{rel}: pattern {pattern!r} not found")
    return ast.literal_eval(m.group(1))


def tex(s):
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def num(x):
    return rf"\num{{{x:g}}}"


def lambdas():
    return literal("stage6/final.py", r"^STRENGTH, LAMBDAS = \([^)]*\), (\([^)]*\))$")


def constants():
    """(macro name -> LaTeX) for settings, each tied to a line of source code."""
    c = {}
    f6, c6 = "stage6/final.py", "stage6/common6.py"
    need(f6, "SD, WALK = ", "STRENGTH, LAMBDAS = (0., .5, 1.), (", "B=4000, seed=12",
         "cap=150, patience=10", "range(4, 11)", "range(1, 11)", "range(1, 6)",
         "first_seed", "(200, 400, 600, 800)", "norm.isf(.05 / 6)", "v[str(n)] >= .9", "stride):", "O = np.arange(159, 310, stride)")
    need(c6, '"train": (1100000, 450), "val": (1200000, 40), "dev": (1500000, 100), "final": (31000000, 0)',
         "TAUS = (5., 15., 40., 100., 250.)", "range(1000000, 1000040)", '[.5, .6, 1.4, 1.5]', '[.8, 1.2]',
         "r.uniform(8e-3, 2.4e-2), r.uniform(100, 400)", "np.diag([.31**2, .30**2])", "[.04] * 6 + [.02, .003, .15, .06, bias_sd]",
         "[.00003] * 6 + [.00003, .00002, 0., 0., walk if bias_sd else 0.]")
    need("stage3/study.py", "ORIGINS = np.arange(159, 310, 12)", 'SEEN = ("sine", "step", "ramp")', "UNIT = np.array([2, 1.5, 1.2])",
         "10.0 ** np.arange(-3, 6)", "np.clip(k - w[..., 3], 0, 12) / 6", "CAP, PATIENCE = 200, 10")
    need("stage3/plant.py", "rng.uniform(.75, 1.25), rng.uniform(.9, 1.1)", "sd=.04, tau=40.", "lag, ok = 2, g.random(T) >= .10",
         "g.choice(np.arange(20, T - 12), 5, replace=False)", "g.integers(5, 11)", "s2.NOISE, 330")
    need("stage4/plant4.py", "g=rng.uniform(.9, 1.1), tau=rng.uniform(5, 20), curve=rng.uniform(-.2, .2)")
    need("stage2/sim.py", "WARM, T = 120, 300", "AF, AC, ROD = 2.6e-5, 1.2e-5 + .09 * 6.5e-4, 1.5e-4", "np.array([.30, .30, .05])",
         "np.clip(x, -2.6, 2.6)")
    need("stage4/run4.py", "for b in BACK:")
    need("stage3/evaluate.py", "BACK = np.arange(-120, -19, 10)", "STRENGTH = ")
    need("stage5/run5.py", 'ONE = {"conductance only": "g", "delay only": "tau", "curvature only": "curve"}', "g=1., tau=.5, curve=0.")
    need("stage5/adaptive5.py", "f_sd=.15, w_sd=.06", "np.r_[np.full(8, -np.inf), .3, .6, -50, .6], np.r_[np.full(8, np.inf), 2., 1.6, 50, 1.6]")
    need(f6, "if all(v[str(n)] >= .9 for v in reachable)), 800)", 'h == 160:\n        m = search.train(kind, a, b, best_cfg(kind, pop)',
         "seeds = (1,) if kind == \"ridge\" else (1, 2, 3)", '_{what}_40_1.pt')
    need("cluster_run_121/fluxgan-cpu-fallback-121.log", "Stage 6 learn", "Stage 6 choose", "Stage 6 seeds", "Stage 6 devcheck", "Stage 6 power")
    g = "13_Twin_Forecast_Review/physics20/generate.py"
    need(g, "GEN=2e-5", "G=1./320", "W=1./15")
    beta = literal(g, r"^BETA_I=np\.array\((\[.*?\])\)")
    lam = literal(g, r"^DECAY=np\.array\((\[.*?\])\)")
    sd = literal(f6, r"^SD, WALK = (\([^)]*\)), \(")
    walk = literal(f6, r"^SD, WALK = \([^)]*\), (\([^)]*\))$")
    lst = lambda v: ", ".join(num(x) for x in v)
    c.update(BiasGrid=lst(sd), WalkGrid=lst(walk), StrengthGrid=lst((0, .5, 1)), LambdaGrid=lst(lambdas()),
             TauGrid=lst((5, 15, 40, 100, 250)), FcHorizon="20", History="160", ShortHistory="40", Record="330", WarmUp="120",
             NOrigins=str(len(range(159, 310, 12))), FirstOrigin="159", LastOrigin=str(list(range(159, 310, 12))[-1]),
             OriginStep="12", NTrainOrigins=str(len(range(159, 310, 10))), NTrain="450", NVal="40", NDev="100", NSearch="150",
             NSeeds="10", NFewSeeds="3", NRodSeeds="5", NBoot=r"\num{4000}", NPriorRuns="40", FinalSeed=r"\num{31000000}",
             NoiseP=r"\num{0.30}", NoiseT=r"\num{0.30}", NoiseR=r"\num{0.05}")
    code = source(f6)
    welch, resume = "def welch_df(" in code, "resume=True" in code
    c["DfText"] = (r"Welch--Satterthwaite degrees of freedom that combine the run component ($R-1$) and the training-seed component"
                   if welch else r"$\nu=R-1$ degrees of freedom")
    c["OnceText"] = (r"an interrupted execution can only be resumed under the same lock, and a second complete execution is refused"
                     if resume else r"an exclusive marker prevents a second execution")
    c.update(training_constants())
    return c, beta, lam


def found(rel, pattern):
    """Groups of the first match in a source file; stops the build if the line has changed."""
    m = re.search(pattern, source(rel))
    if not m:
        raise SystemExit(f"{rel}: pattern {pattern!r} not found")
    return m.groups()


def dec(x):
    return f"{float(x):g}"


def training_constants():
    s5, s3, s2n = "stage5/search.py", "stage3/study.py", "stage2/learn.py"
    need(s5, "x[:, :-40].reshape(len(x), 30, 4, 4)", "[nn.Linear(n + extra if not layers else 2 * hidden, 2 * hidden), nn.SiLU(), nn.Dropout(drop)]",
         "torch.optim.AdamW", "nn.utils.clip_grad_norm_(net.parameters(), 1.)", "v < best * (1 - 1e-4)")
    need(s2n, "return .5 * d.mean() + .5 * d[:, -1].mean()")
    need(s3, "UNIT = np.array([2, 1.5, 1.2])", "e = (last - [100, 580, 55]) / UNIT", "np.linalg.solve(G + lam * np.eye(len(G)), r)")
    factor, patience = found(s5, r"factor=(\.\d+), patience=(\d+)\)")
    lo, hi = found(s3, r"10\.0 \*\* np\.arange\((-?\d+), (\d+)\)")
    hidden, = found(s2n, r"hidden=(\d+)\)")
    head, = found(s2n, r"nn\.Linear\(n \+ extra, (\d+)\)")
    lr, wd = found(s3, r"lr=([\de.-]+), weight_decay=([\de.-]+)\)")
    cpat, = found(s3, r"ReduceLROnPlateau\(opt, factor=\.4, patience=(\d+)\)")
    batch, = found(s3, r"split\((\d+)\):")
    back = found("stage3/evaluate.py", r"BACK = np\.arange\((-\d+), (-\d+), (\d+)\)")
    hind = list(range(*map(int, back)))
    trials = {len(literal(s5, rf"^{k} = (\[.*?\])\n(?=LSTM|\n)")) for k in ("MLP", "LSTM")}
    assert len(trials) == 1
    # Final-run versions replace these placeholders when a frozen result is present.
    # PyTorch is optional for rebuilding tables from saved scores.
    try:
        torch_version = metadata.version("torch")
    except metadata.PackageNotFoundError:
        torch_version = PEND
    return dict(NSteps="70", LRFactor=dec(factor), LRPatience=patience, ClipNorm="1", StopPatience="10", MinGain="1e-4",
                EpochCap="150", RidgeLo=str(int(lo)), RidgeHi=str(int(hi) - 1), CompHead=head, CompHidden=hidden, CompLR=dec(lr),
                CompWD=dec(wd), CompBatch=batch, CompLRPatience=cpat, CompCap="200", NHindcast=str(len(hind)),
                HindFirst=str(-hind[0]), HindLast=str(-hind[-1]), NTrials=str(trials.pop()),
                PyVersion=".".join(platform.python_version_tuple()[:2]), TorchVersion=torch_version, NumpyVersion=metadata.version("numpy"),
                ScipyVersion=metadata.version("scipy"))


def filter_tables(out):
    """Fixed filter settings and selection budgets, read from the source."""
    f6, c6, a5, f3 = "stage6/final.py", "stage6/common6.py", "stage5/adaptive5.py", "stage3/filters.py"
    fsd, wsd = found(f6, r"dict\(f_sd=([.\d]+), w_sd=([.\d]+), bias_sd=b")
    gsd, = found(f6, r"extra = dict\(g_sd=([.\d]+)\)")
    qc, qf, qt = found(a5, r"Q = np\.diag\(np\.r_\[s2\.Z0\[:6\] \* ([\de.-]+), ([.\d]+), ([.\d]+), 0\., 0\., walk, 0\.\]\*\*2\)")
    need(f3, f"Q = np.diag(np.r_[s2.Z0[:6] * {qc}, {qf}, {qt}, walk]**2) * drift")
    need(a5, "from filters import R, tables")
    rp, rt = found(f3, r"R = np\.diag\(\[([.\d]+)\*\*2, ([.\d]+)\*\*2\]\)")
    lo = [x for x in found(a5, r"lo, hi = np\.r_\[np\.full\(8, -np\.inf\), ([^\]]+)\]")[0].split(", ")]
    hi = [x for x in found(a5, r"np\.r_\[np\.full\(8, np\.inf\), ([^\]]+)\]")[0].split(", ")]
    ic, itf, itc, ifs, iws = found(c6, r"\[([.\d]+)\] \* 6 \+ \[([.\d]+), ([.\d]+), ([.\d]+), ([.\d]+), bias_sd\]")
    jc, jtf, jtc = found(c6, r"q = np\.diag\(np\.square\(\[([.\d]+)\] \* 6 \+ \[([.\d]+), ([.\d]+), 0\., 0\.")
    irp, irt = found(c6, r"r = np\.diag\(\[([.\d]+)\*\*2, ([.\d]+)\*\*2\]\)")
    n = lambda x: rf"\num{{{dec(x)}}}"
    pair = lambda a, b: f"{n(a)}, {n(b)}"
    bound = lambda i: rf"$[{dec(lo[i])},{dec(hi[i])}]$"
    rows = [
        rf"Initial s.d., precursors & nominal prior & nominal prior & {n(ic)} relative",
        rf"Initial s.d., $T_f$, $T_c$ & nominal prior & nominal prior & {pair(itf, itc)} relative",
        rf"Initial s.d., $f$, $w$ & {pair(fsd, wsd)} & not estimated & {pair(ifs, iws)} (of logarithm)",
        rf"Initial s.d., $g$ & {n(gsd)} (conductance variant) & not estimated & not estimated",
        r"Initial s.d., rod bias & grid, or zero & grid, non-zero & grid, or zero",
        rf"Process s.d., precursors & {n(qc)} relative & {n(qc)} relative & {n(jc)} relative",
        rf"Process s.d., $T_f$, $T_c$ & {pair(qf, qt)}\,\si{{\kelvin}} & {pair(qf, qt)}\,\si{{\kelvin}} & {pair(jtf, jtc)} relative",
        r"Process s.d., $f$, $w$, $g$ & zero & -- & zero",
        r"Process s.d., rod bias & walk grid & walk grid & walk grid",
        rf"Measurement s.d. (pp; \si{{\kelvin}}) & {pair(rp, rt)} & {pair(rp, rt)} & {pair(irp, irt)}",
        rf"Bounds & $f$ {bound(0)}; $w$ {bound(1)}; $g$ {bound(3)}; bias {bound(2)} & none & none",
    ]
    cols = r">{\raggedright\arraybackslash}p{0.25\linewidth}" + r">{\raggedright\arraybackslash}p{0.21\linewidth}" * 3
    write(out, "tab_priors.tex", table(cols, "Quantity & Coefficient- and conductance-state & Rod-offset & Log-coefficient", rows))

    sd = literal(f6, r"^SD, WALK = (\([^)]*\)), \(")
    walk = literal(f6, r"^SD, WALK = \([^)]*\), (\([^)]*\))$")
    need(f6, "pairs = [(0., 0.)] + [(b, w) for b in SD for w in WALK]", 'for b, w in pairs[1:]]')
    full = len(sd) * len(walk) + 1
    nfilter = 3 * full + (full - 1)
    lams = found(f6, r"STRENGTH, LAMBDAS = \([^)]*\), \(([^)]*)\)")[0].split(",")
    r0, r1 = found("stage3/study.py", r"10\.0 \*\* np\.arange\((-?\d+), (\d+)\)")
    nridge = int(r1) - int(r0)
    nnet = len(literal("stage5/search.py", r"^MLP = (\[.*?\])\n(?=LSTM|\n)"))
    rows = [rf"Physics filter (four variants) & {nfilter} settings & validation, exact rod path",
            rf"Window fit & {len(lams)} shrinkage strengths & validation",
            rf"MLP; LSTM & {nnet} trials each; 3 correction strengths & 150 runs per family, one seed; strengths at 450",
            rf"Ridge forecaster & {nridge} penalties; 3 correction strengths & 450 runs per family",
            rf"Network correction & {nnet} MLP configurations & 450 runs per family, one seed",
            rf"Linear correction & {nridge} penalties & 450 runs per family"]
    write(out, "tab_budgets.tex", table(r">{\raggedright\arraybackslash}p{0.22\linewidth}>{\raggedright\arraybackslash}p{0.34\linewidth}>{\raggedright\arraybackslash}p{0.36\linewidth}", "Method & Candidates & Selection data", rows))
    return str(nfilter)


def write(out, name, text):
    (out / name).write_text("% generated by make_results.py; do not edit\n" + text + "\n")


def table(cols, head, rows):
    return "\n".join([rf"\begin{{tabular}}{{{cols}}}", r"\toprule", head + r" \\", r"\midrule",
                      *[r if r == r"\midrule" else r + r" \\" for r in rows], r"\bottomrule", r"\end{tabular}"])


def setting_text(kind, s):
    if kind == "offset":
        return rf"rod offset, prior s.d.\ {num(s[1])}, walk {num(s[2])}"
    return ", ".join(rf"{tex({'bias_sd': 'bias s.d.', 'walk': 'walk', 'f_sd': 'feedback s.d.', 'w_sd': 'heat-removal s.d.', 'g_sd': 'conductance s.d.'}[k])} {num(v)}" for k, v in s.items())


def stale(F):
    """True if the saved window-fit choice predates the widened penalty grid (no grid-edge flag)."""
    return len(lambdas()) > 5 and any("on_grid_edge" not in F[p]["window"] for p in POPS)


def selections(src, m, out):
    """Validation choices (settings only, never scores). These describe methods, not results."""
    F = json.loads((src / "filters.json").read_text()) if (src / "filters.json").is_file() else None
    cpath = src / "choices.json"
    if not cpath.is_file() and src == (STUDY / "stage6").resolve():
        cpath = DEVRUN / "choices.json"
        strip = lambda d: {p: {k: v for k, v in q.items() if k != "window"} for p, q in d.items()}
        if strip(F) != strip(json.loads((DEVRUN / "filters.json").read_text())):
            raise SystemExit("stage6/filters.json differs from the development run; revise the paper before building.")
    C = json.loads(cpath.read_text()) if cpath.is_file() else None
    rows = []
    for p, P in zip(POPS, ("Right", "Wrong")):
        if F:
            k = F[p]["chosen"]
            m[f"Filter{P}"] = DISPLAY[k]
            m[f"Lambda{P}"] = PEND if stale(F) else num(F[p]["window"]["lambda"])
            edge = [n for n, v in F[p].items() if n != "window" and isinstance(v, dict) and v.get("on_grid_edge")]
            if not stale(F) and F[p]["window"]["lambda"] in (lambdas()[0], lambdas()[-1]):
                edge.append("window fit")
            m[f"Edge{P}"] = ", ".join(DISPLAY.get(e, e) for e in edge if e != "window fit") or "none"
            if k in edge:
                raise SystemExit("the selected filter lies on a grid edge; revise the limitations text")
            for name in ("estimating", "estimating+conductance", "offset", "independent"):
                rows.append(f"{POPNAME[p]} & {DISPLAY[name]}{' (selected)' if name == k else ''} & {setting_text(name, F[p][name]['setting'])} & {'yes' if F[p][name]['on_grid_edge'] else 'no'}")
        else:
            m.update({f"Filter{P}": PEND, f"Lambda{P}": PEND, f"Edge{P}": PEND})
        for what, W in (("known", "Known"), ("unknown", "Unknown")):
            if C:
                name = C[p][what]
                if name.startswith("filter+"):
                    m[f"Comp{W}{P}"] = f"the selected filter with the {tex(name[7:])} path"
                else:
                    kind, s = name.split("|")
                    m[f"Comp{W}{P}"] = {'mlp': 'MLP', 'lstm': 'LSTM', 'ridge': 'ridge'}[kind] + " with " + (rf"recent-error strength {num(float(s))}" if float(s) else "the recent-error correction switched off")
            else:
                m[f"Comp{W}{P}"] = PEND
        if C:
            names = [n for n in ("held", "trend", "learned rod")]
            m[f"Path{P}"] = min(names, key=lambda n: C[p]["validation"]["unknown"][f"filter+{n}"])
        else:
            m[f"Path{P}"] = PEND
    # How far the window fit is behind the selected filter on the validation runs (a selection score, not a result).
    if F and stale(F):
        m["WindowNote"] = (r"The grid was widened after the development result of this baseline had been seen. "
                           r"The selection on the wider grid is made before the freeze and has not yet been made.")
    elif F:
        worst = max(POPS, key=lambda p: F[p]["window"]["val"] / F[p][F[p]["chosen"]]["val"])
        lams = (F[p]["window"]["lambda"] in (lambdas()[0], lambdas()[-1]) for p in POPS)
        note = ("The grid was widened after the development result of this baseline had been seen. " if len(lambdas()) > 5 else "") + ("A selected value lies at the end of this grid, so the baseline may be weaker than it could be. " if any(lams) else "")
        m["WindowNote"] = note + (rf"With {'right' if worst == 'varied' else 'wrong'} equations its validation loss is \num{{{F[worst]['window']['val']:.3f}}}, "
                                  rf"against \num{{{F[worst][F[worst]['chosen']]['val']:.3f}}} for the selected filter.")
    else:
        m["WindowNote"] = PEND
    if F:
        note = (rf"Some selected values lie at the end of their grids among filters that were not chosen "
                rf"(equations right: {m['EdgeRight']}; wrong: {m['EdgeWrong']}).")
        if stale(F):
            m["LambdaNote"] = ""
        else:
            m["LambdaNote"] = rf" (selected with right equations: {m['LambdaRight']}; with wrong equations: {m['LambdaWrong']})"
            flagged = [POPNAME[p].split()[1] for p in POPS if F[p]["window"]["lambda"] in (lambdas()[0], lambdas()[-1])]
            if flagged:
                note += rf" The selected shrinkage of the window fit is also at a grid end (equations {' and '.join(flagged)})."
        m["EdgeNote"] = note
    else:
        m["LambdaNote"], m["EdgeNote"] = "", PEND
    write(out, "tab_filters.tex", table(r"l>{\raggedright\arraybackslash}p{0.22\linewidth}>{\raggedright\arraybackslash}p{0.38\linewidth}l", "Plants & Filter & Selected setting & Grid edge",
                                        rows or [rf"\multicolumn{{4}}{{c}}{{{PEND}}}"]))


def search_table(out, m, src):
    """Search trials, with the trial of lowest validation loss per network and population marked."""
    with open(DEVRUN / "search.csv") as s:
        found_rows = list(csv.DictReader(s))
    rows = []
    for kind in ("MLP", "LSTM"):
        trials = literal("stage5/search.py", rf"^{kind} = (\[.*?\])\n(?=LSTM|\n)")
        best = {}
        for pop in POPS:
            q = [r for r in found_rows if r["kind"] == kind.lower() and r["population"] == pop]
            if sorted(int(r["config"]) for r in q) != list(range(len(trials))) or any(
                    float(r["lr"]) != trials[int(r["config"])][3] or int(r["hidden"]) != trials[int(r["config"])][0] for r in q):
                raise SystemExit("search.csv does not match the trial list in search.py")
            best[pop] = int(min(q, key=lambda r: float(r["val"]))["config"])
        for i, c in enumerate(trials):
            mark = ", ".join(POPNAME[p].split()[1] for p in POPS if best[p] == i) or "--"
            rows.append(" & ".join([kind, str(i + 1), *[rf"\num{{{v:g}}}" for v in c], mark]))
    write(out, "tab_search.tex", table("lrrrrrrrl", r"Network & Trial & Width & Depth & Dropout & Learning rate & Weight decay & Batch & Chosen (eq.)", rows))
    cpath = src / "choices.json"
    C = json.loads((cpath if cpath.is_file() else DEVRUN / "choices.json").read_text())
    for p, P in zip(POPS, ("Right", "Wrong")):
        m[f"CorrTrial{P}"] = str(C[p]["correction_config"] + 1)


def sample_size(m, src, final):
    """Run count and the contrasts left out of the power rule, as set by the development check."""
    path = src / "power.json"
    power = json.loads((path if path.is_file() else DEVRUN / "power.json").read_text())
    missed = [k.split()[0] for k, v in power["by_contrast"].items() if not v["development_point_meets_margin"]]
    # the text states that in the development check the learned forecaster beat the filter on P3
    dpath = src / "contrasts_dev.json"
    devcon = json.loads((dpath if dpath.is_file() else DEVRUN / "contrasts_dev.json").read_text())
    if missed != ["P3"] or devcon[2]["ratio"] <= 1 or not devcon[2]["contrast"].startswith("P3"):
        raise SystemExit("the development check no longer matches the P3 statement in the text; revise it")
    m["DevMissed"] = ", ".join(missed) or "none of the contrasts"
    if not final:
        m["FinalRuns"] = rf"\num{{{power['runs_per_family']}}}"


def load_final(src):
    """Return (rows, contrasts, lock) only for a consistent frozen final test, else None."""
    f, j = src / "final.csv.gz", src / "contrasts_final.json"
    if not f.is_file() or not j.is_file():
        return None
    for name in ("lock.json", "filters.json", "choices.json"):
        if not (src / name).is_file():
            raise SystemExit(f"final results exist but {name} is missing")
    marker = src / "final_started.json"
    if not marker.is_file() and src == (STUDY / "stage6").resolve():
        # the cluster's copy of the run keeps the start marker; use it only if it is a copy of the same run
        run = STUDY / "final_result"
        for name in ("lock.json", "final.csv.gz", "contrasts_final.json"):
            if not (run / name).is_file() or (run / name).read_bytes() != (src / name).read_bytes():
                raise SystemExit(f"final_result/{name} differs from stage6/{name}")
        marker = run / "final_started.json"
    if not marker.is_file():
        raise SystemExit("final results exist but final_started.json is missing")
    lock = json.loads((src / "lock.json").read_text())
    started = json.loads(marker.read_text())
    if started["lock_sha256"] != sha256((src / "lock.json").read_bytes()).hexdigest():
        raise SystemExit("final_started.json does not match lock.json")
    for rel, h in lock["sha256"].items():
        if rel.startswith("stage6/") and rel.count("/") == 1 and (src / rel[7:]).is_file():
            if sha256((src / rel[7:]).read_bytes()).hexdigest() != h:
                raise SystemExit(f"{rel} changed after the freeze")
    D = {}
    with gzip.open(f, "rt", newline="") as s:
        for r in csv.DictReader(s):
            D.setdefault((r["plant"], r["telemetry"], r["rod"], r["method"], r["developed_on"]), {}).setdefault(r["family"], {}).setdefault(int(r["seed"]), {})[int(r["run"])] = float(r["mse20"])
    D = {k: {fam: np.array([[v[s][i] for i in sorted(v[s])] for s in sorted(v)]) for fam, v in q.items()} for k, q in D.items()}
    con = json.loads(j.read_text())
    if [c["contrast"][:2] for c in con] != IDS:
        raise SystemExit("unexpected contrast list")
    n = lock["runs_per_family"]
    for k, fam in D.items():
        want = set(FAMILIES) if (k[0] in POPS and k[1] == "poor" and k[2] in ("exact", "unknown")) else {"sine", "step", "load"}
        if set(fam) != want or any(a.shape[1] != n or not np.isfinite(a).all() for a in fam.values()):
            raise SystemExit(f"incomplete rows for {k}")
    return D, con, lock


ARMS = {"P1": (("varied", "poor", "exact", "filter"), ("varied", "poor", "unknown", "filter with validation-chosen unknown path")),
        "P2": (("varied", "poor", "exact", "filter"), ("varied", "poor", "exact", "best learned")),
        "P3": (("structural", "poor", "exact", "filter"), ("structural", "poor", "exact", "best learned")),
        "P4": (("varied", "poor", "exact", "filter + network correction"), ("varied", "poor", "exact", "filter")),
        "P5": (("structural", "poor", "exact", "filter + linear correction"), ("structural", "poor", "exact", "filter")),
        "P6": (("structural", "poor", "exact", "filter + network correction"), ("structural", "poor", "exact", "filter + linear correction"))}
LABEL = {"P1": "Same filter: known / unknown rod path", "P2": "Filter / selected learned method", "P3": "Filter / selected learned method",
         "P4": "Filter + network / filter", "P5": "Filter + linear / filter", "P6": "Network / linear correction"}
PLANTS = {"P1": "right", "P2": "right", "P3": "wrong", "P4": "right", "P5": "wrong", "P6": "wrong"}
CRIT = {"P1": r"upper bound below \num{0.50}", "P2": r"upper bound below \num{0.90}", "P3": r"upper bound below \num{0.95}",
        "P4": r"within $1\pm\num{0.05}$", "P5": r"upper bound below \num{1.00}", "P6": r"within $1\pm\num{0.05}$"}


def pooled(x):                      # RMSE: seeds and runs averaged within family, families weighted equally
    return float(np.sqrt(np.mean([a.mean() for a in x.values()])))


def per_run(x):                     # seed-averaged MSE of every run, as RMSE
    return np.sqrt(np.concatenate([x[f].mean(0) for f in FAMILIES if f in x]))


def results(data, m, out):
    f3 = lambda v: rf"\num{{{v:.3f}}}"
    con_rows = []
    for i, pid in enumerate(IDS):
        w = WORD[pid]
        if data:
            D, con, _ = data
            c = con[i]
            a, b = (D[(*k, k[0])] for k in ARMS[pid])
            if not np.isclose(pooled(a) / pooled(b), c["ratio"], rtol=1e-8):
                raise SystemExit(f"{pid}: final.csv and contrasts_final.json disagree")
            p = r"$<\num{0.001}$" if c["p"] < .001 else rf"\num{{{c['p']:.3f}}}"
            m.update({f"Ratio{w}": f3(c["ratio"]), f"Low{w}": f3(c["interval95"][0]), f"High{w}": f3(c["interval95"][1]),
                      f"Pval{w}": p, f"Outcome{w}": "met" if c["met_after_holm"] else "not met",
                      f"RmseA{w}": f3(pooled(a)), f"RmseB{w}": f3(pooled(b)), f"Diff{w}": f3(pooled(a) - pooled(b)),
                      f"Win{w}": rf"\num{{{100 * np.mean(per_run(a) < per_run(b)):.0f}}}\,\%"})
        else:
            m.update({f"{k}{w}": PEND for k in ("Ratio", "Low", "High", "Pval", "Outcome", "RmseA", "RmseB", "Diff", "Win")})
        g = lambda k: m[f"{k}{w}"]
        interval = f"[{g('Low')}, {g('High')}]" if data else PEND
        con_rows.append(f"{pid} & {PLANTS[pid]} & {LABEL[pid]} & {CRIT[pid]} & {g('Ratio')} & {interval} & {g('Pval')} & {g('Outcome')}")
    rag = lambda w: rf">{{\raggedright\arraybackslash}}p{{{w}\linewidth}}"
    write(out, "tab_contrasts.tex", table("ll" + rag(.22) + rag(.15) + "llll", r"& Eq. & Comparison (first / second) & Criterion & Ratio & \SI{95}{\percent} interval & $p$ & Outcome", con_rows))

    head = r"Method & Pooled & Median & P95 & " + " & ".join(f + ("$^{*}$" if f in ("load", "noise") else "") for f in FAMILIES)
    conds = [("tab_exact_right.tex", ("varied", "poor", "exact")), ("tab_exact_wrong.tex", ("structural", "poor", "exact")),
             ("tab_unknown_right.tex", ("varied", "poor", "unknown")), ("tab_unknown_wrong.tex", ("structural", "poor", "unknown"))]
    for name, cond in conds:
        rows = []
        if data:
            keys = sorted((k for k in data[0] if k[:3] == cond), key=lambda k: pooled(data[0][k]))
            for k in keys:
                x = data[0][k]
                r = per_run(x)
                rows.append(" & ".join([tex(DISPLAY.get(k[3], k[3])), f3(pooled(x)), f3(np.median(r)), f3(np.quantile(r, .95)),
                                        *[f3(float(np.sqrt(x[f].mean()))) for f in FAMILIES]]))
        write(out, name, table(rag(.27) + "r" * 8, head, rows or [rf"\multicolumn{{9}}{{c}}{{{PEND}}}"]))

    sec = [("Clean telemetry, equations right", ("varied", "clean", "exact")), ("Clean telemetry, equations wrong", ("structural", "clean", "exact")),
           ("Imperfect rod plan, equations right", ("varied", "poor", "imperfect")), ("Imperfect rod plan, equations wrong", ("structural", "poor", "imperfect")),
           ("Conductance error only", ("conductance only", "poor", "exact")), ("Feedback delay error", ("delay only", "poor", "exact")),
           ("Rod-worth curvature error only", ("curvature only", "poor", "exact")), ("Unseen absorber term", ("poison", "poor", "exact")),
           ("Coefficients outside training range", ("outside", "poor", "exact"))]
    methods = ["filter", "filter + linear correction", "filter + network correction", "best learned", "window fit"]
    rows = []
    for label, cond in sec:
        for dev in POPS:
            if cond[0] in POPS and cond[0] != dev:
                continue
            cells = [f3(pooled(data[0][(*cond, k, dev)])) if data and (*cond, k, dev) in data[0] else (PEND if not data else "--") for k in methods]
            rows.append(" & ".join([label, POPNAME[dev].split()[1], *cells]))
    if data:                             # the matched reference for these rows: primary condition on the same three families
        ref = [" & ".join(["Poor telemetry, exact path (reference)", POPNAME[p].split()[1],
                           *[f3(pooled(three(data[0][(p, "poor", "exact", k, p)]))) for k in methods]]) for p in POPS]
        rows = ref + [r"\midrule", *rows]
    write(out, "tab_secondary.tex", table(rag(.3) + "lrrrrr", "Condition & Fitted on eq. & Filter & + linear & + network & Learned & Window fit", rows))
    secondary(data, m, out)

    if data:
        n_met = sum(c["met_after_holm"] for c in data[1])
        lock = data[2]
        m.update(Status=rf"The final test was run once after the freeze of {tex(lock['frozen_utc'][:10])}.",
                 AbstractOutcome=rf"In that test, the number of the six contrasts that met their criterion after Holm correction was {n_met}.",
                 FinalRuns=rf"\num{{{lock['runs_per_family']}}}", FreezeDate=tex(lock["frozen_utc"][:10]), NMet=str(n_met))
        v = lock["versions"]             # versions of the frozen run, not of the machine building the paper
        m.update(PyVersion=".".join(v["python"].split()[0].split(".")[:2]), TorchVersion=v["torch"].split("+")[0],
                 NumpyVersion=v["numpy"], ScipyVersion=v["scipy"])
    else:
        m.update(Status=r"\textbf{The final test has not been run.} Every result of Part II is marked as pending.",
                 AbstractOutcome=r"The final test of the second study has not yet been run, and no result is reported for it.",
                 FinalRuns=PEND, FreezeDate=PEND, NMet=PEND)


THREE = ("sine", "step", "load")


def three(x):
    return {f: x[f] for f in THREE}


def ratio(x, y):
    return pooled(x) / pooled(y)


def secondary(data, m, out):
    """Descriptive ratios that qualify the primary contrasts. Point estimates only; no tests."""
    if not data:
        for name in ("tab_byfamily.tex", "tab_ratios.tex", "tab_filterfail.tex"):
            write(out, name, table("l", "Ratios", [PEND]))
        return
    D, con, _ = data
    f3 = lambda v: rf"\num{{{v:.3f}}}"

    def get(method, pop="varied", dev=None, rod="exact", tel="poor"):
        return D[(pop, tel, rod, method, dev or pop)]

    rows = []
    for pid in IDS:
        a, b = (D[(*k, k[0])] for k in ARMS[pid])
        fam = {f: float(np.sqrt(a[f].mean() / b[f].mean())) for f in FAMILIES}
        ra, rb = per_run(a), per_run(b)
        rows.append(" & ".join([pid, *[f3(fam[f]) for f in FAMILIES], f3(np.median(ra) / np.median(rb)),
                                f3(np.quantile(ra, .95) / np.quantile(rb, .95)), rf"\num{{{100 * np.mean(ra < rb):.0f}}}"]))
        w = WORD[pid]
        m.update({f"FamMin{w}": f3(min(fam.values())), f"FamMax{w}": f3(max(fam.values())), f"Three{w}": f3(ratio(three(a), three(b))),
                  f"Median{w}": f3(np.median(ra) / np.median(rb)), f"Tail{w}": f3(np.quantile(ra, .95) / np.quantile(rb, .95))})
        m.update({f"Fam{f.title()}{w}": f3(v) for f, v in fam.items()})
        n = max(len(a["sine"]), len(b["sine"]))
        seeds = [np.sqrt(np.mean([a[f][i if len(a[f]) > 1 else 0].mean() for f in FAMILIES]) /
                         np.mean([b[f][i if len(b[f]) > 1 else 0].mean() for f in FAMILIES])) for i in range(n)]
        m.update({f"SeedMin{w}": f3(min(seeds)), f"SeedMax{w}": f3(max(seeds))})
    write(out, "tab_byfamily.tex", table("l" + "r" * 8, r"& sine & step & ramp & load$^{*}$ & noise$^{*}$ & Median & P95 & Runs lower (\%)", rows))

    cond = [("Poor telemetry, exact path", "Ref", ("varied", "poor", "exact")), ("Clean telemetry", "Clean", ("varied", "clean", "exact")),
            ("Imperfect rod plan", "Imp", ("varied", "poor", "imperfect")), ("Conductance error only", "Cond", ("conductance only", "poor", "exact")),
            ("Feedback delay error", "Delay", ("delay only", "poor", "exact")), ("Rod-worth curvature error only", "Curv", ("curvature only", "poor", "exact")),
            ("Unseen absorber term", "Unseen", ("poison", "poor", "exact")), ("Coefficients outside training range", "Out", ("outside", "poor", "exact"))]
    pairs = [("FL", "filter", "best learned"), ("LF", "filter + linear correction", "filter"),
             ("NF", "filter + network correction", "filter"), ("NL", "filter + network correction", "filter + linear correction")]
    rows = []
    for label, key, (plant, tel, rod) in cond:
        for dev, P in zip(POPS, ("Right", "Wrong")):
            pl = dev if plant == "varied" else plant
            x = {k: three(D[(pl, tel, rod, k, dev)]) for k in ("filter", "best learned", "filter + linear correction", "filter + network correction")}
            vals = [f3(ratio(x[a], x[b])) for _, a, b in pairs]
            m.update({f"{tag}{key}{P}": v for (tag, _, _), v in zip(pairs, vals)})
            m[f"Filt{key}{P}"] = f3(pooled(x["filter"]))
            rows.append(" & ".join([label, POPNAME[dev].split()[1], *vals]))
    write(out, "tab_ratios.tex", table(r">{\raggedright\arraybackslash}p{0.36\linewidth}lrrrr",
          "Condition & Eq. & Filter/learned & Linear/filter & Network/filter & Network/linear", rows))

    # Every physics filter developed on right equations, on the plants that differ from them (three families, descriptive).
    filters = (("Sel", "filter"), ("CoefState", "filter: estimating"), ("CondState", "filter: estimating+conductance"),
               ("Offset", "filter: offset"), ("Learned", "best learned"))
    rows = []
    for label, key, (plant, tel, rod) in cond:
        if key in ("Clean", "Imp"):
            continue
        pl = "varied" if plant == "varied" else plant
        v = {tag: f3(pooled(three(D[(pl, tel, rod, name, "varied")]))) for tag, name in filters}
        m.update({f"Of{tag}{key}": x for tag, x in v.items()})
        rows.append(" & ".join([label + (" (reference)" if key == "Ref" else ""), *v.values()]))
        if key == "Ref":
            rows.append(r"\midrule")
    write(out, "tab_filterfail.tex", table(r">{\raggedright\arraybackslash}p{0.33\linewidth}rrrrr",
          "Condition & Selected (log-coeff.) & Coeff.-state & Conductance-state & Rod-offset & Learned", rows))

    for dev, P in zip(POPS, ("Right", "Wrong")):
        learned = get("best learned", dev)
        est = get("filter: estimating", dev)
        for tag, name in (("Est", "filter: estimating"), ("CondState", "filter: estimating+conductance"), ("Offset", "filter: offset")):
            m[f"Alt{tag}{P}"] = f3(ratio(get(name, dev), learned))
        for tag, s in (("Half", "x0.5"), ("Double", "x2.0")):
            x = get(f"filter: estimating, priors {s}", dev)
            m[f"Prior{tag}{P}"], m[f"Prior{tag}Learned{P}"] = f3(ratio(x, est)), f3(ratio(x, learned))
        avg = get("average of filter and best learned", dev)
        m[f"AvgFilter{P}"], m[f"AvgRmse{P}"] = f3(ratio(avg, get("filter", dev))), f3(pooled(avg))
        net = get("filter + network correction", dev)
        m[f"NetRmse{P}"] = f3(pooled(net))
        u = get("filter with validation-chosen unknown path", dev, rod="unknown")
        m[f"ImpUnknown{P}"] = f3(ratio(three(get("filter", dev, rod="imperfect")), three(u)))
        other = get("best without the rod plan", dev, rod="unknown")
        held = get("filter + held", dev, rod="unknown")
        m[f"UnknownLearned{P}"] = f3(ratio(u, other))
        m[f"UnknownLearnedMedian{P}"] = f3(np.median(per_run(u)) / np.median(per_run(other)))
        m.update({f"Held{f.title()}{P}": f3(float(np.sqrt(u[f].mean() / held[f].mean()))) for f in FAMILIES})


def placeholder(path, text):
    fig, ax = plt.subplots(figsize=(6.3, 2.2))
    ax.axis("off")
    ax.text(.5, .5, text, ha="center", va="center", fontsize=13)
    ax.add_patch(plt.Rectangle((.01, .02), .98, .96, fill=False, ls="--", transform=ax.transAxes))
    save(fig, path)


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None, "Creator": "make_results.py", "Producer": None})
    plt.close(fig)


def figures(data, out):
    # schematic of what is available at an issue time
    fig, ax = plt.subplots(figsize=(6.3, 1.9))
    ax.axvspan(-159, 0, color=".92")
    for x, y, s in [(-80, .78, "delivered packets, at most 160 s\n(power, coolant temperature, rod position, source time)"),
                    (11, .78, "forecast,\n20 s")]:
        ax.text(x, y, s, ha="center", va="center")
    ax.plot([-159, -2], [.45, .45], color="k")
    ax.plot([-2, 0], [.45, .45], color="k", ls=":")
    ax.plot([0, 20], [.45, .45], color="k", ls="--")
    ax.plot([20], [.45], "ko")
    ax.text(20, .30, "scored:\npower at +20 s", ha="center", va="top")
    ax.text(-4, .30, "delay (and losses)", ha="right", va="top")
    ax.text(-3, .57, "rod path over the horizon: exact, imperfect or unknown", ha="right", va="center", fontsize=6.5)
    ax.axvline(0, color="k", lw=.8)
    ax.set(xlim=(-165, 32), ylim=(0, 1), yticks=[], xlabel="time relative to issue (s)")
    ax.spines[["left", "right", "top"]].set_visible(False)
    save(fig, out / "fig_information.pdf")
    if not data:
        placeholder(out / "fig_contrasts.pdf", "PENDING: final test not run")
        placeholder(out / "fig_rmse.pdf", "PENDING: final test not run")
        return
    D, con, _ = data
    fig, ax = plt.subplots(figsize=(6.3, 2.4))
    for i, c in enumerate(con):
        lo, hi = c["interval95"]
        ax.errorbar(c["ratio"], i, xerr=[[c["ratio"] - lo], [hi - c["ratio"]]], fmt="o" if c["met_after_holm"] else "s",
                    color="k", mfc="k" if c["met_after_holm"] else "w", capsize=2)
        for b in ([1 - c["margin"], 1 + c["margin"]] if c["kind"] == "within" else [c["margin"]]):
            ax.plot([b, b], [i - .35, i + .35], color="C3", lw=1.2)
    ax.axvline(1, color=".6", lw=.6, ls=":")
    ax.set(yticks=range(6), yticklabels=IDS, xlabel="RMSE ratio at +20 s (red: margin; filled: criterion met)")
    ax.invert_yaxis()
    save(fig, out / "fig_contrasts.pdf")
    methods = ["filter", "filter + linear correction", "filter + network correction", "best learned", "window fit"]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.4), sharey=True)
    for ax, pop in zip(axes, POPS):
        v = [pooled(D[(pop, "poor", "exact", k, pop)]) for k in methods]
        ax.bar(range(len(v)), v, color=".55")
        ax.set_xticks(range(len(v)), ["filter", "+ linear", "+ network", "learned", "window"], rotation=35, ha="right")
        ax.set_title(POPNAME[pop])
    axes[0].set_ylabel("pooled RMSE at +20 s (pp)")
    save(fig, out / "fig_rmse.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=STUDY / "stage6")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()
    src, root = a.source.resolve(), a.out.resolve()
    if src != (STUDY / "stage6").resolve() and root.is_relative_to(HERE):
        raise SystemExit("A test source may not be written into the paper folder; give --out elsewhere.")
    gen, fig = root / "generated" / "forecast", root / "figures" / "forecast"
    gen.mkdir(parents=True, exist_ok=True), fig.mkdir(parents=True, exist_ok=True)

    m, beta, lam = constants()
    selections(src, m, gen)
    m["NFilterSettings"] = filter_tables(gen)
    data = load_final(src)
    results(data, m, gen)
    search_table(gen, m, src)
    sample_size(m, src, data)
    figures(data, fig)

    R = lambda a, b: rf"$\mathcal{{U}}({a},{b})$"
    n = lambda v: rf"\num{{{v}}}"
    plant = [
        r"Rod reactivity coefficient $a_r$ (per percentage point) & \num{1.5e-4}",
        r"Fuel temperature coefficient $a_f$ (\si{\per\kelvin}) & \num{2.6e-5}",
        r"Coolant coefficient $a_c$, temperature and density (\si{\per\kelvin}) & $\num{1.2e-5}+\num{0.09}\times\num{6.5e-4}$",
        r"Generation time $\Lambda$ (\si{\second}) & \num{2e-5}",
        r"Fuel-to-coolant conductance $G$; removal coefficient $W$ (\si{\per\kelvin}) & $1/\num{320}$; $1/\num{15}$",
        r"Fuel and coolant time constants $\tau_f$, $\tau_c$ (\si{\second}) & \num{6}; \num{3}",
        r"Reference values: rod; fuel, coolant and inlet temperature & \num{55}; \SI{900}{\kelvin}, \SI{580}{\kelvin}, \SI{565}{\kelvin}",
        rf"Feedback scale $f$ (all varied plants) & {R(n(0.75), n(1.25))}",
        rf"Heat-removal scale $w$ (all varied plants) & {R(n(0.9), n(1.1))}",
        rf"Conductance scale $g$ (wrong equations) & {R(n(0.9), n(1.1))}",
        rf"Feedback delay $\tau_d$ (wrong equations, \si{{\second}}) & {R(n(5), n(20))}",
        rf"Rod-worth curvature $\kappa$ (wrong equations) & {R(n(-0.2), n(0.2))}",
        r"Disturbance: stationary s.d.\ (percentage points); correlation time & \num{0.04}; \SI{40}{\second}",
        r"Rod signal limit about \num{55} (percentage points) & $\pm\num{2.6}$",
        rf"Absorber strength $\eta$ (unseen term) & {R(n('8e-3'), n('2.4e-2'))}",
        rf"Absorber time constant $\tau_p$ (\si{{\second}}) & {R(n(100), n(400))}",
        r"Outside-range $f$; $w$ & $\{\num{0.5},\num{0.6},\num{1.4},\num{1.5}\}$; $\{\num{0.8},\num{1.2}\}$",
    ]
    write(gen, "tab_plant.tex", table("ll", "Quantity & Value", plant))
    write(gen, "tab_kinetics.tex", table("l" + "r" * 6, "Group & " + " & ".join(map(str, range(1, 7))),
          [r"$\beta_i$ & " + " & ".join(rf"\num{{{v:g}}}" for v in beta),
           r"$\lambda_i$ (\si{\per\second}) & " + " & ".join(rf"\num{{{v:g}}}" for v in lam)]))
    flag = r"\newif\iffinaltest" + "\n" + (r"\finaltesttrue" if data else r"\finaltestfalse")
    (gen / "flag.tex").write_text(flag + "\n")
    write(gen, "macros.tex", "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in m.items()))
    print("source", src, "| final results:", "present" if data else "PENDING", "| macros:", len(m))


if __name__ == "__main__":
    main()
