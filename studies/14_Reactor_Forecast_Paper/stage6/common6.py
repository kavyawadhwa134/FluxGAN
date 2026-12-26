"""Shared setup: imports the stage 3-5 code, and adds the plants, filters and baselines used by stage 6."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "stage5"))
import run5                                   # noqa: E402  repaired filter, stage 4 plants, stage 3 training code
import search                                 # noqa: E402
import adaptive5 as A                         # noqa: E402
import plant4                                 # noqa: E402
import filters as F3                          # noqa: E402
import study                                  # noqa: E402
import run4 as R4                             # noqa: E402
from plant4 import BASE, FAMILIES, NOISE, T, WARM, p3, s2  # noqa: E402
from evaluate import disturbed, load_prior, score          # noqa: E402
from study import ORIGINS, SEEN, ahead, inputs, run_model  # noqa: E402

POPS = ("varied", "structural")
study.make = plant4.make
study.SPLIT = {"train": (1100000, 450), "val": (1200000, 40), "dev": (1500000, 100), "final": (31000000, 0)}
ONE = run5.ONE


def plants(seeds, family, kind):
    """'varied', 'structural', one structural error at a time, coefficients outside the training range, or an unseen term."""
    seeds = list(seeds)
    if kind in ("varied", "structural"):
        return plant4.make(seeds, family, kind)
    if kind in ONE:
        return run5.plants(seeds[0], len(seeds), family, kind)
    if kind == "poison":
        return poisoned(seeds, family)
    old = plant4.draw

    def outside(rng):
        c = old(rng)
        return {**c, "f": float(rng.choice([.5, .6, 1.4, 1.5])), "w": float(rng.choice([.8, 1.2]))}
    plant4.draw = outside
    try:
        return plant4.make(seeds, family, "structural")
    finally:
        plant4.draw = old


def poisoned(seeds, family):
    """Structural plant plus a slow absorber that builds with power; no method was designed or trained for it."""
    base = p3.make(seeds, family, "nominal")
    n, rods, dist, noise, C, P = WARM + T, [], [], [], [], []
    for s in seeds:
        g = [np.random.default_rng(q) for q in np.random.SeedSequence([s, FAMILIES.index(family), 3]).spawn(5)]
        rods.append(s2.signal(family, g[0], n)); dist.append(p3.disturbance(g[1], n)); C.append(plant4.draw(g[2])); noise.append(g[3].normal(size=(T, 3)) * NOISE)
        r = np.random.default_rng([s, 99]); P.append((r.uniform(8e-3, 2.4e-2), r.uniform(100, 400)))
    u = np.stack(rods) + np.stack(dist)
    c = {k: np.array([q[k] for q in C]) for k in C[0]}
    p, tau = map(np.array, zip(*P))
    z = np.stack([plant4.equilibrium(q) for q in C])
    X = X0 = plant4.rate(z, np.full(len(seeds), 55.), c)[1] / 100      # equilibrium power as a fraction, so no drift at rest
    S, clean = [], []
    for i in range(n):
        if i:
            extra = p * (X - X0)                                       # reactivity removed by the absorber
            shift = extra / (s2.ROD * np.maximum(1 + 2 * c["curve"] * (55 - u[:, i]) / 2.6, .5))   # as equivalent rod motion
            for j in range(4):
                a, b = (u[:, i - 1] + (u[:, i] - u[:, i - 1]) * v + shift for v in (j * .25, (j + 1) * .25))
                m, h = (a + b) / 2, .25
                k1 = plant4.rate(z, a, c)[0]; k2 = plant4.rate(z + h / 2 * k1, m, c)[0]
                k3 = plant4.rate(z + h / 2 * k2, m, c)[0]; k4 = plant4.rate(z + h * k3, b, c)[0]
                z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            power = plant4.rate(z, u[:, i] + shift, c)[1] / 100
            X = X + (power - X) / tau
        else:
            shift = 0 * p
        S.append(z); clean.append(plant4.rate(z, u[:, i] + shift, c)[1])
    S, clean = np.stack(S, 1)[:, WARM:], np.stack(clean, 1)[:, WARM:]
    raw = np.stack([clean, S[..., 7], base["rod"]], -1) + np.stack(noise)
    packets = {}
    for tel, pk in base["packets"].items():
        src = pk[..., 3].astype(int)
        packets[tel] = np.concatenate([np.take_along_axis(raw, src.clip(0)[..., None].repeat(3, -1), 1), pk[..., 3:]], -1)
    return {"rod": base["rod"], "clean": clean, "packets": packets}


# ---- Codex's independent filter (codex_review/independent.py), with its two bias settings exposed ----
sys.path.append(str(ROOT / "codex_review"))
import independent as cx                      # noqa: E402


def codex_filter(pk, O, future, bias_sd, walk):
    start = np.asarray(O) - 159
    packet = pk[:, start[:, None] + np.arange(160)].reshape(-1, 160, 4)
    time = np.tile(np.asarray(O), len(pk))
    src = packet[..., 3].astype(int)
    x = np.ones((len(src), cx.D)); x[:, 8:] = 0
    p = np.broadcast_to(np.diag(np.square([.04] * 6 + [.02, .003, .15, .06, bias_sd])), (len(src), cx.D, cx.D)).copy()
    q = np.diag(np.square([.00003] * 6 + [.00003, .00002, 0., 0., walk if bias_sd else 0.]))
    r = np.diag([.31**2, .30**2])
    stamp, rod, used = (time - 159).copy(), packet[:, 0, 2].copy(), np.full(len(src), -1)
    for k in range(160):
        new = (src[:, k] >= time - 159) & (src[:, k] > used)
        gap = np.where(new, src[:, k] - stamp, 0)
        drive = packet[:, k, 2]
        for d in range(int(gap.max())):
            sel = gap > d
            step = (drive[sel] - rod[sel]) / np.maximum(gap, 1)[sel]
            lo = rod[sel] + step * d
            a = cx.jacobian(cx.transition, x[sel], lo, lo + step)
            x[sel] = cx.transition(x[sel], lo, lo + step)
            p[sel] = a @ p[sel] @ a.swapaxes(-1, -2) + q
        if not new.any():
            continue
        h = cx.jacobian(cx.observe, x[new], drive[new])
        pht = p[new] @ h.swapaxes(-1, -2)
        gain = np.linalg.solve(h @ pht + r, pht.swapaxes(-1, -2)).swapaxes(-1, -2)
        x[new] += (gain @ (packet[new, k, :2] - cx.observe(x[new], drive[new]))[..., None])[..., 0]
        st = np.eye(cx.D) - gain @ h
        p[new] = st @ p[new] @ st.swapaxes(-1, -2) + gain @ r @ gain.swapaxes(-1, -2)
        stamp[new] = used[new] = src[new, k]
        rod[new] = drive[new]
    for d in range(int((time - stamp).max())):
        sel = time - stamp > d
        x[sel] = cx.transition(x[sel], rod[sel], rod[sel])
    out = np.empty((len(src), 20))
    for j, following in enumerate(future.reshape(-1, 20).T):
        x = cx.transition(x, rod, following)
        rod = following
        out[:, j] = cx.observe(x, rod)[:, 0]
    return out


def filter_forecast(kind, setting, pk, O, future, prior):
    """kind: estimating, estimating+conductance, offset, independent. future: (runs*origins, 20)."""
    if kind == "offset":
        return F3.project(F3.assimilate(pk, O, 160, *setting, prior), future, setting[0])
    if kind == "independent":
        return codex_filter(pk, O, future, **setting)
    return A.project(A.assimilate(pk, O, 160, prior, **setting), future)


def trend_rod(pk, O):
    """Straight line through the last ten delivered rod readings, extended over the next 20 s."""
    out = np.empty((len(pk), len(O), 20))
    for r in range(len(pk)):
        for j, o in enumerate(O):
            src = pk[r, o - 159:o + 1, 3].astype(int)
            s, i = np.unique(src, return_index=True)
            keep = s >= 0
            s, v = s[keep][-10:], pk[r, o - 159:o + 1, 2][i[keep]][-10:]
            line = np.polyfit(s - o, v, 1) if len(s) > 1 else (0, v[-1])
            out[r, j] = np.polyval(line, np.arange(1, 21))
    return out.reshape(-1, 20)


# ---- offset-plus-recent-window regression: no plant population, nominal response as the shrinkage target ----
TAUS = (5., 15., 40., 100., 250.)


def window_features(rod_path, age):
    """rod_path (n, L) at 1 Hz; returns (n, L, 9): constant, rod, lags of the rod and decaying start-up terms."""
    x = rod_path - 55
    lags = []
    for tau in TAUS:
        a, y, z = np.exp(-1 / tau), x[:, 0].copy(), np.empty_like(x)
        for i in range(x.shape[1]):
            y = a * y + (1 - a) * x[:, i]
            z[:, i] = y
        lags.append(z)
    decay = [np.broadcast_to(np.exp(-age / tau), x.shape) for tau in (10., 60.)]
    return np.stack([np.ones_like(x), x, *lags, *decay], -1)


def window_fit(pk, O, future, lam, centre):
    m, rod = F3.tables(pk)
    n, out = len(pk), np.empty((len(pk), len(O), 20))
    age = np.arange(180.)
    for j, o in enumerate(O):
        t = np.arange(o - 159, o + 1)
        cut = pk[:, o, 3].astype(int)
        path = np.where(t[None] <= cut[:, None], rod[:, t], rod[np.arange(n), cut][:, None])
        path = np.concatenate([path, future.reshape(n, len(O), 20)[:, j]], 1)
        X = window_features(path, age)
        y = np.where(t[None] <= cut[:, None], m[:, t, 0], np.nan) - 100
        w = np.isfinite(y)
        Xp = X[:, :160] * w[..., None]
        G = Xp.swapaxes(1, 2) @ Xp + lam * np.eye(X.shape[2])
        b = (Xp.swapaxes(1, 2) @ np.where(w, y, 0)[..., None])[..., 0] + lam * centre
        coef = np.linalg.solve(G, b[..., None])[..., 0]
        out[:, j] = 100 + np.einsum("nld,nd->nl", X[:, 160:], coef)
    return out.reshape(-1, 20)


def window_centre():
    """Coefficients of the same regression fitted to the nominal model."""
    d = p3.make(range(1000000, 1000040), "sine", "nominal")
    X = window_features(d["rod"][:, :180], np.arange(180.)).reshape(-1, 9)
    y = d["clean"][:, :180].reshape(-1) - 100
    return np.linalg.solve(X.T @ X + 1e-3 * np.eye(9), X.T @ y)
