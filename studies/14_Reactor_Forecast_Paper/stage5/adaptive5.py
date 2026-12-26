"""Filter that also estimates plant coefficients: feedback scale, heat-removal scale, a rod bias and,
optionally, the fuel-to-coolant conductance scale (g_sd > 0).

It uses the nominal equation form. On 'structural' plants that form is wrong, which is the point of the test.
"""
import numpy as np

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "stage4"))
import plant4  # noqa: F401,E402  puts stage 3 on the path
from filters import R, tables
from plant import BASE, s2

SC = np.r_[s2.Z0[:6] * 1e-4, .01, .01, 1e-3, 1e-3, 1e-3, 1e-3]


def rate(z, u, f, w, g):
    c, tf, tc = z[..., :6], z[..., 6], z[..., 7]
    rho = s2.ROD * (55 - u) - f * (s2.AF * (tf - 900) + s2.AC * (tc - 580))
    n = BASE.GEN * (c @ BASE.DECAY) / (BASE.BETA - rho)
    q = g * BASE.G * (tf - tc)
    return np.concatenate([BASE.BETA_I / BASE.GEN * n[..., None] - BASE.DECAY * c, ((n - q) / (6 * BASE.G))[..., None],
                           ((q - w * BASE.W * (tc - 565)) / (3 * BASE.W))[..., None]], -1), 100 * n


def flow(s, u0, u1, sub=2):
    z, f, w, d, g, h = s[..., :8], s[..., 8], s[..., 9], s[..., 10], s[..., 11], 1 / sub
    for i in range(sub):
        a, b = u0 + (u1 - u0) * i * h + d, u0 + (u1 - u0) * (i + 1) * h + d
        m = (a + b) / 2
        k1 = rate(z, a, f, w, g)[0]; k2 = rate(z + h / 2 * k1, m, f, w, g)[0]; k3 = rate(z + h / 2 * k2, m, f, w, g)[0]; k4 = rate(z + h * k3, b, f, w, g)[0]
        z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.concatenate([z, s[..., 8:]], -1)


def reading(s, u):
    return np.stack([rate(s[..., :8], u + s[..., 10], s[..., 8], s[..., 9], s[..., 11])[1], s[..., 7]], -1)


def jac(f, s):
    e = np.diag(SC)
    return np.stack([(f(s + e[i]) - f(s - e[i])) / (2 * SC[i]) for i in range(12)], -1)


def assimilate(packets, origins, history, prior, f_sd=.15, w_sd=.06, bias_sd=.1, walk=.003, g_sd=0.):
    n, O = len(packets), np.asarray(origins)
    m, rod = tables(packets)
    run, org = np.repeat(np.arange(n), len(O)), np.tile(O, n)
    end = packets[run, org, 3].astype(int)
    s = np.repeat(np.r_[prior["mean"], 1., 1., 0., 1.][None], len(run), 0)
    P0 = np.diag(np.r_[np.zeros(8), np.maximum([f_sd, w_sd, bias_sd, g_sd], 1e-7)**2]); P0[:8, :8] = prior["cov"]
    P = np.repeat(P0[None], len(run), 0)
    Q = np.diag(np.r_[s2.Z0[:6] * 5e-5, .02, .02, 0., 0., walk, 0.]**2)
    begun, touched = np.zeros(len(run), bool), np.zeros(len(run), bool)
    lo, hi = np.r_[np.full(8, -np.inf), .3, .6, -50, .6], np.r_[np.full(8, np.inf), 2., 1.6, 50, 1.6]
    for i in range(history):
        k = org - history + 1 + i
        g = np.flatnonzero(begun & (k <= end))
        if len(g):
            a, b = rod[run[g], k[g] - 1], rod[run[g], k[g]]
            fn = lambda x: flow(x, a, b)
            F = jac(fn, s[g]); s[g] = fn(s[g]); P[g] = F @ P[g] @ F.swapaxes(1, 2) + Q
        g = np.flatnonzero((k <= end) & np.isfinite(m[run, k, 0]))
        if len(g):
            y, u = m[run[g], k[g], :2], rod[run[g], k[g]]
            H = jac(lambda x: reading(x, u), s[g]); C = P[g]; G = C @ H.swapaxes(1, 2)
            K = np.linalg.solve(H @ G + R, G.swapaxes(1, 2)).swapaxes(1, 2)
            raw = s[g] + np.einsum("rij,rj->ri", K, y - reading(s[g], u))
            touched[g] |= ((raw < lo) | (raw > hi)).any(1)
            s[g] = np.clip(raw, lo, hi)
            A = np.eye(12) - K @ H
            C = A @ C @ A.swapaxes(1, 2) + K @ R @ K.swapaxes(1, 2)
            P[g] = (C + C.swapaxes(1, 2)) / 2
            begun[g] = True
    assimilate.at_bound = float(touched.mean())      # share of windows where any state hit a limit
    return s, end, run, org, rod


def project(state, future):
    s, end, run, org, rod = state
    s, gap, last = s.copy(), org - end, rod[run, end]
    lead = np.arange(-gap.max(), 21)
    path = np.stack([last + np.clip((j + gap) / (gap + 1), 0, 1) * (future[:, 0] - last) if j < 1 else future[:, j - 1] for j in lead], 1)
    out = np.empty((len(s), 20))
    for c in range(1, len(lead)):
        go = np.flatnonzero(lead[c] > -gap)
        s[go] = flow(s[go], path[go, c - 1], path[go, c])
        if lead[c] >= 1:
            out[:, lead[c] - 1] = reading(s, path[:, c])[:, 0]
    return out
