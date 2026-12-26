"""Extended Kalman filter with nominal equations and an optional bias state ('rod', 'heat' or none).

All forecast origins are processed as one batch. Settings are chosen on validation runs, like the learned models'.
"""
import numpy as np

from plant import BASE, s2

R = np.diag([.30**2, .30**2])
SCALE = np.r_[s2.Z0[:6] * 1e-4, .01, .01, .001]


def rate(z, u, h):
    c, tf, tc = z[..., :6], z[..., 6], z[..., 7]
    rho = s2.ROD * (55 - u) - s2.AF * (tf - 900) - s2.AC * (tc - 580)
    n = BASE.GEN * (c @ BASE.DECAY) / (BASE.BETA - rho)
    q = BASE.G * (tf - tc)
    return np.concatenate([BASE.BETA_I / BASE.GEN * n[..., None] - BASE.DECAY * c, ((n - q) / (6 * BASE.G))[..., None],
                           ((q - BASE.W * (tc - 565) + h) / (3 * BASE.W))[..., None]], -1), 100 * n


def flow(s, u0, u1, kind, sub=2):
    b = s[..., 8]
    d, heat = (b, 0 * b) if kind == "rod" else (0 * b, b) if kind == "heat" else (0 * b, 0 * b)
    z, h = s[..., :8], 1 / sub
    for i in range(sub):
        a, e = u0 + (u1 - u0) * i * h + d, u0 + (u1 - u0) * (i + 1) * h + d
        m = (a + e) / 2
        k1 = rate(z, a, heat)[0]; k2 = rate(z + h / 2 * k1, m, heat)[0]
        k3 = rate(z + h / 2 * k2, m, heat)[0]; k4 = rate(z + h * k3, e, heat)[0]
        z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.concatenate([z, s[..., 8:]], -1)


def reading(s, u, kind):
    d = s[..., 8] if kind == "rod" else 0.
    return np.stack([rate(s[..., :8], u + d, 0 * s[..., 8])[1], s[..., 7]], -1)


def jac(f, s):
    e = np.diag(SCALE)
    return np.stack([(f(s + e[i]) - f(s - e[i])) / (2 * SCALE[i]) for i in range(9)], -1)


def tables(packets):
    """Readings by source time (NaN where never delivered) and rod interpolated between delivered readings."""
    n, T = packets.shape[:2]
    m, t = np.full((n, T, 3), np.nan), np.arange(T)
    for r in range(n):
        src = packets[r, :, 3].astype(int)
        ok = src >= 0
        m[r, src[ok][::-1]] = packets[r, ok, :3][::-1]          # first arrival wins; later rows are held copies
    rod = np.stack([np.interp(t, t[np.isfinite(q[:, 2])], q[np.isfinite(q[:, 2]), 2]) for q in m])
    return m, rod


def assimilate(packets, origins, history, kind, bias_sd, walk, prior, drift=1.):
    n, O = len(packets), np.asarray(origins)
    m, rod = tables(packets)
    run = np.repeat(np.arange(n), len(O))
    org = np.tile(O, n)
    end = packets[run, org, 3].astype(int)
    s = np.repeat(np.r_[prior["mean"], 0.][None], len(run), 0)
    P0 = np.zeros((9, 9)); P0[:8, :8] = prior["cov"]; P0[8, 8] = max(bias_sd, 1e-7)**2
    P = np.repeat(P0[None], len(run), 0)
    Q = np.diag(np.r_[s2.Z0[:6] * 5e-5, .02, .02, walk]**2) * drift
    begun = np.zeros(len(run), bool)
    for i in range(history):
        k = org - history + 1 + i
        g = np.flatnonzero(begun & (k <= end))
        if len(g):
            a, b = rod[run[g], k[g] - 1], rod[run[g], k[g]]
            f = lambda x: flow(x, a, b, kind)
            F = jac(f, s[g]); s[g] = f(s[g]); P[g] = F @ P[g] @ F.swapaxes(1, 2) + Q
        g = np.flatnonzero((k <= end) & np.isfinite(m[run, k, 0]))
        if len(g):
            y, u = m[run[g], k[g], :2], rod[run[g], k[g]]
            h = lambda x: reading(x, u, kind)
            H = jac(h, s[g]); C = P[g]; G = C @ H.swapaxes(1, 2)
            K = np.linalg.solve(H @ G + R, G.swapaxes(1, 2)).swapaxes(1, 2)
            s[g] += np.einsum("rij,rj->ri", K, y - h(s[g]))
            A = np.eye(9) - K @ H
            C = A @ C @ A.swapaxes(1, 2) + K @ R @ K.swapaxes(1, 2)
            P[g] = (C + C.swapaxes(1, 2)) / 2
            begun[g] = True
    if not begun.all():
        raise ValueError("No packet inside a window.")
    return s, end, run, org, rod


def project(state, future, kind):
    """future (runs*origins, 20): rod at origin+1..+20."""
    s, end, run, org, rod = state
    s = s.copy()
    out = np.empty((len(s), 20))
    gap = org - end
    last = rod[run, end]
    path = lambda j: np.where(j <= 0, 0, 1)[..., None]
    lead = np.arange(-gap.max(), 21)
    full = np.empty((len(s), len(lead)))
    for c, j in enumerate(lead):                     # straight line from the last reading to the first future value
        w = np.clip((j + gap) / (gap + 1), 0, 1)
        full[:, c] = last + w * (future[:, 0] - last) if j < 1 else future[:, j - 1]
    for c in range(1, len(lead)):
        go = np.flatnonzero(lead[c] > -gap)
        s[go] = flow(s[go], full[go, c - 1], full[go, c], kind)
        if lead[c] >= 1:
            out[:, lead[c] - 1] = reading(s, full[:, c], kind)[:, 0]
    return out
