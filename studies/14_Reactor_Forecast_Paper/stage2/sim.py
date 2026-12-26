"""Stage 2 simulator: vectorised kinetics, varied rod signals, imperfect telemetry. Development code.

Equations and nominal coefficients come from 13_Twin_Forecast_Review/physics20/generate.py. All runs in a
batch advance together with an exponential (affine) step per sub-interval, checked against LSODA.
"""
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parents[1] / "13_Twin_Forecast_Review" / "physics20"))
import generate as base  # noqa: E402

WARM, T = 120, 300
AF, AC, ROD = 2.6e-5, 1.2e-5 + .09 * 6.5e-4, 1.5e-4       # fuel, coolant (temperature + density), rod worth
FAMILIES = ("sine", "step", "ramp", "load", "noise")
NOISE = np.array([.30, .30, .05])                          # power pp, coolant K, rod pp


def rhs(y, u, f=1., w=1., centred=False):
    """y: (..., 9). f scales feedback, w scales heat removal, optionally preserving equilibrium."""
    n, c, tf, tc = y[..., 0], y[..., 1:7], y[..., 7], y[..., 8]
    rho = ROD * (55 - u) - f * (AF * (tf - 900) + AC * (tc - 580))
    q = base.G * (tf - tc)
    sink = 1 + w * base.W * (tc - 580) if centred else w * base.W * (tc - 565)
    return np.concatenate([((rho - base.BETA) / base.GEN * n + c @ base.DECAY)[..., None],
                           base.BETA_I / base.GEN * n[..., None] - base.DECAY * c,
                           ((n - q) / (6 * base.G))[..., None], ((q - sink) / (3 * base.W))[..., None]], -1)


def slow_rhs(z, u, f=1., w=1., centred=False):
    """Prompt-jump form on (6 precursors, fuel, coolant); returns derivative and prompt power."""
    c, tf, tc = z[..., :6], z[..., 6], z[..., 7]
    rho = ROD * (55 - u) - f * (AF * (tf - 900) + AC * (tc - 580))
    n = base.GEN * (c @ base.DECAY) / (base.BETA - rho)
    q = base.G * (tf - tc)
    sink = 1 + w * base.W * (tc - 580) if centred else w * base.W * (tc - 565)
    return np.concatenate([base.BETA_I / base.GEN * n[..., None] - base.DECAY * c,
                           ((n - q) / (6 * base.G))[..., None], ((q - sink) / (3 * base.W))[..., None]], -1), n


Z0 = base.Y0[1:].copy()


def advance(z, u0, u1, sub=4, **kw):
    """One second of RK4 with a linear rod path; stable because the prompt mode is eliminated."""
    h = 1 / sub
    for i in range(sub):
        a, b = u0 + (u1 - u0) * i * h, u0 + (u1 - u0) * (i + 1) * h
        m = (a + b) / 2
        k1 = slow_rhs(z, a, **kw)[0]
        k2 = slow_rhs(z + h / 2 * k1, m, **kw)[0]
        k3 = slow_rhs(z + h / 2 * k2, m, **kw)[0]
        k4 = slow_rhs(z + h * k3, b, **kw)[0]
        z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return z


def power(z, u, **kw):
    return 100 * slow_rhs(z, u, **kw)[1]


def rollout(z, rods, **kw):
    """rods: (..., steps+1), starting at the current time. Returns power at each later second."""
    out = []
    for i in range(rods.shape[-1] - 1):
        z = advance(z, rods[..., i], rods[..., i + 1], **kw)
        out.append(power(z, rods[..., i + 1], **kw))
    return np.stack(out, -1)


def signal(family, rng, n=WARM + T):
    """Rod position in per cent. Every family stays within about 2 points of 55."""
    t = np.arange(n, dtype=float)
    if family == "sine":
        p, a = rng.uniform([90, 45], [300, 110]), rng.uniform([1.1, .18], [1.55, .45])
        x = np.sin(2 * np.pi * t[:, None] / p + rng.uniform(0, 2 * np.pi, 2)) @ a
    elif family in ("step", "ramp"):
        x, level, i = np.zeros(n), 0., 0
        while i < n:
            hold = int(rng.integers(25, 90))
            new = float(np.clip(level + rng.normal(0, 1.1), -2, 2))
            move = 2 if family == "step" else int(rng.integers(15, 60))
            path = np.interp(np.arange(move + hold), [0, move], [level, new])
            x[i:i + len(path)] = path[:n - i]
            level, i = new, i + len(path)
    elif family == "load":                                  # plateau, ramp down, plateau, ramp up, with small trim
        c = np.cumsum([0, *rng.uniform([40, 40, 50, 40], [130, 110, 130, 110])])
        depth = rng.uniform(1.2, 2.2) * rng.choice([-1, 1])
        x = np.interp(np.mod(t + rng.uniform(0, c[-1]), c[-1]), c, np.array([0, 0, 1, 1, 0]) * depth) - depth / 2
        x += .08 * np.sin(2 * np.pi * t / rng.uniform(20, 35) + rng.uniform(0, 6.28))
    elif family == "noise":                                 # band-limited random motion
        e = rng.normal(size=n + 400)
        tau = rng.uniform(12, 30)
        for _ in range(2):
            y = np.zeros_like(e)
            for i in range(1, len(e)):
                y[i] = y[i - 1] + (e[i] - y[i - 1]) / tau
            e = y
        x = e[400:] / e[400:].std() * rng.uniform(.7, 1.1)
    else:
        raise ValueError(family)
    env = .5 - .5 * np.cos(np.pi * np.minimum(t / 30, 1))
    return 55 - env * np.clip(x, -2.6, 2.6)


def make(seeds, family, telemetry="clean", bias=0., **physics):
    """Returns rod (runs, T), clean power (runs, T) and packets (runs, T, 4): power, coolant, rod, source time."""
    streams = [np.random.SeedSequence([s, FAMILIES.index(family)]).spawn(3) for s in seeds]
    rod = np.stack([signal(family, np.random.default_rng(s[0])) for s in streams])
    z = np.repeat(Z0[None], len(seeds), 0)
    states = [z]
    for i in range(rod.shape[1] - 1):
        z = advance(z, rod[:, i], rod[:, i + 1], **physics)
        states.append(z)
    states = np.stack(states, 1)[:, WARM:]
    rod = rod[:, WARM:]
    clean = power(states, rod, **physics)
    raw = np.stack([clean, states[..., 7], rod], -1)
    raw = raw + np.stack([np.random.default_rng(s[1]).normal(size=(T, 3)) for s in streams]) * NOISE
    raw[..., 0] += bias * np.arange(T) / (T - 1)
    packets = np.empty((len(seeds), T, 4))
    for r, s in enumerate(streams):
        g = np.random.default_rng(s[2])
        ok, lag = np.ones(T, bool), 0
        if telemetry == "poor":
            lag = 2
            ok = g.random(T) >= .10
            for j in g.choice(np.arange(30, T - 12), 4, replace=False):
                ok[j:j + int(g.integers(5, 11))] = False
        ok &= np.arange(T) >= lag
        ok[lag] = True
        src = np.maximum.accumulate(np.where(ok, np.arange(T) - lag, -1))
        got = raw[r][src.clip(0)]
        got[src < 0] = [100., 580., 55.]
        packets[r] = np.c_[got, src]
    return rod, clean, packets, states


if __name__ == "__main__":
    import time
    from scipy.integrate import solve_ivp
    for fam in FAMILIES:
        t0 = time.time()
        rod, clean, pk, st = make(range(900000, 900003), fam)
        dt, worst = time.time() - t0, 0
        for r, s in enumerate(range(900000, 900003)):
            u = signal(fam, np.random.default_rng(np.random.SeedSequence([s, FAMILIES.index(fam)]).spawn(3)[0]))
            g = np.arange(len(u), dtype=float)
            sol = solve_ivp(lambda x, y: base.rhs(y, np.interp(x, g, u)), (0, g[-1]), base.Y0, t_eval=g, method="LSODA",
                            rtol=1e-8, atol=1e-10, max_step=.5)
            worst = max(worst, np.abs(100 * sol.y[0][WARM:] - clean[r]).max())
        print(f"{fam:6s} max difference from full kinetics {worst:.4f} pp; power range {clean.min():.1f}-{clean.max():.1f}; {dt:.2f} s")
