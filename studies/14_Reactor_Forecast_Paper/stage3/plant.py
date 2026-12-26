"""Stage 3 plants: coefficients differ between runs, a hidden disturbance acts, and telemetry is paired.

Fixes from the Stage 2 review: each plant starts at its own equilibrium, clean and poor telemetry share rod,
disturbance and sensor noise, and no filler packets exist (records start once telemetry has arrived).
"""
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "stage2"))
import sim as s2  # noqa: E402

FAMILIES, WARM, NOISE, T = s2.FAMILIES, s2.WARM, s2.NOISE, 330
KINDS = ("nominal", "varied", "feedback", "removal", "removal_centred")
BASE = s2.base


def coefficients(kind, rng):
    """(feedback scale, heat-removal scale, keep nominal equilibrium)"""
    f, w = rng.uniform(.75, 1.25), rng.uniform(.9, 1.1)
    side = rng.choice([-1, 1])
    return {"nominal": (1., 1., False), "varied": (f, w, False), "feedback": (1 + .25 * side, 1., False),
            "removal": (1., 1 + .10 * side, False), "removal_centred": (1., 1 + .10 * side, True)}[kind]


def equilibrium(f, w, centred):
    """Zero total reactivity at rod 55."""
    a, c = s2.AF, s2.AC
    if centred:
        return s2.Z0.copy()
    k = BASE.G ** -1
    n = (a * 335 + c * 15) / (a * (k + 15 / w) + c * 15 / w)
    tc = 565 + 15 * n / w
    return np.r_[BASE.BETA_I * n / (BASE.GEN * BASE.DECAY), tc + k * n, tc]


def disturbance(rng, n, sd=.04, tau=40.):
    x, a = np.zeros(n), np.exp(-1 / tau)
    e = rng.normal(0, sd * np.sqrt(1 - a * a), n)
    x[0] = rng.normal(0, sd)
    for i in range(1, n):
        x[i] = a * x[i - 1] + e[i]
    return x


def make(seeds, family, kind="nominal"):
    """Returns dict: rod, clean power, packets for both telemetry settings, coefficients."""
    n = WARM + T
    rods, dist, co, noise, tele = [], [], [], [], []
    for s in seeds:
        g = [np.random.default_rng(q) for q in np.random.SeedSequence([s, FAMILIES.index(family), 3]).spawn(5)]
        rods.append(s2.signal(family, g[0], n)); dist.append(disturbance(g[1], n)); co.append(coefficients(kind, g[2]))
        noise.append(g[3].normal(size=(T, 3)) * NOISE); tele.append(g[4])
    rod, dist = np.stack(rods), np.stack(dist)
    f, w = np.array([c[0] for c in co]), np.array([c[1] for c in co])
    kw = dict(f=f, w=w, centred=co[0][2])
    z = np.stack([equilibrium(*c) for c in co])
    u, states = rod + dist, []
    for i in range(n):
        if i:
            z = s2.advance(z, u[:, i - 1], u[:, i], **kw)
        states.append(z)
    states = np.stack(states, 1)[:, WARM:]
    clean = np.stack([s2.power(states[:, i], u[:, WARM + i], **kw) for i in range(T)], 1)
    rod = rod[:, WARM:]
    raw = np.stack([clean, states[..., 7], rod], -1) + np.stack(noise)
    packets = {}
    for name in ("clean", "poor"):
        out = np.empty((len(seeds), T, 4))
        for r, g in enumerate(tele):
            ok, lag = np.ones(T, bool), 0
            if name == "poor":
                lag, ok = 2, g.random(T) >= .10
                for j in g.choice(np.arange(20, T - 12), 5, replace=False):
                    ok[j:j + int(g.integers(5, 11))] = False
            ok[:lag + 1] = True
            src = np.maximum.accumulate(np.where(ok, np.arange(T) - lag, -10**6))
            out[r] = np.c_[raw[r][src.clip(0)], src]
        packets[name] = out
    return {"rod": rod, "clean": clean, "packets": packets, "f": f, "w": w, "states": states}


if __name__ == "__main__":
    for k in KINDS:
        d = make(range(5), "step", k)
        zero = s2.slow_rhs(equilibrium(d["f"][0], d["w"][0], k == "removal_centred"), 55., f=d["f"][0], w=d["w"][0], centred=k == "removal_centred")
        print(k, "mean power by run", d["clean"].mean(1).round(1), "equilibrium residual %.1e" % np.abs(zero[0]).max(), "eq. power %.2f" % (100 * zero[1]))
    a = make(range(5), "sine")["packets"]
    same = a["poor"][..., 3].astype(int).clip(0)
    print("paired telemetry:", np.allclose(np.take_along_axis(a["clean"][..., 0], same, 1)[:, 5:], a["poor"][:, 5:, 0]))
