"""Plants whose equations differ from the filter's: gap conductance, delayed coolant feedback and curved rod worth."""
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "stage3"))
import plant as p3  # noqa: E402
from plant import BASE, FAMILIES, NOISE, T, WARM, s2  # noqa: E402


def draw(rng):
    return dict(f=rng.uniform(.75, 1.25), w=rng.uniform(.9, 1.1), g=rng.uniform(.9, 1.1), tau=rng.uniform(5, 20), curve=rng.uniform(-.2, .2))


def rate(z, u, c):
    """z: 6 precursors, fuel, coolant, delayed coolant temperature seen by the feedback."""
    q, tf, tc, td = z[..., :6], z[..., 6], z[..., 7], z[..., 8]
    x = 55 - u
    rho = s2.ROD * x * (1 + c["curve"] * x / 2.6) - c["f"] * (s2.AF * (tf - 900) + s2.AC * (td - 580))
    n = BASE.GEN * (q @ BASE.DECAY) / (BASE.BETA - rho)
    heat = c["g"] * BASE.G * (tf - tc)
    return np.concatenate([BASE.BETA_I / BASE.GEN * n[..., None] - BASE.DECAY * q, ((n - heat) / (6 * BASE.G))[..., None],
                           ((heat - c["w"] * BASE.W * (tc - 565)) / (3 * BASE.W))[..., None], ((tc - td) / c["tau"])[..., None]], -1), 100 * n


def equilibrium(c):
    k = 1 / (BASE.G * c["g"])
    n = (s2.AF * 335 + s2.AC * 15) / (s2.AF * (k + 15 / c["w"]) + s2.AC * 15 / c["w"])
    tc = 565 + 15 * n / c["w"]
    return np.r_[BASE.BETA_I * n / (BASE.GEN * BASE.DECAY), tc + k * n, tc, tc]


def make(seeds, family, kind):
    """kind 'structural' uses the equations above; any stage 3 kind is passed through."""
    if kind != "structural":
        return p3.make(seeds, family, kind)
    base = p3.make(seeds, family, "nominal")                     # reuse rod, telemetry pattern and paired noise
    n, rods, dist, noise, C = WARM + T, [], [], [], []
    for s in seeds:
        g = [np.random.default_rng(q) for q in np.random.SeedSequence([s, FAMILIES.index(family), 3]).spawn(5)]
        rods.append(s2.signal(family, g[0], n)); dist.append(p3.disturbance(g[1], n)); C.append(draw(g[2])); noise.append(g[3].normal(size=(T, 3)) * NOISE)
    u = np.stack(rods) + np.stack(dist)
    c = {k: np.array([q[k] for q in C]) for k in C[0]}
    z, h, S = np.stack([equilibrium(q) for q in C]), .25, []
    for i in range(n):
        if i:
            for j in range(4):
                a, b = (u[:, i - 1] + (u[:, i] - u[:, i - 1]) * v for v in (j * h, (j + 1) * h))
                m = (a + b) / 2
                k1 = rate(z, a, c)[0]; k2 = rate(z + h / 2 * k1, m, c)[0]; k3 = rate(z + h / 2 * k2, m, c)[0]; k4 = rate(z + h * k3, b, c)[0]
                z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        S.append(z)
    S = np.stack(S, 1)[:, WARM:]
    clean = np.stack([rate(S[:, i], u[:, WARM + i], c)[1] for i in range(T)], 1)
    raw = np.stack([clean, S[..., 7], base["rod"]], -1) + np.stack(noise)
    packets = {}
    for tel, pk in base["packets"].items():
        src = pk[..., 3].astype(int)
        packets[tel] = np.concatenate([np.take_along_axis(raw, src.clip(0)[..., None].repeat(3, -1), 1), pk[..., 3:]], -1)
    return {"rod": base["rod"], "clean": clean, "packets": packets, "states": S[..., :8], **c}
