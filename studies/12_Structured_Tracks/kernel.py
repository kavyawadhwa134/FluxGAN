"""One-flight transport kernels: a learned structured model and a histogram/resampling baseline.

Both supply sigma(region, loge, enrichment) and collide(...). Neither uses nuclear data, nuclide
identities or collision kinematics. Those must be learned from the training tracks.
"""
import numpy as np
import torch
from torch import nn

from pin import next_surface, region, rotate

LO, HI = -5.5, 7.5          # log10(E/eV)
N_E, N_MU = 96, 64          # energy and angle bins
THERMAL = np.log10(4.0)     # below this the outgoing energy is predicted directly, above it as a ratio to incident
MATERIALS = (0, 2, 3)       # fuel, clad, water; the gap is void


def transfer(ratio):
    """Monotone map of E'/E, linear below one and logarithmic above."""
    return np.where(ratio < 1, ratio, 1 + np.log(np.maximum(ratio, 1)))


def inverse_transfer(s):
    return np.where(s < 1, s, np.exp(np.maximum(s, 1) - 1))


class Features(nn.Module):
    """Energy enters through a smooth part and a fine linear-interpolation table (for resonances)."""
    def __init__(self, knots, width):
        super().__init__()
        self.knots = knots
        self.table = nn.Embedding(knots + 1, width)
        nn.init.zeros_(self.table.weight)
        self.register_buffer("freq", 2.0 ** torch.arange(6) * np.pi)

    def forward(self, loge, enrichment):
        z = ((loge - LO) / (HI - LO)).clamp(0, 1)
        q = (z * self.knots).clamp(max=self.knots - 1e-3)
        i = q.long()
        w = (q - i)[:, None]
        a = z[:, None] * self.freq
        smooth = torch.cat([z[:, None], enrichment[:, None], a.sin(), a.cos()], 1)
        return smooth, self.table(i) * (1 - w) + self.table(i + 1) * w


class Hazard(nn.Module):
    def __init__(self, knots=1500):
        super().__init__()
        self.f = Features(knots, 1)
        self.net = nn.Sequential(nn.Linear(14, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, loge, enrichment):
        smooth, fine = self.f(loge, enrichment)
        return (self.net(smooth) + fine).squeeze(1)      # log macroscopic total cross section


class Outcome(nn.Module):
    """Termination, then energy transfer, then scattering cosine given the transfer."""
    def __init__(self, knots=300, width=16):
        super().__init__()
        self.f = Features(knots, width)
        self.body = nn.Sequential(nn.Linear(14 + width, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU())
        self.end = nn.Linear(128, 1)
        self.energy = nn.Linear(128, N_E)          # E'/E bins, incident energy above THERMAL
        self.thermal = nn.Linear(128, N_E)         # absolute log E' bins, incident energy below THERMAL
        self.bin = nn.Embedding(2 * N_E, 32)
        self.angle = nn.Sequential(nn.Linear(128 + 32, 128), nn.SiLU(), nn.Linear(128, N_MU))

    def hidden(self, loge, enrichment):
        return self.body(torch.cat(self.f(loge, enrichment), 1))


class Learned:
    """Structured neural kernel."""
    def __init__(self):
        self.hazard = {m: Hazard() for m in MATERIALS}
        self.outcome = {m: Outcome() for m in MATERIALS}
        self.edges = {}

    def state(self):
        return {"hazard": {m: n.state_dict() for m, n in self.hazard.items()},
                "outcome": {m: n.state_dict() for m, n in self.outcome.items()}, "edges": self.edges}

    @classmethod
    def load(cls, path):
        s, k = torch.load(path, weights_only=False), cls()
        for m in MATERIALS:
            k.hazard[m].load_state_dict(s["hazard"][m])
            k.outcome[m].load_state_dict(s["outcome"][m])
        k.edges = s["edges"]
        return k

    @staticmethod
    def _t(loge, enrichment):
        return torch.tensor(loge, dtype=torch.float32), torch.tensor((enrichment - 3.5) / 1.5, dtype=torch.float32)

    @torch.inference_mode()
    def sigma(self, reg, loge, enrichment):
        out = np.zeros(len(reg))
        for m in MATERIALS:
            i = np.flatnonzero(reg == m)
            if len(i):
                out[i] = self.hazard[m](*self._t(loge[i], enrichment[i])).exp().numpy()
        return out

    @torch.inference_mode()
    def collide(self, reg, loge, enrichment, rng):
        end, new, mu = np.zeros(len(reg), bool), loge.copy(), np.ones(len(reg))
        for m in MATERIALS:
            i = np.flatnonzero(reg == m)
            if not len(i):
                continue
            net = self.outcome[m]
            h = net.hidden(*self._t(loge[i], enrichment[i]))
            end[i] = rng.random(len(i)) < torch.sigmoid(net.end(h)).squeeze(1).numpy()
            cold = loge[i] < THERMAL
            b = np.where(cold, draw(net.thermal(h), rng), draw(net.energy(h), rng))
            ratio_edges, thermal_edges = self.edges[m]
            lo = np.where(cold, thermal_edges[b], ratio_edges[b])
            hi = np.where(cold, thermal_edges[b + 1], ratio_edges[b + 1])
            s = lo + rng.random(len(i)) * (hi - lo)
            new[i] = np.where(cold, s, loge[i] + np.log10(np.maximum(inverse_transfer(s), 1e-9)))
            a = draw(net.angle(torch.cat([h, net.bin(torch.tensor(b + N_E * cold))], 1)), rng)
            mu[i] = np.clip(-1 + 2 * (a + rng.random(len(i))) / N_MU, -1, 1)
        new[end] = loge[end]
        return end, np.clip(new, LO + .01, HI - .01), mu


def draw(logits, rng):
    c = torch.softmax(logits.double(), 1).cumsum(1).numpy()
    return np.minimum((c < rng.random(len(c))[:, None] * c[:, -1:]).sum(1), c.shape[1] - 1)


class Resampler:
    """Non-neural baseline: binned collision rates and resampled training collisions."""
    BINS = 260

    def __init__(self, flights, window=25, enrichment_edges=()):
        """Fuel rates and collisions are kept separately for each enrichment interval."""
        self.window, self.edges = window, np.asarray(enrichment_edges, float)
        self.parts = []
        fuel_bin = np.digitize(flights["enrichment"], self.edges)
        for q in range(len(self.edges) + 1):
            self.parts.append(self._fit({k: v[(flights["region"] != 0) | (fuel_bin == q)] for k, v in flights.items()}))

    def _fit(self, flights):
        rate, bank = np.zeros((4, self.BINS)), {}
        for m in MATERIALS:
            f = {k: v[flights["region"] == m] for k, v in flights.items()}
            hit = f["event"] > 0
            b = self._bin(f["loge"])
            n = np.bincount(b, hit, self.BINS)
            length = np.bincount(b, f["length"], self.BINS)
            rate[m] = (n + hit.sum() / f["length"].sum()) / (length + 1)
            o = np.flatnonzero(hit)[np.argsort(f["loge"][hit])]
            bank[m] = f["loge"][o], f["event"][o] == 2, f["loge_out"][o] - f["loge"][o], f["mu"][o]
        return rate, bank

    def _bin(self, loge):
        return np.clip(((loge - LO) / (HI - LO) * self.BINS).astype(int), 0, self.BINS - 1)

    def sigma(self, reg, loge, enrichment):
        q, b = np.digitize(enrichment, self.edges), self._bin(loge)
        out = np.zeros(len(reg))
        for k, (rate, _) in enumerate(self.parts):
            i = q == k
            out[i] = rate[reg[i], b[i]]
        return out

    def collide(self, reg, loge, enrichment, rng):
        end, new, mu = np.zeros(len(reg), bool), loge.copy(), np.ones(len(reg))
        q = np.digitize(enrichment, self.edges)
        for k, m in ((k, m) for k in range(len(self.parts)) for m in MATERIALS):
            i = np.flatnonzero((reg == m) & (q == k))
            if len(i):
                e, stop, de, cosine = self.parts[k][1][m]
                w = self.window
                j = np.clip(np.searchsorted(e, loge[i]) + rng.integers(-w, w + 1, len(i)), 0, len(e) - 1)
                end[i], new[i], mu[i] = stop[j], loge[i] + de[j], cosine[j]
        new[end] = loge[end]
        return end, new, mu


class NoCollisions:
    """Ray tracing alone; nothing is fitted."""
    def sigma(self, reg, loge, enrichment):
        return np.zeros(len(reg))

    def collide(self, *a):
        raise AssertionError


def advance(kernel, x, u, loge, geo, rng, eps=1e-9, half_z=None):
    """Move every particle to its next record. Returns state, event, region and flight length."""
    reg = region(x, u, geo["rad"], max(eps, 1e-8))
    d, axis = next_surface(x, u, geo["rad"], geo["half"], eps, half_z)
    s = kernel.sigma(reg, loge, geo["enrichment"])
    t = rng.exponential(1, len(x)) / np.maximum(s, 1e-30)
    hit = t < d
    d = np.minimum(d, t)
    y, v, e, event = x + d[:, None] * u, u.copy(), loge.copy(), np.zeros(len(x), int)
    i = np.flatnonzero(~hit & (axis >= 0))
    v[i, axis[i]] *= -1
    i = np.flatnonzero(hit)
    if len(i):
        end, e[i], mu = kernel.collide(reg[i], loge[i], geo["enrichment"][i], rng)
        v[i] = rotate(u[i], mu, rng.uniform(0, 2 * np.pi, len(i)))
        v[i[end]] = u[i[end]]
        event[i] = np.where(end, 2, 1)
    return y, v, e, event, reg, d


def forecast(kernel, x, u, loge, geo, draws, steps, rng, **kw):
    """Draws of (x, y, z, log10 E, alive) for the next records; terminated particles stay put."""
    n = len(x)
    g = {k: np.repeat(v, draws, 0) for k, v in geo.items()}
    x, u, loge = np.repeat(x, draws, 0), np.repeat(u, draws, 0), np.repeat(loge, draws)
    alive = np.ones(n * draws, bool)
    out = np.empty((n * draws, steps, 5))
    for h in range(steps):
        i = np.flatnonzero(alive)
        x[i], u[i], loge[i], ev, _, _ = advance(kernel, x[i], u[i], loge[i], {k: v[i] for k, v in g.items()}, rng, **kw)
        alive[i[ev == 2]] = False
        out[:, h] = np.c_[x, loge, alive]
    return out.reshape(n, draws, steps, 5)
