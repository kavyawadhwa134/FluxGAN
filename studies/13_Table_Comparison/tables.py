"""Enrichment-interpolated resampling table, copied unchanged from paper_annals/posthoc/interp_table.py."""
import numpy as np

from kernel import MATERIALS, Resampler  # noqa: F401  (the study 12 path is set by common.py)

class InterpTable(Resampler):
    def __init__(self, f, strata=4):
        self.window = Resampler.__init__.__defaults__[0]
        self.edges = np.quantile(np.unique(f["enrichment"]), np.linspace(0, 1, strata + 1))[1:-1]
        q = np.digitize(f["enrichment"], self.edges).astype(np.int8)
        shared, self.parts = {}, []
        for k in range(strata):
            rate, bank = np.zeros((4, self.BINS)), {}
            for m in MATERIALS:
                if m != 0 and m in shared:
                    rate[m], bank[m] = shared[m]
                    continue
                i = np.flatnonzero((f["region"] == m) & ((q == k) if m == 0 else True))
                hit = f["event"][i] > 0
                loge, length = f["loge"][i], f["length"][i]
                b = self._bin(loge)
                rate[m] = (np.bincount(b, hit, self.BINS) + hit.sum() / length.sum()) / (
                    np.bincount(b, length, self.BINS) + 1)
                o = np.flatnonzero(hit)[np.argsort(loge[hit])]
                j = i[o]
                bank[m] = loge[o], f["event"][j] == 2, f["loge_out"][j] - loge[o], f["mu"][j]
                shared[m] = rate[m].copy(), bank[m]
            self.parts.append((rate, bank))
        # fuel rate as a length-weighted straight line in enrichment in every energy bin
        fuel = np.flatnonzero(f["region"] == 0)
        b, x = self._bin(f["loge"][fuel]), f["enrichment"][fuel]
        length, h = f["length"][fuel], f["event"][fuel] > 0
        total = lambda w: np.bincount(b, w, self.BINS)
        l0, l1, l2, n0, n1 = total(length), total(length * x), total(length * x * x), total(h * 1.), total(h * x)
        mean = l1 / np.maximum(l0, 1e-9)
        var = l2 - l0 * mean * mean
        self.xm, self.r0 = mean, (n0 + h.sum() / length.sum()) / (l0 + 1)
        self.slope = np.where(var > 1, (n1 - mean * n0) / np.maximum(var, 1e-9), 0)
        k_of, thermal = np.digitize(x, self.edges), f["loge"][fuel] < 0
        self.centres = np.array([np.average(x[(k_of == k) & thermal], weights=length[(k_of == k) & thermal])
                                 for k in range(strata)])

    def sigma(self, reg, loge, enrichment):
        q, b = np.digitize(enrichment, self.edges), self._bin(loge)
        out = np.zeros(len(reg))
        for k, (rate, _) in enumerate(self.parts):
            i = q == k
            out[i] = rate[reg[i], b[i]]
        i = reg == 0
        b = b[i]
        out[i] = np.maximum(self.r0[b] + self.slope[b] * (enrichment[i] - self.xm[b]), .05 * self.r0[b])
        return out

    def collide(self, reg, loge, enrichment, rng):
        c = self.centres
        k = np.clip(np.searchsorted(c, enrichment) - 1, 0, len(c) - 2)
        w = np.clip((enrichment - c[k]) / (c[k + 1] - c[k]), 0, 1)
        return Resampler.collide(self, reg, loge, c[k + (rng.random(len(enrichment)) < w)], rng)
