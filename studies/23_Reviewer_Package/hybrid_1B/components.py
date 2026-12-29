"""Factorized fuel-outcome substitutions for the archived VERA kernel."""

import numpy as np
import torch

from kernel import HI, LO, N_E, N_MU, THERMAL, draw, inverse_transfer, transfer
from protocol import ARMS



def energy_bin(incident, outgoing, ratio_edges, thermal_edges):
    cold = incident < THERMAL
    ratio = transfer(10 ** (outgoing - incident))
    b = np.where(cold, np.searchsorted(thermal_edges, outgoing, side="right"),
                 np.searchsorted(ratio_edges, ratio, side="right"))
    return np.clip(b - 1, 0, N_E - 1)


def sample_weighted(weights, rng):
    cdf = weights.cumsum(axis=1)
    total = cdf[:, -1]
    selected = (cdf <= (rng.random(len(total)) * total)[:, None]).sum(axis=1)
    return np.minimum(selected, weights.shape[1] - 1), total > 0


class FuelOutcomes:
    """The original incident-energy window and enrichment mixture, factored by outcome."""

    def __init__(self, table):
        self.centres = table.centres
        self.banks = [bank[0] for _, bank in table.parts]
        self.offsets = np.arange(-table.window, table.window + 1)

    def neighbors(self, loge, enrichment):
        centres = self.centres
        k = np.clip(np.searchsorted(centres, enrichment) - 1, 0, len(centres) - 2)
        weight = np.clip((enrichment - centres[k]) / (centres[k + 1] - centres[k]), 0, 1)
        strata = np.stack((k, k + 1), axis=1)
        donor_shape = (len(loge), 2, len(self.offsets))
        stop = np.empty(donor_shape, dtype=bool)
        delta, angle = np.empty(donor_shape), np.empty(donor_shape)
        for side in range(2):
            for stratum, (e, terminated, change, mu) in enumerate(self.banks):
                mask = strata[:, side] == stratum
                j = np.clip(np.searchsorted(e, loge[mask])[:, None] + self.offsets, 0, len(e) - 1)
                stop[mask, side], delta[mask, side], angle[mask, side] = terminated[j], change[j], mu[j]
        w = np.broadcast_to(np.stack((1 - weight, weight), axis=1)[..., None], donor_shape)
        return tuple(a.reshape(len(loge), -1) for a in (w, stop, delta, angle))


class Hybrid:
    """Keep all rates and the clad and water outcomes from one frozen checkpoint."""

    def __init__(self, model, fuel, arm, *, nearest_angle=False):
        self.model = model
        self.sigma = model.sigma
        self.fuel = fuel
        self.replace_end, self.replace_energy, self.replace_angle = ARMS[arm]
        self.nearest_angle = nearest_angle
        self.counts = dict(fuel_survivors=0, energy_fallback=0, angle_fallback=0)
        if nearest_angle:
            self.counts.update(angle_backoff=0, angle_backoff_bin_steps=0)

    @torch.inference_mode()
    def collide(self, reg, loge, enrichment, rng):
        fuel = reg == 0
        if not fuel.any():
            return self.model.collide(reg, loge, enrichment, rng)
        end, new, mu = np.empty(len(reg), bool), loge.copy(), np.ones(len(reg))
        nonfuel = ~fuel
        end[nonfuel], new[nonfuel], mu[nonfuel] = self.model.collide(
            reg[nonfuel], loge[nonfuel], enrichment[nonfuel], rng
        )
        e, x = loge[fuel], enrichment[fuel]
        net = self.model.outcome[0]
        h = net.hidden(*self.model._t(e, x))
        w, stop, delta, angle = self.fuel.neighbors(e, x)
        p = (w * stop).sum(axis=1) / len(self.fuel.offsets) if self.replace_end else torch.sigmoid(net.end(h)).flatten().numpy()
        end[fuel] = rng.random(len(e)) < p
        keep = ~end[fuel]
        if not keep.any():
            return end, new, mu
        indices = np.flatnonzero(fuel)[keep]
        h, e = h[keep], e[keep]
        cold = e < THERMAL
        weights = w[keep] * ~stop[keep]
        proposed = e[:, None] + delta[keep]
        empirical_mu = angle[keep]
        row = np.arange(len(e))
        ratio_edges, thermal_edges = self.model.edges[0]

        b = np.where(cold, draw(net.thermal(h), rng), draw(net.energy(h), rng))
        lo = np.where(cold, thermal_edges[b], ratio_edges[b])
        hi = np.where(cold, thermal_edges[b + 1], ratio_edges[b + 1])
        s = lo + rng.random(len(e)) * (hi - lo)
        outgoing = np.where(cold, s, e + np.log10(np.maximum(inverse_transfer(s), 1e-9)))
        self.counts["fuel_survivors"] += len(e)
        if self.replace_energy:
            donor, supported = sample_weighted(weights, rng)
            outgoing[supported] = proposed[row, donor][supported]
            b[supported] = energy_bin(e, outgoing, ratio_edges, thermal_edges)[supported]
            self.counts["energy_fallback"] += int((~supported).sum())

        a = draw(net.angle(torch.cat([h, net.bin(torch.tensor(b + N_E * cold))], 1)), rng)
        cosine = -1 + 2 * (a + rng.random(len(e))) / N_MU
        if self.replace_angle:
            if not self.replace_energy:
                donor_bins = energy_bin(e[:, None], proposed, ratio_edges, thermal_edges)
                distance = np.abs(donor_bins - b[:, None])
                if self.nearest_angle:
                    closest = np.min(np.where(weights > 0, distance, N_E), axis=1)
                    backoff = (closest > 0) & (closest < N_E)
                    self.counts["angle_backoff"] += int(backoff.sum())
                    self.counts["angle_backoff_bin_steps"] += int(closest[backoff].sum())
                    compatible = distance == closest[:, None]
                else:
                    compatible = distance == 0
                donor, supported = sample_weighted(weights * compatible, rng)
            cosine[supported] = empirical_mu[row, donor][supported]
            self.counts["angle_fallback"] += int((~supported).sum())
        new[indices] = np.clip(outgoing, LO + .01, HI - .01)
        mu[indices] = np.clip(cosine, -1, 1)
        return end, new, mu
