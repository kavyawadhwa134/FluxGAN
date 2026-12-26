"""Swap fuel-thermal total rate and termination probability on development cells only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import openmc
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comparison", required=True, type=Path)
    p.add_argument("--cross-sections", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--histories", type=int, default=60_000)
    p.add_argument("--scatter", action="store_true", help="also replace the joint surviving energy-angle outcome")
    a = p.parse_args()
    comparison = a.comparison.resolve()
    a.out = a.out.resolve()
    if a.out.is_relative_to(comparison.parent) or a.histories < 3:
        p.error("Use an output outside the study workspace and at least three histories")
    sys.path.insert(0, str(comparison))
    from common import STUDY, datasets, kernels, model_tallies
    from kernel import HI, LO, N_E, N_MU, THERMAL, draw, inverse_transfer

    torch.set_num_threads(1)
    digest = hashlib.sha256(a.cross_sections.read_bytes()).hexdigest()
    expected = json.loads((STUDY / "data/train.json").read_text())["cross_section_index_sha256"]
    if digest != expected:
        raise SystemExit("Cross-section index differs from the frozen study library")
    openmc.config["cross_sections"] = str(a.cross_sections)
    a.out.mkdir(parents=True, exist_ok=True)

    class Intervention:
        def __init__(self, network, grid, xs, change):
            self.net, self.grid, self.xs, self.change = network, grid, xs, change

        @staticmethod
        def thermal(reg, loge):
            return (reg == 0) & (loge < np.log10(0.625))

        def sigma(self, reg, loge, enrichment):
            rate = self.net.sigma(reg, loge, enrichment)
            if self.change in ("rate", "both"):
                i = self.thermal(reg, loge)
                rate[i] = np.interp(10 ** loge[i], self.grid, self.xs[0])
            return rate

        @torch.inference_mode()
        def collide(self, reg, loge, enrichment, rng):
            if self.change == "scatter":
                end, new, mu = self.net.collide(reg, loge, enrichment, rng)
                i = np.flatnonzero(self.thermal(reg, loge) & ~end)
                # Rejection sampling preserves the table's joint distribution conditional on survival.
                for _ in range(200):
                    if not len(i):
                        return end, new, mu
                    stop, e, angle = table.collide(reg[i], loge[i], enrichment[i], rng)
                    new[i[~stop]], mu[i[~stop]] = np.clip(e[~stop], LO + .01, HI - .01), angle[~stop]
                    i = i[stop]
                raise RuntimeError("No surviving table outcome at a sampled incident energy")
            if self.change not in ("termination", "both"):
                return self.net.collide(reg, loge, enrichment, rng)
            i = self.thermal(reg, loge)
            end = np.empty(len(reg), dtype=bool)
            new, mu = np.empty(len(reg)), np.empty(len(reg))
            end[~i], new[~i], mu[~i] = self.net.collide(reg[~i], loge[~i], enrichment[~i], rng)
            if not i.any():
                return end, new, mu
            log = loge[i]
            energy = 10 ** log
            total = np.interp(energy, self.grid, self.xs[0])
            absorption = np.interp(energy, self.grid, self.xs[1])
            end[i] = rng.random(i.sum()) < np.clip(absorption / total, 0, 1)
            # Sample the unchanged learned joint scattering outcome, conditional on survival.
            net = self.net.outcome[0]
            h = net.hidden(*self.net._t(log, enrichment[i]))
            cold = log < THERMAL
            b = np.where(cold, draw(net.thermal(h), rng), draw(net.energy(h), rng))
            ratio, thermal = self.net.edges[0]
            low = np.where(cold, thermal[b], ratio[b])
            high = np.where(cold, thermal[b + 1], ratio[b + 1])
            q = low + rng.random(i.sum()) * (high - low)
            outgoing = np.where(cold, q, log + np.log10(np.maximum(inverse_transfer(q), 1e-9)))
            new[i] = np.where(end[i], log, np.clip(outgoing, LO + .01, HI - .01))
            angle = draw(net.angle(torch.cat([h, net.bin(torch.tensor(b + N_E * cold))], 1)), rng)
            mu[i] = np.clip(-1 + 2 * (angle + rng.random(i.sum())) / N_MU, -1, 1)
            return end, new, mu

    models = kernels("network")
    table = kernels("interpolated table")[0] if a.scatter else None
    cases = [c for c in datasets.runs("develop") if c["enrichment"] < 2.5 or c["enrichment"] > 4]
    arms = ("baseline", "rate", "termination", "both", "scatter") if a.scatter else ("baseline", "rate", "termination", "both")
    for j, case in enumerate(cases):
        mat = openmc.Material()
        mat.set_density("g/cm3", 10.5)
        mat.add_element("U", 1.0, enrichment=case["enrichment"])
        mat.add_element("O", 2.0)
        grid, xs = openmc.plotter.calculate_cexs(mat, ["total", "absorption"], temperature=294.0)
        with np.load(comparison / "work" / f"ref_{case['case']}.npz") as ref:
            reference, se = ref["flux"][0, 0].item(), ref["flux_se"][0, 0].item()
        for rep in range(2):
            for change in arms:
                out = a.out / f"{case['case']}_{change}_{rep}.json"
                if out.exists():
                    continue
                models_for_arm = models if change == "baseline" else [Intervention(k, grid, xs, change) for k in models]
                flux, absorb, _ = model_tallies(models_for_arm, STUDY / "data", case, a.histories, 7011 + 10 * j + rep)
                result = dict(case=case["case"], enrichment=case["enrichment"], intervention=change,
                              repeat=rep, histories=3 * (a.histories // 3), reference=reference, reference_se=se,
                              thermal_fuel_flux=float(flux[0, 0]), signed_error_percent=float(100 * (flux[0, 0] / reference - 1)),
                              thermal_fuel_absorptions_per_source=float(absorb[0, 0]))
                out.write_text(json.dumps(result, indent=2) + "\n")
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
