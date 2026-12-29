"""Runs the three post-hoc checks. Usage: run_checks.py ROOT OUT WORKERS   (ROOT holds studies/{12,13,17,18}). No locked file is written."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch

ROOT, OUT, N = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), int(sys.argv[3])
S12, S13, V = ROOT / "studies/12_Structured_Tracks", ROOT / "studies/13_Table_Comparison", ROOT / "studies/17_VERA_Pin"
sys.path[:0] = [str(S12), str(S13)]
import common                                                     # noqa: E402
import kernel as K                                                # noqa: E402
from kernel import Learned, N_E, N_MU, THERMAL, LO, HI, MATERIALS  # noqa: E402

SEEDS = (11, 12, 13)


class Fine(Learned):
    """Same networks; a thermal outgoing energy is drawn from 16 training-quantile sub-bins of the chosen bin."""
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
            b = np.where(cold, K.draw(net.thermal(h), rng), K.draw(net.energy(h), rng))
            ratio_edges, thermal_edges = self.edges[m]
            lo = np.where(cold, thermal_edges[b], ratio_edges[b])
            hi = np.where(cold, thermal_edges[b + 1], ratio_edges[b + 1])
            j = rng.integers(16, size=len(i))
            lo = np.where(cold, self.sub[m][b, j], lo)
            hi = np.where(cold, self.sub[m][b, j + 1], hi)
            s = lo + rng.random(len(i)) * (hi - lo)
            new[i] = np.where(cold, s, loge[i] + np.log10(np.maximum(K.inverse_transfer(s), 1e-9)))
            a = K.draw(net.angle(torch.cat([h, net.bin(torch.tensor(b + N_E * cold))], 1)), rng)
            mu[i] = np.clip(-1 + 2 * (a + rng.random(len(i))) / N_MU, -1, 1)
        new[end] = loge[end]
        return end, np.clip(new, LO + .01, HI - .01), mu


def models(data, arm):
    folder, name = (V / "models", "kernel_{}.pt") if data == "vera" else (S12 / "results", "kernel_{}.pt")
    cls = Fine if arm == "fine" else Learned
    seeds = [int(arm[4:])] if arm.startswith("seed") else SEEDS
    out = []
    for s in seeds:
        k = cls.load(folder / name.format(s))
        if arm == "water":
            w = torch.load(ROOT / f"studies/18_VERA_Diagnostics/water/water_{s}.pt", map_location="cpu", weights_only=False)
            k.hazard[3].load_state_dict(w["hazard"])
            k.outcome[3].load_state_dict(w["outcome"])
            k.edges[3] = w["edges"]
        if arm == "fine":
            q = np.load(OUT / "quantiles.npz")
            k.sub = {m: q[f"{data}_{s}_{m}"] for m in MATERIALS}
        out.append(k)
    return out


def job(spec):
    torch.set_num_threads(1)
    data, arm, case, i = spec
    import pin                                                    # VERA gap and cladding differ (vera.py sets them on import)
    pin.GAP, pin.CLAD = (0.418 - 0.4096, 0.475 - 0.418) if data == "vera" else (0.01, 0.06)
    out = OUT / "tallies" / f"{data}_{arm}_{case['case']}.npz"
    if out.exists():
        return
    base = V / "data" if data == "vera" else S13 / "data"
    count = (1_000_000 if case["case"].startswith("vera") else 200_000)
    seed = (17000 if data == "vera" else 7000) + 10 * i
    flux, absorb, spectrum = common.model_tallies(models(data, arm), base, case, count, seed)
    np.savez(out, flux=flux, absorb=absorb, spectrum=spectrum)


def specs():
    runs = lambda f: json.loads(f.read_text())["runs"]
    vera = [c for c in runs(V / "data/vera.json") if c["case"] == "vera_1B"]
    test = runs(V / "data/test.json")
    n_vera = len(runs(V / "data/vera.json"))
    out = []
    for arm in ("frozen", "water", "seed11", "seed12", "seed13", "fine"):
        out += [("vera", arm, vera[0], 0)] + [("vera", arm, c, n_vera + i) for i, c in enumerate(test)]
    cells = json.loads((S13 / "lock.json").read_text())["cells"]          # both sets, in the order used for the seeds
    for arm in ("frozen", "seed11", "seed12", "seed13", "fine"):
        out += [("cold", arm, c, i) for i, c in enumerate(cells)]
    return out


if __name__ == "__main__":
    (OUT / "tallies").mkdir(parents=True, exist_ok=True)
    s = specs()
    print(len(s), "jobs", flush=True)
    with ProcessPoolExecutor(N) as pool:
        for n, _ in enumerate(pool.map(job, s), 1):
            if n % 50 == 0:
                print(n, flush=True)
    print("done")
