"""Split the frozen network's thermal absorption cross-section error at a fixed spectrum."""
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
    p.add_argument("--study", required=True, type=Path)
    p.add_argument("--cross-sections", required=True, type=Path)
    a = p.parse_args()
    study = a.study.resolve()
    lock = json.loads((study / "results/lock.json").read_text())
    for name in ("datasets.py", "pin.py", "kernel.py", *(f"results/kernel_{s}.pt" for s in (11, 12, 13))):
        if hashlib.sha256((study / name).read_bytes()).hexdigest() != lock["sha256"][name]:
            raise SystemExit(f"Changed input: {name}")
    expected = json.loads((study / "data/train.json").read_text())["cross_section_index_sha256"]
    if hashlib.sha256(a.cross_sections.read_bytes()).hexdigest() != expected:
        raise SystemExit("Cross-section index differs from the original")
    openmc.config["cross_sections"] = str(a.cross_sections)
    sys.path.insert(0, str(study))
    from datasets import runs, tracks
    from kernel import Learned
    from pin import radii, region

    torch.set_num_threads(1)
    rng = np.random.default_rng(1)
    parts, lengths = [], []
    for case in runs("train"):
        tr = tracks(case)
        i = np.flatnonzero((tr["event"] >= 0) & (tr["e"] < .625))
        rad = np.repeat(radii(case["fuel_radius"])[None], len(i), axis=0)
        i = i[region(tr["x"][i], tr["u"][i], rad, 1e-8) == 0]
        length = np.linalg.norm(tr["x"][i + 1] - tr["x"][i], axis=1)
        parts.append(tr["e"][rng.choice(i, 2000, p=length / length.sum())])
        lengths.append(length.sum())
    n = rng.multinomial(20_000, np.asarray(lengths) / sum(lengths))
    energy = np.concatenate([rng.choice(e, k) for e, k in zip(parts, n)])
    loge = np.log10(energy)
    nets = [Learned.load(study / "results" / f"kernel_{s}.pt") for s in (11, 12, 13)]
    result = []
    for enrichment in (2., 2.4697, 3.5, 4.3462, 4.7029, 5.):
        material = openmc.Material()
        material.set_density("g/cm3", 10.5)
        material.add_element("U", 1., enrichment=enrichment)
        material.add_element("O", 2.)
        grid, xs = openmc.plotter.calculate_cexs(material, ["total", "absorption"], temperature=294.)
        total_ref, absorb_ref = [np.interp(energy, grid, x) for x in xs]
        prob_ref = absorb_ref / total_ref
        rows = []
        for net in nets:
            le, en = net._t(loge, np.full(len(loge), enrichment))
            with torch.inference_mode():
                total = net.hazard[0](le, en).exp().numpy().astype(float)
                head = net.outcome[0]
                prob = head.end(head.hidden(le, en)).sigmoid().squeeze(1).numpy().astype(float)
            rate_term = (total - total_ref) * (prob + prob_ref) / 2
            prob_term = (prob - prob_ref) * (total + total_ref) / 2
            norm = 100 / absorb_ref.mean()
            rows.append([norm * np.mean(x) for x in (total * prob - absorb_ref, rate_term, prob_term)])
        total_error, rate, probability = np.mean(rows, axis=0)
        np.testing.assert_allclose(total_error, rate + probability, atol=1e-10)
        result.append(dict(enrichment=enrichment, thermal_absorption_error_percent=float(total_error),
                           total_rate_term_pp=float(rate), termination_probability_term_pp=float(probability)))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
