"""Fit the structured kernel by maximum likelihood on training flights; select epochs on validation runs."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from datasets import HERE, flights
from kernel import MATERIALS, N_E, N_MU, THERMAL, Learned, transfer


def tensors(f, m, edges=None):
    i = f["region"] == m
    g = {k: v[i] for k, v in f.items()}
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    flight = (t(g["loge"]), t((g["enrichment"] - 3.5) / 1.5), t(g["length"]), t(g["event"] > 0))
    c = g["event"] > 0
    s = transfer(10 ** (g["loge_out"][c] - g["loge"][c]))
    out = g["loge_out"][c]
    cold = g["loge"][c] < THERMAL
    live = g["event"][c] == 1
    if edges is None:
        edges = []
        for values in (s[live & ~cold], out[live & cold]):
            q = np.unique(np.quantile(values, np.linspace(0, 1, N_E + 1)))
            if len(q) != N_E + 1:
                raise ValueError("Energy quantiles are not distinct.")
            edges.append(q)
        edges[0][0], edges[0][-1] = 0., max(edges[0][-1], 1.) + 1e-3
    b = np.where(cold, np.searchsorted(edges[1], out, "right"), np.searchsorted(edges[0], s, "right")) - 1
    b = np.clip(b, 0, N_E - 1)
    a = np.clip(((g["mu"][c] + 1) / 2 * N_MU).astype(int), 0, N_MU - 1)
    outcome = (t(g["loge"][c]), t((g["enrichment"][c] - 3.5) / 1.5), t(~live), torch.tensor(b), torch.tensor(a), torch.tensor(cold))
    return flight, outcome, edges


def hazard_loss(net, b):
    log_s = net(b[0], b[1])
    return (log_s.exp() * b[2] - b[3] * log_s).mean()


def outcome_loss(net, b):
    h = net.hidden(b[0], b[1])
    live = 1 - b[2]
    end = F.binary_cross_entropy_with_logits(net.end(h).squeeze(1), b[2])
    cold = b[5]
    e = F.cross_entropy(torch.where(cold[:, None], net.thermal(h), net.energy(h)), b[3], reduction="none")
    a = F.cross_entropy(net.angle(torch.cat([h, net.bin(b[3] + N_E * cold.long())], 1)), b[4], reduction="none")
    return end + ((e + a) * live).mean()


def train(net, loss, data, val, epochs, batch, lr, decay, seed):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay)
    n = len(data[0])
    steps = max(1, n // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps + 1)
    best, log = (np.inf, None, 0), []
    for ep in range(1, epochs + 1):
        p = torch.randperm(n, generator=g)
        for k in range(steps):
            i = p[k * batch:(k + 1) * batch]
            opt.zero_grad(set_to_none=True)
            loss(net, [d[i] for d in data]).backward()
            opt.step(); sched.step()
        with torch.inference_mode():
            v = np.mean([float(loss(net, [d[j:j + 65536] for d in val])) for j in range(0, len(val[0]), 65536)])
        log.append(v)
        if v < best[0]:
            best = (v, {k: x.clone() for k, x in net.state_dict().items()}, ep)
    net.load_state_dict(best[1])
    return best[2], log


def fit(train_f, val_f, seed, epochs, batch, lr=4e-3, decay=1e-4, only=None):
    torch.manual_seed(seed)
    k, report = Learned(), {}
    for m in MATERIALS:
        if only is not None and m != only:
            continue
        fl, oc, k.edges[m] = tensors(train_f, m)
        vfl, voc, _ = tensors(val_f, m, k.edges[m])
        t = time.time()
        a = train(k.hazard[m], hazard_loss, fl, vfl, epochs, batch, lr, decay, seed)
        b = train(k.outcome[m], outcome_loss, oc, voc, epochs, max(256, batch // 4), lr, decay, seed + 1)
        report[m] = {"flights": len(fl[0]), "collisions": len(oc[0]), "hazard_epoch": a[0], "outcome_epoch": b[0],
                     "hazard_val": a[1], "outcome_val": b[1], "seconds": time.time() - t}
        print(m, {q: v for q, v in report[m].items() if "val" not in q}, "last val", a[1][-2:], b[1][-2:], flush=True)
    return k, report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--material", type=int, choices=MATERIALS, required=True, help="fit one material; combine with merge.py")
    a = p.parse_args()
    torch.set_num_threads(1)
    out = HERE / "work"
    out.mkdir(exist_ok=True)
    k, r = fit(flights("train"), flights("validation"), a.seed, a.epochs, a.batch, only=a.material)
    m = a.material
    torch.save({"hazard": k.hazard[m].state_dict(), "outcome": k.outcome[m].state_dict(), "edges": k.edges[m],
                "report": r[m]}, out / f"kernel_{a.seed}_{m}.pt")
