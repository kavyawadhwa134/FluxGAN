"""Unstructured comparison networks trained with the energy score.

lstm:    the FluxGAN stochastic LSTM layout, five-record prefix, given pitch, fuel radius and enrichment
raymlp:  last record only, plus three straight-line ray-traced points
Outputs are (x, y, z, log10 E, alive) in scaled units, relative to the last record.
"""
import argparse
import time

import numpy as np
import torch
from torch import nn

from datasets import HERE, HORIZON, geometry, windows
from kernel import NoCollisions, forecast

LATENT = 6
SCALE = np.array([0.63, 0.63, 0.63, 2.2, 1.0])   # cm, cm, cm, dex, alive


def inputs(w, kind):
    p = w["prefix"].copy()
    p[..., 2] -= p[:, -1:, 2]                      # axial position is translation invariant
    last = p[:, -1]
    cond = np.c_[(w["enrichment"] - 3.5) / 1.5, (w["pitch"] - 1.275) / .125, (w["fuel_radius"] - .4) / .04]
    q = p.copy()
    q[..., :3] /= SCALE[:3]
    q[..., 3] = (q[..., 3] - 1.0) / 3
    if kind == "raymlp":
        ray = forecast(NoCollisions(), last[:, :3], last[:, 4:], last[:, 3], geometry(w), 1, HORIZON,
                       np.random.default_rng(0))[:, 0, :, :3] / SCALE[:3]
        q = np.concatenate([q[:, -1], ray.reshape(len(q), -1)], 1)[:, None]
    base = np.concatenate([last[:, :4] / SCALE[:4], np.zeros((len(p), 1))], 1)
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    return t(q), t(cond), t(base)


def targets(w):
    y = w["target"].copy()
    y[..., 2] -= w["prefix"][:, -1:, 2]
    return torch.tensor(y / SCALE, dtype=torch.float32)


class LSTM(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.encoder = nn.LSTM(7 + 3, hidden, batch_first=True)
        self.decoder = nn.LSTM(7 + 3 + LATENT + 1, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 5)

    def forward(self, q, cond, base, z):
        _, s = self.encoder(torch.cat([q, cond[:, None].expand(-1, q.shape[1], -1)], 2))
        step = torch.linspace(1 / HORIZON, 1, HORIZON).view(1, -1, 1).expand(len(q), -1, 1)
        c = torch.cat([q[:, -1], cond, z], 1)[:, None].expand(-1, HORIZON, -1)
        o = self.out(self.decoder(torch.cat([c, step], 2), s)[0])
        return torch.cat([base[:, None, :4] + o[..., :4], torch.sigmoid(o[..., 4:] + 4)], 2)


class RayMLP(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16 + 3 + LATENT, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 5 * HORIZON))

    def forward(self, q, cond, base, z):
        q = q[:, 0]
        o = self.net(torch.cat([q, cond, z], 1)).view(-1, HORIZON, 5)
        ray = q[:, 7:].view(-1, HORIZON, 3)
        return torch.cat([ray + o[..., :3], base[:, None, 3:4] + o[..., 3:4], torch.sigmoid(o[..., 4:] + 4)], 2)


KINDS = {"lstm": LSTM, "raymlp": RayMLP}


def norm(a):
    return a.flatten(1).norm(dim=1)


def energy_loss(net, q, c, b, y, g):
    z = torch.randn(2, len(q), LATENT, generator=g)
    s, t = net(q, c, b, z[0]), net(q, c, b, z[1])
    return (.5 * (norm(s - y) + norm(t - y)) - .5 * norm(s - t)).mean() / np.sqrt(5 * HORIZON)


@torch.inference_mode()
def sample(nets, w, kind, draws, seed=5):
    """Equal shares of draws from each trained seed, returned in physical units."""
    q, c, b = inputs(w, kind)
    g = torch.Generator().manual_seed(seed)
    each = np.full(len(nets), draws // len(nets)); each[:draws % len(nets)] += 1
    out = [torch.stack([net(q, c, b, torch.randn(len(q), LATENT, generator=g)) for _ in range(n)], 1)
           for net, n in zip(nets, each)]
    o = torch.cat(out, 1).double().numpy() * SCALE
    o[..., 2] += w["prefix"][:, -1, 2][:, None, None]
    return o


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=KINDS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--per-history", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    tr, va = windows("train", a.per_history, 1), windows("validation", 1, 2)
    x, y, vx, vy = inputs(tr, a.kind), targets(tr), inputs(va, a.kind), targets(va)
    net, g = KINDS[a.kind](), torch.Generator().manual_seed(a.seed + 1)
    batch, n = 512, len(y)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * (n // batch), 3e-5)
    best, t = (np.inf, None, 0), time.time()
    for ep in range(1, a.epochs + 1):
        for i in torch.randperm(n, generator=g)[:n // batch * batch].view(-1, batch):
            opt.zero_grad(set_to_none=True)
            energy_loss(net, *(v[i] for v in x), y[i], g).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.)
            opt.step(); sched.step()
        with torch.inference_mode():
            vg = torch.Generator().manual_seed(9)
            v = float(np.mean([energy_loss(net, *vx, vy, vg) for _ in range(8)]))
        if v < best[0]:
            best = (v, {k: q.clone() for k, q in net.state_dict().items()}, ep)
        print(ep, round(v, 5), round(time.time() - t), flush=True)
    torch.save({"state": best[1], "epoch": best[2], "validation": best[0], "windows": n}, HERE / "work" / f"{a.kind}_{a.seed}.pt")


if __name__ == "__main__":
    main()
