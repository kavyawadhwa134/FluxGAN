"""Learned forecasters with equal inputs, tuning rule and stopping rule.

target 'power': change in power from the last reading. target 'rod': change in rod position, used to drive the filter.
"""
import argparse
import itertools
import time

import numpy as np
import torch
from torch import nn

from data import training
from sim import HERE

EPOCHS, PATIENCE = 60, 8


class Net(nn.Module):
    def __init__(self, kind, history, extra, hidden=48):
        super().__init__()
        self.kind, self.pool = kind, 4 if history > 40 else 1     # long histories: 40 s at 1 Hz plus a 4 s mean of the rest
        if kind == "lstm":
            self.core = nn.LSTM(4, hidden, batch_first=True)
            n = hidden
        else:
            n = 4 * (40 + (history - 40) // 4)
        self.head = nn.Sequential(nn.Linear(n + extra, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 20))

    def forward(self, x, e):
        if self.pool > 1:
            old = x[:, :-40].reshape(len(x), -1, 4, 4).mean(2)
            x = torch.cat([old, x[:, -40:]], 1)
        h = self.core(x)[1][0][-1] if self.kind == "lstm" else x.flatten(1)
        return self.head(torch.cat([h, e], 1))


def loss(p, y):
    d = (p - y)**2
    return .5 * d.mean() + .5 * d[:, -1].mean()


def fit(kind, history, known, target, seed):
    a, b = training("train", history, known, 4), training("val", history, known, 10)
    k = 2 if target == "power" else 3
    sd = float(a[k].std())
    t = lambda d: (torch.tensor(d[0]), torch.tensor(d[1]), torch.tensor(d[k] / sd))
    (x, e, y), (vx, ve, vy) = t(a), t(b)
    torch.manual_seed(seed)
    net, g = Net(kind, history, e.shape[1]), torch.Generator().manual_seed(seed + 1)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.4, patience=3)
    best, state, bad = np.inf, None, 0
    for ep in range(1, EPOCHS + 1):
        net.train()
        for i in torch.randperm(len(y), generator=g).split(256):
            opt.zero_grad(set_to_none=True)
            loss(net(x[i], e[i]), y[i]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        net.eval()
        with torch.inference_mode():
            v = float(loss(net(vx, ve), vy))
        sched.step(v)
        if v < best - 1e-5:
            best, state, bad, at = v, {q: w.clone() for q, w in net.state_dict().items()}, 0, ep
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    return {"state": state, "sd": sd, "epoch": at, "stopped": ep, "val_rmse": best**.5 * sd, "windows": len(y)}


def ridge(history, known, target):
    a, b = training("train", history, known, 4), training("val", history, known, 10)
    k = 2 if target == "power" else 3
    X, V = [np.c_[d[0].reshape(len(d[0]), -1), d[1], np.ones(len(d[0]))].astype(float) for d in (a, b)]
    G, r, best = X.T @ X, X.T @ a[k], (np.inf,)
    for lam in (.1, 1, 10, 100, 1000, 10000):
        W = np.linalg.solve(G + lam * np.eye(len(G)), r)
        d = (V @ W - b[k])**2
        v = .5 * d.mean() + .5 * d[:, -1].mean()
        if v < best[0]:
            best = (v, lam, W)
    return {"W": best[2], "lam": best[1], "val_rmse": best[0]**.5}


JOBS = [(kind, h, known, target, s) for h, (known, target), kind, s in itertools.product(
    (40, 160), ((False, "power"), (True, "power"), (False, "rod")), ("ridge", "mlp", "lstm"), (1, 2, 3)) if kind != "ridge" or s == 1]


def name(job):
    kind, h, known, target, s = job
    return f"{kind}_{h}_{'known' if known else 'unknown'}_{target}_{s}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--part", type=int, required=True)
    p.add_argument("--of", type=int, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    (HERE / "models").mkdir(exist_ok=True)
    order = sorted(JOBS, key=lambda j: (j[0] != "lstm", -j[1]))
    for job in order[a.part::a.of]:
        out = HERE / "models" / (name(job) + ".pt")
        if out.exists():
            continue
        t = time.time()
        r = ridge(*job[1:4]) if job[0] == "ridge" else fit(*job)
        torch.save(r, out)
        print(name(job), {k: v for k, v in r.items() if k in ("epoch", "stopped", "val_rmse", "lam", "windows")}, round(time.time() - t), "s", flush=True)
