"""Stage 3 data assembly and learned forecasters. Labels are delivered noisy readings; clean power is for scoring only."""
import argparse
import itertools
import time

import numpy as np
import torch
from torch import nn

from filters import tables
from plant import HERE, make
from learn_net import Net, loss

ORIGINS = np.arange(159, 310, 12)
SEEN = ("sine", "step", "ramp")
SPLIT = {"train": (1100000, 150), "val": (1200000, 40), "dev": (1300000, 60)}
CAP, PATIENCE = 200, 10
UNIT = np.array([2, 1.5, 1.2])


def inputs(packets, origins, history, future):
    """future: rod at origin+1..+20 (runs, origins, 20) or None. All values relative to the last delivered reading."""
    n, O = len(packets), np.asarray(origins)
    run, org = np.repeat(np.arange(n), len(O)), np.tile(O, n)
    k = org[:, None] + np.arange(-history + 1, 1)
    w = packets[run[:, None], k].copy()
    w[..., 3] = np.clip(k - w[..., 3], 0, 12) / 6
    last = w[:, -1, :3].copy()
    w[..., :3] = (w[..., :3] - last[:, None]) / UNIT
    e = (last - [100, 580, 55]) / UNIT
    if future is not None:
        e = np.c_[e, (future.reshape(len(run), 20) - last[:, 2:]) / UNIT[2]]
    return w.astype(np.float32), e.astype(np.float32), last


def ahead(a, origins):
    return np.stack([a[:, o + 1:o + 21] for o in origins], 1)


def training(split, population, history, known, target, stride):
    O, parts = np.arange(159, 310, stride), []
    first, n = SPLIT[split]
    for f in SEEN:
        d = make(range(first, first + n), f, population)
        y = ahead(d["packets"]["clean"][..., 0 if target == "power" else 2], O).reshape(-1, 20)      # noisy readings
        for tel in ("clean", "poor"):
            x, e, last = inputs(d["packets"][tel], O, history, ahead(d["rod"], O) if known else None)
            parts.append((x, e, (y - last[:, :1] if target == "power" else y - last[:, 2:]).astype(np.float32)))
    return [np.concatenate(q) for q in zip(*parts)]


def train_net(kind, a, b, history, seed):
    sd = float(a[2].std())
    (x, e, y), (vx, ve, vy) = [(torch.tensor(d[0]), torch.tensor(d[1]), torch.tensor(d[2] / sd)) for d in (a, b)]
    torch.manual_seed(seed)
    net, g = Net(kind, history, e.shape[1]), torch.Generator().manual_seed(seed + 1)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.4, patience=3)
    best, state, bad, at = np.inf, None, 0, 0
    for ep in range(1, CAP + 1):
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
        if v < best * (1 - 1e-4):
            best, state, bad, at = v, {k: w.clone() for k, w in net.state_dict().items()}, 0, ep
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    return {"state": state, "sd": sd, "epoch": at, "stopped": ep, "val": best**.5 * sd}


def train_ridge(a, b):
    X, V = [np.c_[d[0].reshape(len(d[0]), -1), d[1], np.ones(len(d[0]))].astype(float) for d in (a, b)]
    G, r, best = X.T @ X, X.T @ a[2], (np.inf,)
    for lam in 10.0 ** np.arange(-3, 6):
        W = np.linalg.solve(G + lam * np.eye(len(G)), r)
        d = (V @ W - b[2])**2
        v = .5 * d.mean() + .5 * d[:, -1].mean()
        if v < best[0]:
            best = (v, lam, W)
    return {"W": best[2], "lam": best[1], "val": best[0]**.5}


def tag(kind, history, known, target, population, seed):
    return f"{kind}_{history}_{'known' if known else 'unknown'}_{target}_{population}_{seed}"


def run_model(name, x, e):
    m = torch.load(HERE / "models" / f"{name}.pt", weights_only=False)
    if "W" in m:
        return np.c_[x.reshape(len(x), -1), e, np.ones(len(x))] @ m["W"]
    kind, history = name.split("_")[0], x.shape[1]
    net = Net(kind, history, e.shape[1])
    net.load_state_dict(m["state"])
    with torch.inference_mode():
        return np.concatenate([net.eval()(p, q).double().numpy() for p, q in zip(torch.tensor(x).split(4096), torch.tensor(e).split(4096))]) * m["sd"]


SEEDS = {"ridge": (1,), "mlp": (1, 2, 3, 4, 5), "lstm": (1, 2, 3)}
JOBS = [(k, h, kn, "power", p, s) for h, kn, p, k in itertools.product((40, 160), (False, True), ("nominal", "varied"), SEEDS) for s in SEEDS[k]]
JOBS += [(k, h, False, "rod", "nominal", s) for h, k in itertools.product((40, 160), SEEDS) for s in SEEDS[k]]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--part", type=int, required=True); p.add_argument("--of", type=int, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    (HERE / "models").mkdir(exist_ok=True)
    cost = {"ridge": 0, "mlp": 1, "lstm": 2}
    for job in sorted(JOBS, key=lambda j: (-cost[j[0]], -j[1], str(j)))[a.part::a.of]:
        out = HERE / "models" / f"{tag(*job)}.pt"
        if out.exists():
            continue
        t = time.time()
        kind, h, known, target, pop, seed = job
        A, B = training("train", pop, h, known, target, 10), training("val", pop, h, known, target, 12)
        r = train_ridge(A, B) if kind == "ridge" else train_net(kind, A, B, h, seed)
        torch.save(r, out)
        print(tag(*job), {k: v for k, v in r.items() if k in ("lam", "epoch", "stopped", "val")}, len(A[0]), round(time.time() - t), "s", flush=True)
