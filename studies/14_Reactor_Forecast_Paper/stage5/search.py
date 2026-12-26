"""Validation-only search: known rod, 160 s, both populations, nine trials for each network kind. Nothing here reads
development or test runs. Every trial's weights are kept in search_models/. Search uses 150 training runs per family;
the chosen settings are retrained at the final training size afterwards."""
import argparse
import csv
import multiprocessing
import os
from itertools import product
from multiprocessing import Pool
import time

import torch
from torch import nn

from run5 import HERE
import study
from study import ORIGINS  # noqa: F401
from learn_net import loss


DEVICE = os.environ.get("DEVICE", "cpu")          # 'cuda' on the GPU node


class Net(nn.Module):
    """Same inputs as the stage 3 network, with width, depth and dropout exposed."""
    def __init__(self, kind, extra, hidden, depth, drop):
        super().__init__()
        self.kind = kind
        if kind == "lstm":
            self.core, n = nn.LSTM(4, hidden, batch_first=True), hidden
        else:
            n = 4 * (40 + 30)
        layers = []
        for _ in range(depth):
            layers += [nn.Linear(n + extra if not layers else 2 * hidden, 2 * hidden), nn.SiLU(), nn.Dropout(drop)]
        self.head = nn.Sequential(*layers, nn.Linear(2 * hidden, 20))

    def forward(self, x, e):
        x = torch.cat([x[:, :-40].reshape(len(x), 30, 4, 4).mean(2), x[:, -40:]], 1)
        h = self.core(x)[1][0][-1] if self.kind == "lstm" else x.flatten(1)
        return self.head(torch.cat([h, e], 1))


def train(kind, a, b, cfg, seed, cap=150, patience=10):
    hidden, depth, drop, lr, wd, batch = cfg
    sd = float(a[2].std())
    (x, e, y), (vx, ve, vy) = [tuple(torch.tensor(v).to(DEVICE) for v in (d[0], d[1], d[2] / sd)) for d in (a, b)]
    torch.manual_seed(seed)
    net, g = Net(kind, e.shape[1], hidden, depth, drop).to(DEVICE), torch.Generator().manual_seed(seed + 1)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.4, patience=4)
    best, state, bad, at = float("inf"), None, 0, 0
    for ep in range(1, cap + 1):
        net.train()
        for i in torch.randperm(len(y), generator=g).split(batch):
            opt.zero_grad(set_to_none=True)
            loss(net(x[i], e[i]), y[i]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        net.eval()
        with torch.inference_mode():
            v = float(loss(net(vx, ve), vy))
        sched.step(v)
        if v < best * (1 - 1e-4):
            best, state, bad, at = v, {k: w.cpu().clone() for k, w in net.state_dict().items()}, 0, ep
        else:
            bad += 1
            if bad >= patience:
                break
    return {"state": state, "sd": sd, "cfg": cfg, "epoch": at, "val": best * sd**2}


MLP = [(32, 2, 0, 2e-3, 1e-3, 256), (64, 2, 0, 2e-3, 1e-3, 256), (128, 2, 0, 1e-3, 1e-3, 256), (128, 3, 0, 1e-3, 1e-2, 256), (64, 3, 0, 1e-3, 1e-2, 256),
       (128, 2, .1, 1e-3, 1e-3, 256), (64, 2, .1, 2e-3, 1e-2, 256), (64, 2, 0, 5e-4, 1e-2, 128), (256, 2, .1, 5e-4, 1e-2, 256)]
LSTM = [(48, 2, 0, 2e-3, 1e-3, 256), (96, 2, 0, 2e-3, 1e-3, 256), (96, 1, 0, 3e-3, 1e-3, 256), (64, 2, 0, 4e-3, 1e-2, 256), (96, 2, .1, 2e-3, 1e-2, 256),
        (32, 2, 0, 3e-3, 1e-3, 256), (128, 2, 0, 1e-3, 1e-3, 256), (64, 3, 0, 2e-3, 1e-2, 256), (64, 2, 0, 1e-3, 1e-3, 128)]


def one(job):
    torch.set_num_threads(1)
    kind, i, pop = job
    t = time.time()
    path = HERE / "search_models" / f"{kind}_{i}_{pop}.pt"
    r = None
    if path.exists():                                      # resume: reuse a finished trial with the same settings
        try:
            r = torch.load(path, map_location="cpu", weights_only=False)
            if tuple(r["cfg"]) != tuple((MLP if kind == "mlp" else LSTM)[i]):
                r = None
        except Exception:
            r = None
    if r is None:
        a, b = [study.training(s, pop, 160, True, "power", k) for s, k in (("train", 10), ("val", 12))]
        r = train(kind, a, b, (MLP if kind == "mlp" else LSTM)[i], 1)
        torch.save(r, path)
    row = (kind, i, pop, *r["cfg"], r["epoch"], r["val"], round(time.time() - t))
    print(row, flush=True)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--jobs", type=int, default=3); a = p.parse_args()
    jobs = [("mlp", i, q) for i, q in product(range(len(MLP)), ("varied", "structural"))] + [("lstm", i, q) for i, q in product(range(len(LSTM)), ("varied", "structural"))]
    (HERE / "search_models").mkdir(exist_ok=True)
    if DEVICE != "cpu":
        multiprocessing.set_start_method("spawn", force=True)   # CUDA cannot be forked
    with Pool(a.jobs) as pool:
        rows = pool.map(one, jobs, chunksize=1)
    with open(HERE / "search.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow("kind config population hidden depth dropout lr weight_decay batch epoch val seconds".split()); w.writerows(rows)
