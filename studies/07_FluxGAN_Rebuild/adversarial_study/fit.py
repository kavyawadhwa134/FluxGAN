"""Train matched adversarial ablations and lock checkpoint selection on validation only."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
from train_trajectory import assert_splits, forecast, tensor  # noqa: E402
from trajectory_models import Discriminator, Generator, LATENT, Normalizer, ensemble_energy_score, point_norm  # noqa: E402

RESULTS = HERE / "results"
PROTOCOL = HERE / "protocol.json"
ARCHIVE = PROJECT / "results/trajectory"
WINDOWS = PROJECT / "data/transport/track_windows.npz"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, values):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(values, indent=2) + "\n")
    temporary.replace(path)


def save_csv(path, records):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as file:
        writer = csv.DictWriter(file, list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


class DirectionCritic(nn.Module):
    """Same recurrent critic pattern as the legacy model, with direction visible."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.LSTM(9, 32, batch_first=True)
        self.logit = nn.Linear(32, 1)

    def forward(self, prefix, enrichment, future):
        future_state = torch.cat([future, torch.zeros_like(future[..., :3])], dim=-1)
        sequence = torch.cat([prefix, future_state], dim=1)
        marker = torch.cat([torch.zeros_like(prefix[..., :1]), torch.ones_like(future[..., :1])], dim=1)
        condition = enrichment[:, None, :].expand(-1, sequence.shape[1], -1)
        _, (hidden, _) = self.encoder(torch.cat([sequence, marker, condition], dim=-1))
        return self.logit(hidden[-1]).squeeze(-1)


def init_generator(path, key="generator"):
    model = Generator()
    record = torch.load(path, weights_only=True, map_location="cpu")
    model.load_state_dict(record[key])
    return model.eval()


def checkpoint_path(variant, seed, epoch):
    return RESULTS / "checkpoints" / f"{variant}_{seed}_epoch{epoch:02}.pt"


def parameters_norm(gradients):
    return torch.linalg.vector_norm(torch.cat([g.reshape(-1) for g in gradients]))


def apply_gan_gradients(generator, proper_loss, gan_loss, coefficient, ratio_cap):
    params = tuple(generator.parameters())
    proper = torch.autograd.grad(proper_loss, params, retain_graph=True)
    adv = torch.autograd.grad(gan_loss, params)
    proper_norm = parameters_norm(proper)
    adv_norm = parameters_norm(adv)
    raw_ratio = (coefficient * adv_norm / proper_norm.clamp_min(1e-12)).item()
    applied = coefficient * min(1, ratio_cap / max(raw_ratio, 1e-12))
    cosine = (sum(torch.sum(a * b) for a, b in zip(proper, adv, strict=True)) /
              (proper_norm * adv_norm).clamp_min(1e-12)).item()
    for parameter, grad, competitor in zip(params, proper, adv, strict=True):
        parameter.grad = grad + applied * competitor
    return raw_ratio, raw_ratio * applied / coefficient, cosine


def train_arm(variant, arm, cfg, seed, batch_data):
    torch.manual_seed(seed + 4004)
    generator = init_generator(ARCHIVE / f"lstm_control_{seed}.pt")
    critic = {"none": lambda: None, "legacy": Discriminator, "direction": DirectionCritic}[arm["critic"]]()
    gen_opt = torch.optim.Adam(generator.parameters(), lr=cfg["generator_lr"])
    critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg["critic_lr"]) if critic is not None else None
    data_rng = torch.Generator().manual_seed(seed + 5020)
    noise_rng = torch.Generator().manual_seed(seed + 5051)
    loader = DataLoader(TensorDataset(*batch_data), batch_size=cfg["batch_size"], shuffle=True, generator=data_rng)
    torch.save({"generator": generator.state_dict()}, checkpoint_path(variant, seed, 0))
    log = []
    for epoch in range(1, cfg["epochs"] + 1):
        generator.train()
        scores, dscores, traces = [], [], []
        for prefix, y, cond in loader:
            noise_a, noise_b = torch.randn(2, len(y), LATENT, generator=noise_rng)
            sample_a = generator(prefix, cond, noise_a)
            sample_b = generator(prefix, cond, noise_b)
            score = (
                0.5 * point_norm(sample_a - y) + 0.5 * point_norm(sample_b - y)
                - 0.5 * point_norm(sample_a - sample_b)
            ).mean()
            gen_opt.zero_grad(set_to_none=True)
            if critic is not None:
                critic_opt.zero_grad(set_to_none=True)
                real_logit = critic(prefix, cond, y)
                fake_logit = critic(prefix, cond, sample_a.detach())
                critic_loss = 0.5 * (F.softplus(-real_logit).mean() + F.softplus(fake_logit).mean())
                critic_loss.backward()
                critic_opt.step()
                dscores.append(float(critic_loss.detach()))
            if critic is not None and epoch > cfg["critic_warmup_epochs"]:
                critic.requires_grad_(False)
                cap = cfg["max_adversarial_gradient_fraction"] if arm["cap"] else float("inf")
                gan_loss = F.softplus(-critic(prefix, cond, sample_a)).mean()
                traces.append(apply_gan_gradients(generator, score, gan_loss, arm["coefficient"], cap))
                critic.requires_grad_(True)
            else:
                score.backward()

            torch.nn.utils.clip_grad_norm_(generator.parameters(), 2.0, error_if_nonfinite=True)
            gen_opt.step()
            scores.append(float(score.detach()))

        torch.save({"generator": generator.state_dict()}, checkpoint_path(variant, seed, epoch))
        raw, applied, cos = (np.asarray(traces).T if traces else (np.array([]),) * 3)
        record = {"variant": variant, "seed": seed, "epoch": epoch, "minibatches": len(scores),
                  "energy_score": float(np.mean(scores)), "critic_bce": float(np.mean(dscores)) if dscores else "",
                  "adversarial_minibatches": len(raw), "raw_gradient_ratio_p50": float(np.median(raw)) if len(raw) else "",
                  "raw_gradient_ratio_p95": float(np.quantile(raw, 0.95)) if len(raw) else "",
                  "applied_gradient_ratio_p95": float(np.quantile(applied, 0.95)) if len(raw) else "",
                  "gradient_opposition_fraction": float(np.mean(cos < 0)) if len(raw) else "",
                  "capped_fraction": float(np.mean(applied + 1e-12 < raw)) if len(raw) else ""}
        log.append(record)
        print(f"{variant} seed {seed} epoch {epoch}: train ES {record['energy_score']:.5f}", flush=True)
    return log


def joint_score(draws, y, batch=160):
    values = []
    for i in range(0, len(y), batch):
        values.append(ensemble_energy_score(tensor(draws[i:i+batch]), tensor(y[i:i+batch])).numpy())
    return np.concatenate(values)


def bounds_and_scale(samples, scales):
    center = samples.mean(axis=1, keepdims=True)
    result = center + (samples - center) * np.asarray(scales, dtype=np.float32).reshape(1, 1, 1, 4)
    result[..., :3] = np.clip(result[..., :3], -1, 1)
    return result


def calibration_scales(samples, target):
    point = samples.mean(axis=1)
    low, high = np.quantile(samples, (0.05, 0.95), axis=1)
    needed = np.where(target < point, (point - target) / np.maximum(point - low, 1e-6),
                      (target - point) / np.maximum(high - point, 1e-6))
    return np.quantile(needed.reshape(-1, 4), 0.90, axis=0).tolist()


def validation_check(samples, target):
    low, high = np.quantile(samples, (0.05, 0.95), axis=1)
    return {"joint_energy_score": float(joint_score(samples, target).mean()),
            "marginal_90pct_coverage": float(np.mean((low <= target) & (target <= high))),
            "marginal_interval_width_normalized": float(np.mean(high - low))}


def prepare(cfg):
    with np.load(WINDOWS, allow_pickle=False) as file:
        folds = file["split"]
        data = {key: file[key] for key in ("seed", "case", "enrichment", "history")}
        data["split"] = folds
        assert_splits(data)
        train = np.flatnonzero(folds == "train")
        valid = np.flatnonzero(folds == "validation")
        rng = np.random.default_rng(6400)
        chosen = []
        for seed in np.unique(data["seed"][train]):
            in_run = train[data["seed"][train] == seed]
            chosen.extend(rng.choice(in_run, min(cfg["max_histories_per_training_run"], len(in_run)), replace=False))
        training = np.sort(chosen)
        state = torch.load(ARCHIVE / "inference_config.pt", weights_only=True, map_location="cpu")
        norm = Normalizer(**state["normalizer"])
        a, b = file["prefix"], file["target"]
        refitted = Normalizer.fit(a[training], b[training], data["enrichment"][training])
        if refitted != norm or tuple(state["model_seeds"]) != tuple(cfg["initializations"]):
            raise ValueError("Warm start does not match training-only normalization or initialization IDs.")
        make = lambda indices: (tensor(norm.position_energy(a[indices])), tensor(norm.position_energy(b[indices])),
                                 tensor(norm.condition(data["enrichment"][indices])))
        training_data, validation_data = make(training), make(valid)
    return training_data, validation_data, state


def main():
    torch.set_num_threads(2)
    spec = json.loads(PROTOCOL.read_text())
    cfg, arms = spec["fit"], spec["arms"]
    training, (vx, vy, vc), normalizer = prepare(cfg)
    if spec["holdout_draws_per_seed"] != 16 or cfg["validation_draws_per_seed"] != 16:
        raise ValueError("Protocol draws must agree with the shared inference routine.")
    RESULTS.mkdir(exist_ok=True)
    if (RESULTS / "model_lock.json").exists():
        raise ValueError("This experiment already has a model lock.")
    (RESULTS / "checkpoints").mkdir(exist_ok=True)

    history = []
    for variant, arm in arms.items():
        for seed in cfg["initializations"]:
            history.extend(train_arm(variant, arm, cfg, seed, training))
            save_csv(RESULTS / "training_diagnostics.csv", history)

    scores = []
    locked = {}
    for variant, arm in arms.items():
        start = cfg["critic_warmup_epochs"] + 1 if arm["coefficient"] else 0
        best = None
        for epoch in range(start, cfg["epochs"] + 1):
            paths = [checkpoint_path(variant, seed, epoch) for seed in cfg["initializations"]]
            forecasts = forecast([init_generator(path) for path in paths], vx, vc)
            metrics = validation_check(forecasts, vy.numpy())
            scores.append({"variant": variant, "epoch": epoch, **metrics})
            if best is None or metrics["joint_energy_score"] < best[0]:
                best = (metrics["joint_energy_score"], epoch, paths, forecasts, metrics)
        _, epoch, paths, validation_forecasts, metrics = best
        scales = calibration_scales(validation_forecasts, vy.numpy())
        locked[variant] = {
            "epoch": epoch, "validation": metrics, "calibration_scales": scales,
            "calibrated_validation": validation_check(bounds_and_scale(validation_forecasts, scales), vy.numpy()),
            "checkpoints": {path.name: digest(path) for path in paths},
        }
        print(f"Locked {variant} at epoch {epoch}, validation ES {metrics['joint_energy_score']:.5f}", flush=True)
    save_csv(RESULTS / "validation_selection.csv", scores)

    archived = {}
    for name in ("lstm_control", "lstm_gan"):
        paths = [ARCHIVE / f"{name}_{seed}.pt" for seed in cfg["initializations"]]
        samples = forecast([init_generator(p) for p in paths], vx, vc)
        archived[name] = {"validation": validation_check(samples, vy.numpy()), "checkpoint_sha256": {p.name: digest(p) for p in paths}}

    gan = min((variant for variant, arm in arms.items() if arm["coefficient"] > 0),
              key=lambda v: locked[v]["validation"]["joint_energy_score"])
    lock = {
        "selected_gan": gan, "baseline": "control",
        "training_windows_sha256": digest(WINDOWS),
        "frozen_sources_sha256": {str(p.relative_to(PROJECT)): digest(p) for p in (
            PROTOCOL, HERE / "cases.csv", HERE / "fit.py", HERE / "score_fresh.py",
            PROJECT / "trajectory_models.py", PROJECT / "train_trajectory.py"
        )}, "initializations": cfg["initializations"],
        "train_windows": len(training[0]), "validation_windows": len(vx),
        "normalizer": normalizer["normalizer"], "arms": locked, "archived": archived,
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
    }
    write_json(RESULTS / "model_lock.json", lock)
    print(f"Validation selected {gan}. Fresh data have not been read.", flush=True)


if __name__ == "__main__":
    main()
