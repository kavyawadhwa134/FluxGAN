"""Prefix-conditioned distributions for short neutron-transport continuations."""
from dataclasses import dataclass

import numpy as np
from torch import nn
import torch

from prepare_tracks import BOUNDS_CM, HORIZON

LATENT = 6
HIDDEN = 32


@dataclass
class Normalizer:
    energy_center: float
    energy_scale: float
    enrichment_center: float
    enrichment_scale: float

    @classmethod
    def fit(cls, prefix, target, enrichment):
        energy = np.concatenate([prefix[..., 3].ravel(), target[..., 3].ravel()])
        if energy.std() <= 0 or enrichment.std() <= 0:
            raise ValueError("Training energy and enrichment must both vary.")
        return cls(float(energy.mean()), float(energy.std()), float(enrichment.mean()), float(enrichment.std()))

    def position_energy(self, values):
        result = values.astype(np.float32, copy=True)
        result[..., :3] /= BOUNDS_CM
        result[..., 3] = (result[..., 3] - self.energy_center) / self.energy_scale
        return result

    def inverse(self, values):
        result = values.astype(np.float32, copy=True)
        result[..., :3] *= BOUNDS_CM
        result[..., 3] *= self.energy_scale
        result[..., 3] += self.energy_center
        return result

    def condition(self, values):
        return ((values - self.enrichment_center) / self.enrichment_scale).astype(np.float32)[:, None]


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.LSTM(8, HIDDEN, batch_first=True)
        self.decoder = nn.LSTM(8 + LATENT + 1, HIDDEN, batch_first=True)
        self.project = nn.Linear(HIDDEN, 4)

    def forward(self, prefix, enrichment, noise):
        batch = len(prefix)
        condition = enrichment[:, None, :].expand(-1, prefix.shape[1], -1)
        _, encoded = self.encoder(torch.cat([prefix, condition], dim=-1))
        last = prefix[:, -1, :]
        steps = torch.linspace(1 / HORIZON, 1, HORIZON, device=prefix.device).view(1, HORIZON, 1)
        context = torch.cat([last, enrichment, noise], dim=-1)[:, None, :].expand(-1, HORIZON, -1)
        decoded, _ = self.decoder(torch.cat([context, steps.expand(batch, -1, -1)], dim=-1), encoded)
        predicted = self.project(decoded)
        base = torch.atanh(last[:, None, :3].clamp(-0.97, 0.97))
        positions = torch.tanh(predicted[..., :3] + base)
        log_energy = predicted[..., 3:] + last[:, None, 3:4]
        return torch.cat([positions, log_energy], dim=-1)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.LSTM(6, HIDDEN, batch_first=True)
        self.logit = nn.Linear(HIDDEN, 1)

    def forward(self, prefix, enrichment, future):
        sequence = torch.cat([prefix[..., :4], future], dim=1)
        marker = torch.cat([torch.zeros_like(prefix[..., :1]), torch.ones_like(future[..., :1])], dim=1)
        cond = enrichment[:, None, :].expand(-1, sequence.shape[1], -1)
        _, (state, _) = self.encoder(torch.cat([sequence, marker, cond], dim=-1))
        return self.logit(state[-1]).squeeze(-1)


def point_norm(delta):
    return torch.linalg.vector_norm(delta.flatten(start_dim=-2), dim=-1) / np.sqrt(4 * HORIZON)


def ensemble_energy_score(draws, truth):
    """Finite-ensemble energy score in the training-normalized target units."""
    points = draws.flatten(start_dim=-2)
    target = truth.flatten(start_dim=-2)
    scale = np.sqrt(points.shape[-1])
    error = torch.linalg.vector_norm(points - target[:, None, :], dim=-1).mean(dim=1)
    spread = torch.cdist(points, points).mean(dim=(1, 2))
    return (error - 0.5 * spread) / scale


def draw_forecasts(model, prefix, enrichment, noise):
    n, d, _ = noise.shape
    return model(prefix.repeat_interleave(d, dim=0), enrichment.repeat_interleave(d, dim=0),
                 noise.flatten(0, 1)).reshape(n, d, HORIZON, 4)


class LastStateMLP(nn.Module):
    """One-state stochastic baseline with the same forecast horizon and output bounds."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8 + LATENT + 1, 64), nn.SiLU(),
                                 nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 4))

    def forward(self, prefix, enrichment, noise):
        last = prefix[:, -1, :]
        step = torch.linspace(1 / HORIZON, 1, HORIZON, device=prefix.device).view(1, HORIZON, 1)
        context = torch.cat([last, enrichment, noise], dim=-1)[:, None, :].expand(-1, HORIZON, -1)
        predicted = self.net(torch.cat([context, step.expand(len(last), -1, -1)], dim=-1))
        base = torch.atanh(last[:, None, :3].clamp(-0.97, 0.97))
        return torch.cat([torch.tanh(predicted[..., :3] + base), predicted[..., 3:] + last[:, None, 3:4]], dim=-1)
