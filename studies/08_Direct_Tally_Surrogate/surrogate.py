"""Positive, uncertainty-gated Gaussian-process regression for the three fuel tallies."""

from dataclasses import dataclass

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF


@dataclass
class TallySurrogate:
    bounds: np.ndarray
    models: list
    log_center: np.ndarray
    log_scale: np.ndarray

    @classmethod
    def fit(cls, bounds, inputs, values, standard_errors):
        inputs = (inputs - bounds[:, 0]) / np.ptp(bounds, axis=1)
        log_values = np.log(values)
        center = log_values.mean(axis=0)
        scale = log_values.std(axis=0)
        models = []
        for index, log_std in enumerate(scale):
            noise = np.square(standard_errors[:, index] / values[:, index] / log_std)
            kernel = ConstantKernel(1., (0.01, 100.)) * RBF(np.full(inputs.shape[1], 0.6), (0.08, 20.))
            model = GaussianProcessRegressor(
                kernel=kernel, alpha=noise + 1e-8, n_restarts_optimizer=4, random_state=4381,
            )
            model.fit(inputs, (log_values[:, index] - center[index]) / log_std)
            models.append(model)
        return cls(bounds, models, center, scale)

    def predict_log(self, inputs):
        inputs = (np.atleast_2d(inputs) - self.bounds[:, 0]) / np.ptp(self.bounds, axis=1)
        predictions = [model.predict(inputs, return_std=True) for model in self.models]
        mean, std = (np.column_stack(values) for values in zip(*predictions))
        return mean * self.log_scale + self.log_center, np.maximum(std * self.log_scale, 1e-9)

    def decide(self, inputs, multiplier, tolerance):
        inputs = np.asarray(inputs, dtype=float)
        if inputs.shape != (len(self.bounds),) or not np.isfinite(inputs).all():
            raise ValueError("Supply three finite inputs in the order specified by the protocol.")
        if np.any(inputs < self.bounds[:, 0]) or np.any(inputs > self.bounds[:, 1]):
            return None, None, "outside_training_bounds"
        mean, std = self.predict_log(inputs)
        bound = np.expm1(multiplier * std[0]).max().item()
        if bound > tolerance:
            return None, bound, "above_tolerance"
        return np.exp(mean[0]), bound, "accepted"
