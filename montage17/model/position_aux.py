"""Estimate within-region position using phase-invariant features."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.signal.windows import tukey

from .transfer import FREQUENCIES
from functools import lru_cache


ROWS, COLUMNS = np.divmod(np.arange(40), 8)
@lru_cache(maxsize=2)
def basis(samples):
    angle = (-2j * np.pi / 250 * FREQUENCIES[:, None, None] * np.arange(1, 7)[None, :, None]
             * np.arange(samples)[None, None, :])
    return np.exp(angle) * tukey(samples, .3)


def magnitude_features(epochs, group):
    """Discard absolute phase after projecting each channel and spatial difference."""
    spectra = basis(epochs.shape[1])[group] @ epochs
    a, b = np.triu_indices(epochs.shape[-1], k=1)
    spatial = np.concatenate((spectra, spectra - spectra.mean(-1, keepdims=True),
                              spectra[..., a] - spectra[..., b]), axis=-1)
    return np.log1p(np.abs(spatial)).reshape(len(epochs), -1)


def epoch_array(epochs):
    x = np.asarray(epochs, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] not in (50, 125) or x.shape[2] < 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite raw decision windows [trial, time, channel]")
    return x - x.mean(axis=1, keepdims=True)


class PhaseInvariantPosition:
    def __init__(self, calibration, labels):
        x = epoch_array(calibration)
        self.channels = x.shape[-1]
        labels = np.asarray(labels)
        if (labels.shape != (len(x),) or labels.dtype.kind not in "iu" or not len(x)
                or labels.min() < 0 or labels.max() >= 200):
            raise ValueError("Expected zero-based integer target labels matching the calibration epochs")
        groups = np.unique(labels // 5)
        if not np.array_equal(np.sort(labels), (5 * groups[:, None] + np.arange(5)).ravel()):
            raise ValueError("Supply one labelled trial per position of each calibrated flicker")
        x = x[np.argsort(labels)].reshape(len(groups), 5, x.shape[1], self.channels)
        features = np.stack([magnitude_features(epochs, g) for epochs, g in zip(x, groups)])
        self.median = np.median(features, axis=(0, 1))
        self.scale = 1.4826 * np.median(np.abs(features - self.median), axis=(0, 1)) + 1e-6
        features = self.standardize(features)
        kernel = np.exp(-.5 * ((ROWS[:, None] - ROWS[groups]) / 2)**2
                        - .5 * ((COLUMNS[:, None] - COLUMNS[groups]) / 1.5)**2)
        kernel /= kernel.sum(axis=1, keepdims=True)
        group_means = features.mean(1)
        common = kernel @ group_means
        common[groups] = .7 * group_means + .3 * common[groups]
        differences = features - group_means[:, None]
        centers = .4 * differences.mean(0) + .6 * np.einsum("fi,ipd->fpd", kernel, differences)
        d = features.shape[-1]
        residual = (differences - centers[groups]).reshape(-1, d)
        # Solve the unchanged diagonal-plus-rank-n covariance through the n x n Gram.
        diagonal = .55 * np.mean(residual**2, axis=0) + .02
        z = residual * np.sqrt(.45 / len(residual))
        whitened = z / diagonal
        gram = np.eye(len(residual)) + whitened @ z.T
        rhs = centers.reshape(-1, d) / diagonal
        weights = rhs - (rhs @ z.T) @ cho_solve(cho_factor(gram), whitened)
        self.weights = weights.reshape(40, 5, d)
        self.bias = -np.sum(self.weights * (common[:, None] + .5 * centers), axis=2)

    def standardize(self, features):
        return np.clip((features - self.median) / self.scale, -5, 5)

    def scores(self, epochs):
        x = epoch_array(epochs)
        if x.shape[-1] != self.channels:
            raise ValueError("Query and calibration channels must match")
        scores = np.empty((len(x), 40, 5), dtype=np.float32)
        for g in range(40):
            features = self.standardize(magnitude_features(x, g))
            scores[:, g] = features @ self.weights[g].T + self.bias[g]
        return scores.reshape(len(x), 200)
