"""Harmonic response fields estimated from the target participant."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import solve_triangular


ROW, COL = np.divmod(np.arange(40), 8)
FREQ = 8 + COL + .2 * ROW
PHASE = (5 * COL + ROW) * .35 * np.pi
WEIGHTS = (1.25, .5, 1/9 + .25)


@lru_cache(maxsize=2)
def basis(samples):
    time = np.arange(samples) / 250 + .01
    phase = PHASE - 2 * np.pi * FREQ * ((ROW - 2) / 4.) * .008
    angles = (2 * np.pi * FREQ[:, None] * time + phase[:, None])[:, :, None] * np.arange(1, 7)
    tones = np.concatenate([np.cos(angles), np.sin(angles)], axis=2)
    envelope = np.linspace(-1., 1., samples)
    design = np.concatenate((tones, tones * envelope[None, :, None]), axis=2)
    gram = design.transpose(0, 2, 1) @ design
    inverse = np.linalg.solve(gram + 1.5 * np.eye(24), design.transpose(0, 2, 1))
    return design.astype(np.float32), inverse.astype(np.float32)


def make_field(epochs, labels, width, steps):
    design, inverse = basis(epochs.shape[1])
    position = labels % 5
    group = labels // 5
    means = np.stack([epochs[position == p].mean(0) for p in range(5)])
    keep = [np.flatnonzero(position == p) for p in range(5)]
    kernels = []
    for rows in keep:
        distance = (FREQ[:, None] - FREQ[group[rows]]) / width
        kernel = np.exp(-.5 * distance ** 2)
        kernels.append((kernel / kernel.sum(axis=1, keepdims=True)).astype(np.float32))
    for step in range(steps):
        residual = epochs - means[position]
        coefficients = inverse[group] @ residual
        fields = []
        for rows, kernel in zip(keep, kernels):
            smoothed = kernel @ coefficients[rows].reshape(len(rows), -1)
            fields.append(design @ smoothed.reshape(40, 24, -1))
        harmonic = np.stack(fields, axis=1)
        if steps > 1:
            nonperiodic = epochs - harmonic[group, position]
            means = np.stack([nonperiodic[rows].mean(0) for rows in keep])
    return harmonic, means


def noise_map(residual):
    values = residual.reshape(-1, residual.shape[-1])
    centered = values - values.mean(0)
    scale = np.maximum(np.sqrt(np.mean(centered ** 2, axis=0)), 1e-5)
    z = centered / scale
    cov = z.T @ z / len(z)
    reg = .96 * cov + .04 * np.eye(len(cov))
    cholesky = np.linalg.cholesky(reg)
    rotation = solve_triangular(cholesky, np.eye(len(cov)), lower=True).T
    return (rotation / scale[:, None]).astype(np.float32)


def normalize_rows(raw):
    flat = np.ascontiguousarray(raw).reshape(len(raw), -1)
    return flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-8)


@dataclass
class BandReader:
    metric: np.ndarray
    patterns: np.ndarray

    @classmethod
    def train(cls, x, labels, optimized):
        width, steps = (1.5, 3) if optimized else (1.15, 1)
        harmonic, transient = make_field(x, labels, width, steps)
        field = harmonic + (.25 if optimized else 1.) * transient
        group, position = np.divmod(labels, 5)
        if optimized:
            # Repeated labelled observations, when supplied, contribute in their mean.
            observed, inverse = np.unique(labels, return_inverse=True)
            means = np.zeros((len(observed),) + x.shape[1:], dtype=np.float32)
            np.add.at(means, inverse, x)
            means /= np.bincount(inverse)[:, None, None]
            own = field[observed // 5, observed % 5]
            field[observed // 5, observed % 5] = own + .05 * (means - own)
        metric = noise_map(x - field[group, position])
        patterns = normalize_rows((field @ metric).reshape(200, *x.shape[1:]))
        return cls(metric, patterns)

    def scores(self, queries):
        return normalize_rows(queries @ self.metric) @ self.patterns.T


@dataclass
class Personal:
    readers: list
    samples: int

    def scores(self, queries):
        x = np.asarray(queries, dtype=np.float32)
        if (x.ndim != 4 or x.shape[0] != 3 or x.shape[2:] != (self.samples, len(self.readers[0].metric))
                or not np.isfinite(x).all()):
            raise ValueError('Provide finite queries [3 bands,trial,time,channel]')
        scores = np.zeros((x.shape[1], 200), dtype=np.float32)
        for weight, reader, band in zip(WEIGHTS, self.readers, x):
            corr = reader.scores(band)
            scores += weight * corr * np.abs(corr)
        return scores


def fit(epochs, labels, optimized=True):
    """Fit with arrays [3 bands, labelled trials, time points, channels]."""
    x = np.asarray(epochs, dtype=np.float32)
    y = np.asarray(labels)
    if (x.ndim != 4 or x.shape[0] != 3 or x.shape[2] not in (50, 125) or x.shape[-1] < 1
            or y.shape != (x.shape[1],) or y.dtype.kind not in 'iu' or np.any(y < 0) or np.any(y >= 200)
            or len(np.unique(y % 5)) != 5 or not np.isfinite(x).all()):
        raise ValueError('Expected finite marked calibration trials covering all five positions')
    return Personal([BandReader.train(band, y, optimized) for band in x], x.shape[2])
