"""Repeated target templates, with an unbiased noise estimate for R labelled blocks."""
import numpy as np
from scipy.linalg import eigh

from .donor_time import ALL_TARGETS, BAND_WEIGHTS, delayed, grouped_center, row_norm
from .personal import make_field


def cross_product(x):
    flat = np.asarray(x, dtype=np.float64).reshape(-1, x.shape[-1])
    return (flat.T @ flat) / len(flat)


def axes_from_repeats(epochs, mean):
    """Unbiased trial residual covariance pooled over the 200 targets and all decision samples."""
    repeats = len(epochs)
    dimensions = delayed(mean[:1]).shape[-1]
    noise = np.zeros((dimensions, dimensions), dtype=np.float64)
    for epoch in epochs:
        noise += cross_product(delayed(epoch - mean))
    noise /= repeats - 1
    averaged = delayed(mean)
    position = grouped_center(averaged.reshape(40, 5, mean.shape[1], dimensions))
    signal = cross_product(averaged) - noise / repeats
    within = cross_product(position) - (1. - 1./5) * noise / repeats
    signal += 2 * within
    noise += max(.03 * np.trace(noise) / dimensions, 1e-8) * np.eye(dimensions)
    values, axes = eigh(signal, noise)
    strength = np.maximum(values, 0)
    shrink = .12 + .88 * strength / (strength + .15)
    return np.ascontiguousarray((axes * np.sqrt(shrink)).astype(np.float32))


class MultiRepeatBand:
    """Use all repeats for the target mean, noise covariance and within-region templates."""
    def __init__(self, epochs, donor):
        centered = epochs - epochs.mean(axis=-2, keepdims=True)
        mean = np.mean(centered, axis=0)
        self.axes = axes_from_repeats(centered, mean)
        samples = mean.shape[-2]
        raw = mean.reshape(40, 5, samples, mean.shape[-1])
        shared, external = donor.adapt(raw)
        harmonic, transient = make_field(raw.reshape(200, samples, mean.shape[-1]), ALL_TARGETS, 1., 2)
        field = harmonic + .45 * transient
        personal = grouped_center(field)
        base = .55 * personal + .45 * external
        residual = grouped_center(raw) - base
        matched = donor.time_transform[:, None] @ residual
        observed = base + .60 * matched + .12 * (residual - matched)
        common = .4 * shared + .45 * field.mean(axis=1) + .15 * raw.mean(axis=1)
        self.mean = np.ascontiguousarray((delayed(common) @ self.axes).reshape(40, -1))
        self.mean_power = row_norm(self.mean) ** 2
        self.variants = []
        for variant in (external, personal, observed, .25 * external + .20 * personal + .55 * observed):
            diff = delayed(variant.reshape(200, samples, mean.shape[-1])) @ self.axes
            d = np.ascontiguousarray(diff.reshape(40, 5, -1))
            bias = (d * (self.mean[:, None, :] + .5 * d)).sum(axis=-1)
            self.variants.append((d.reshape(200, -1), bias))


    def score(self,x):
        x = x - x.mean(axis=-2,keepdims=True)
        flat = np.ascontiguousarray((delayed(x) @ self.axes).reshape(len(x),-1))
        divisor = row_norm(flat)[:,None] * np.sqrt(self.mean_power)
        common = flat @ self.mean.T
        corr = common / divisor
        gain = np.maximum(common/self.mean_power, 0)
        scores = [np.broadcast_to(corr[:,:,None],(len(flat),40,5)).reshape(len(flat),200)]
        for d,bias in self.variants:
            dist = (flat @ d.T).reshape(len(flat),40,5) - gain[:,:,None]*bias
            scores.append((dist/divisor[:,:,None]).reshape(len(flat),200))
        return np.stack(scores)
