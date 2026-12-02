"""Estimate stimulus-locked waveforms and score with a multichannel noise model."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Config:
    harmonics: int = 6
    width: float = 1.1
    latency: float = .13
    ar: int = 4
    ridge: float = .015
    local: float = .05
    envelope: int = 1
    sideband: bool = False
    phase: bool = True
    normalize: float = .65


def oscillators(f, phi, config, n=125):
    t = np.arange(n)/250 + .14 - config.latency
    ang = 2*np.pi*f[:, None]*t + (phi[:, None] if config.phase else 0)
    harmonics = np.arange(1, config.harmonics+1)
    angles = ang[:, :, None]*harmonics
    if config.sideband:
        refresh = 2*np.pi*60*t[None, :, None]
        angles = np.concatenate([angles, refresh-angles[:, :, :2], refresh+angles[:, :, :2]], axis=2)
    refs = np.concatenate([np.cos(angles), np.sin(angles)], axis=2)
    if config.envelope > 1:
        centers = np.linspace(0, n-1, config.envelope)
        basis = np.maximum(0, 1-abs(np.arange(n)[:, None]-centers)/(centers[1]-centers[0]))
        refs = (refs[:, :, None, :]*basis[None, :, :, None]).reshape(len(f), n, -1)
    return refs


def templates(train, f, phi, config, reliability=None, exclude_self=False, trial_mean=None):
    avg = train.mean(axis=0)
    mean = avg.mean(axis=0, keepdims=True) if trial_mean is None else trial_mean
    y = avg - mean
    design = oscillators(f, phi, config, y.shape[1])
    gram = design.transpose(0, 2, 1) @ design
    cross = design.transpose(0, 2, 1) @ y
    if config.width > 0:
        weight = np.exp(-.5*((f[:, None]-f)/config.width)**2)
        if reliability is not None:
            weight *= reliability[None,:]
        if exclude_self:
            np.fill_diagonal(weight,0)
        weight /= weight.sum(axis=1, keepdims=True)
        gram = np.einsum("ij,jkl->ikl", weight, gram)
        cross = np.einsum("ij,jkl->ikl", weight, cross)
    regularizer = .025 * np.trace(gram, axis1=1, axis2=2)/gram.shape[-1]
    beta = np.linalg.solve(gram+regularizer[:, None, None]*np.eye(gram.shape[-1]), cross)
    model = design @ beta
    return mean + (1-config.local)*model + config.local*y

