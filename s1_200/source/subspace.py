"""Fit periodic response and residual spatial-temporal subspaces from one calibration block."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy import signal

@dataclass(frozen=True)
class SubspaceConfig:
    harmonics: int = 5
    width: float = 1.15
    latency: float = .14
    local: float = .25
    ridge: float = .0001
    lag: int = 5
    rank: int = 8
    bands: int = 5
    projected: float = 1.
    jitter: int = 0
    phase: bool = True
    envelope: int = 1
    noise_projection: float = 1.
    weight_power: float = 1.25


@lru_cache(maxsize=8)
def filter_coeff(band):
    lo = [5,14,22,30,38,46,54,62][band]
    order, wn = signal.cheb1ord([lo,90],[lo-2,92],4,30,fs=250)
    return signal.cheby1(order,.5,wn,btype="bandpass",output="sos",fs=250)


def filtered(x, band):
    return signal.sosfiltfilt(filter_coeff(band),x,axis=-2)


def patches(x, lag):
    n = x.shape[-2]
    return np.concatenate([x[...,35-j:n-j,:] for j in range(lag+1)],axis=-1)


def ccov(x):
    flat = x.reshape(-1,x.shape[-1])
    return flat.T @ flat

