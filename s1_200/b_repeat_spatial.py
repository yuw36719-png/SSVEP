"""Repeat-sensitive spatial filtering for B with two complete 200-target calibration blocks."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

if __package__:
    from . import migration
else:
    import migration


N = 125
CHANNELS = 9
TARGETS = np.arange(200)
FREQUENCIES = migration.BLOCK_FREQ
GROUPS = tuple(np.array_split(np.argsort(FREQUENCIES), 4))


def patches(epochs):
    """Use three lagged sensor vectors from the existing B response window."""
    x = np.concatenate([epochs[..., 35-j:35-j+N].swapaxes(-2,-1) for j in (0,2,5)],axis=-1)
    return np.asarray(x - x.mean(axis=-2,keepdims=True), np.float32)


def unit_rows(matrix):
    return matrix / np.maximum(np.linalg.norm(matrix,axis=-1,keepdims=True),1e-8)


def grams(x, y):
    return (x.swapaxes(-2,-1) @ y) / x.shape[-2]


def pair_metric(noise, repeated, position, band_center):
    """Whiten by repeat differences, emphasize reproducible same-flicker differences."""
    weight = .18 + np.exp(-.5*((migration.FREQ-band_center)/1.4)**2)
    weight /= weight.sum()
    n, total, contrast = [np.einsum("k,kij->ij",weight,a).astype(np.float64)
                          for a in (noise,repeated,position)]
    n = .9*n + .1*np.diag(np.diag(n))
    n += max(.018*np.trace(n)/len(n),1e-12)*np.eye(len(n))
    contrast_scale = np.trace(total) / max(np.trace(contrast),.03*np.trace(total),1e-9)
    signal = total + min(contrast_scale,22.)*contrast
    value,w = eigh((signal+signal.T)*.5,n)
    quality = np.maximum(value,0)
    gain = .05 + .95*quality/(quality+.09)
    return np.asarray(w * np.sqrt(gain), np.float32)


@dataclass
class Region:
    groups: np.ndarray
    axes: np.ndarray
    common: np.ndarray
    patterns: np.ndarray
    contrast: np.ndarray


class RepeatBand:
    def __init__(self, cal, projector, phase_basis):
        obs = patches(cal)
        mean = obs.mean(0)
        delta = obs[0]-obs[1]
        noise = grams(delta,delta)*.5
        total = grams(obs[0],obs[1])
        by_position = obs.reshape(2,40,5,N,-1)
        centered = (by_position-by_position.mean(axis=2,keepdims=True)).reshape(obs.shape)
        position = grams(centered[0],centered[1])
        field = projector(mean).astype(np.float32)
        error = mean-field
        periodic = phase_basis @ (phase_basis.swapaxes(-2,-1) @ error)
        mu = field + .32*periodic + .09*(error-periodic)
        self.regions = []
        for groups in GROUPS:
            ids = (5*groups[:,None] + np.arange(5)).ravel()
            w = pair_metric(noise,total,position,FREQUENCIES[groups].mean())
            v = (mu[ids] @ w).reshape(len(groups),5,-1)
            common = v.mean(1)
            c = v-common[:,None]
            common_unit = unit_rows(common)
            # Project away the main regional waveform to retain shape information
            # after an arbitrary trial-specific change in the shared response gain.
            orthogonal = c - (c*common_unit[:,None]).sum(-1,keepdims=True)*common_unit[:,None]
            # Retain part of the amplitude difference between position templates.
            direction = unit_rows(.85*orthogonal + .15*c)
            self.regions.append(Region(groups,w,common_unit,unit_rows(v),direction))

    def scores(self, eeg):
        x = patches(eeg)
        area = np.empty((len(x),40),np.float32)
        position = np.empty((len(x),40,5),np.float32)
        for reg in self.regions:
            q = unit_rows((x @ reg.axes).reshape(len(x),-1))
            area[:,reg.groups] = q @ reg.common.T
            full = (q @ reg.patterns.reshape(-1,q.shape[1]).T).reshape(len(q),-1,5)
            direct = (q @ reg.contrast.reshape(-1,q.shape[1]).T).reshape(full.shape)
            pos = direct + 2.5*(full-full.mean(-1,keepdims=True))
            position[:,reg.groups] = pos - pos.mean(-1,keepdims=True)
        return area,position


class RepeatSpatial:
    """Fit a personal linear decoder from two nine-channel repetitions of every target."""
    def __init__(self, raw, bank):
        raw,bank=np.asarray(raw),np.asarray(bank)
        if raw.shape!=(2,200,CHANNELS,185) or bank.shape!=(5,*raw.shape):
            raise ValueError("Need two complete calibration blocks on the repository's original nine channels")
        if not np.isfinite(raw).all() or not np.isfinite(bank).all():
            raise ValueError("Calibration contains nonfinite samples")
        scan=migration.CFG.scan_ms
        field=migration.operator(N,scan,"adapted")
        phase=np.repeat(migration.effective_phase(scan),5)
        basis=np.linalg.qr(migration.oscillators(migration.FREQ,phase,
                           migration.OscillatorConfig(harmonics=migration.CFG.harmonics),N))[0]
        self.bands=[RepeatBand(v,field,basis.astype(np.float32)) for v in bank]

    def scores(self, raw, bank):
        raw,bank=np.asarray(raw),np.asarray(bank)
        if raw.ndim!=3 or raw.shape[1:]!=(CHANNELS,185) or bank.shape!=(5,*raw.shape):
            raise ValueError("Expect independent nine-channel queries and their five filter bands")
        if not np.isfinite(raw).all() or not np.isfinite(bank).all():
            raise ValueError("Query contains nonfinite samples")
        group=np.zeros((len(raw),40),np.float32)
        location=np.zeros((len(raw),40,5),np.float32)
        for b,(m,x) in enumerate(zip(self.bands,bank)):
            a,p=m.scores(x)
            w=(b+1)**-1.45+.22
            group+=w*a*np.abs(a)
            location+=w*p*np.maximum(np.abs(a),.1)[:,:,None]
        return (group[:,:,None]+.5*location).reshape(len(raw),200)

