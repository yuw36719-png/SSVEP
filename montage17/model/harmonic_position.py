"""Estimate within-region position from harmonic features."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .transfer import FREQUENCIES


ROW, COL = np.divmod(np.arange(40), 8)


def harmonic_features(queries, flicker):
    """Each unlabeled query gets features under one candidate flicker hypothesis."""
    x = queries - queries.mean(1,keepdims=True)
    # Local phase convention follows the known display coding and a fixed scan term.
    samples = x.shape[1]
    t = np.arange(samples)/250 + .01
    phase = (5*COL[flicker]+ROW[flicker])*.35*np.pi
    phase -= 2*np.pi*FREQUENCIES[flicker]*(ROW[flicker]-2)/4*.008
    angle = (2*np.pi*FREQUENCIES[flicker]*t+phase)[:,None]*np.arange(1,6)
    basis = np.exp(-1j*angle).T
    basis = (basis*np.hanning(samples)).astype(np.complex64) / (samples/2)
    coeff = basis @ x
    amplitude = np.abs(coeff)
    rms = np.sqrt((x*x).mean(axis=(1,2))).clip(min=1e-6)
    coeff /= rms[:,None,None]
    amplitude /= rms[:,None,None]
    c = x.shape[-1]
    ref = coeff.mean(axis=-1, keepdims=True)
    relative = coeff * ref.conj() / np.maximum(np.abs(ref), .03)
    values = [coeff.real, coeff.imag, amplitude, relative.real, relative.imag]
    if c>1:
        gradient = coeff-coeff.mean(axis=-1, keepdims=True)
        values.append(np.abs(gradient))
    return np.concatenate(values,axis=-1).reshape(len(queries),-1)


class ConditionalPosition:
    def __init__(self, x, labels):
        labels = np.asarray(labels)
        if len(x)!=len(labels) or set(labels%5)!=set(range(5)):
            raise ValueError("Calibration must label all five position types")
        flicker, pos = np.divmod(labels,5)
        rows = np.concatenate([harmonic_features(x[flicker==g],g) for g in np.unique(flicker)])
        idx = np.argsort(flicker,kind="stable")
        flicker,pos=flicker[idx],pos[idx]
        scale = np.maximum(rows.std(axis=0),.025)
        self.scale=scale
        rows=rows/scale
        # Remove the flicker mean while learning position differences. Shrink
        # estimates for individual frequencies towards the corresponding position.
        centered = rows.copy()
        for g in np.unique(flicker):
            centered[flicker==g] -= rows[flicker==g].mean(axis=0)
        group_weight = .12+.88*np.exp(-.5*((FREQUENCIES[:,None]-FREQUENCIES[flicker])/1.8)**2)
        means = []
        for p in range(5):
            w=group_weight[:,pos==p]
            means.append(w @ centered[pos==p]/w.sum(1,keepdims=True))
        centers = np.stack(means,axis=1)
        residual = centered-centers[flicker,pos]
        cov = residual.T @ residual / len(rows)
        cov += np.diag(.45*cov.diagonal()+.10)
        self.weights = cho_solve(cho_factor(cov),centers.reshape(200,-1).T).T.reshape(centers.shape)
        # Baseline depends on flicker-specific response/topography and cancels
        # common class differences before comparing the five fixation positions.
        common = group_weight @ rows / group_weight.sum(1, keepdims=True)
        self.bias = -(self.weights*(common[:,None,:]+.5*centers)).sum(-1)
        self.weights=self.weights.astype(np.float32)
        self.bias=self.bias.astype(np.float32)

    def scores(self,x):
        score=np.empty((len(x),40,5),np.float32)
        for g in range(40):
            v=harmonic_features(x,g)/self.scale
            score[:,g]=v @ self.weights[g].T+self.bias[g]
        return (score-score.mean(axis=2,keepdims=True)).reshape(len(x),200)
