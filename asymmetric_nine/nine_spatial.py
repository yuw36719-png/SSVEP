"""Spatial covariance and spectral features for the nine-electrode montage."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.signal.windows import tukey

from .transfer import FREQUENCIES


N_CHANNELS = 9
N_TIMES = 125
ROWS, COLUMNS = np.divmod(np.arange(40), 8)
HARMONICS = np.arange(1, 7)
BASIS = np.exp(-2j*np.pi*FREQUENCIES[:,None,None]*HARMONICS[None,:,None]
               *np.arange(N_TIMES)[None,None,:]/250)
BASIS = np.asarray(BASIS*tukey(N_TIMES, .35)/N_TIMES, np.complex64)
TRI = np.triu_indices(N_CHANNELS, 1)


def center_epochs(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3 or x.shape[1:] != (N_TIMES, N_CHANNELS) or not np.isfinite(x).all():
        raise ValueError("Expected a finite 0.5 s window [trial,125,9]")
    return x - x.mean(axis=1, keepdims=True)


def spatial_map(x):
    flat = x.reshape(-1, N_CHANNELS)
    cov = flat.astype(np.float64).T @ flat / len(flat)
    values, vectors = np.linalg.eigh(cov)
    floor = .06 * values.mean() + 1e-8
    return np.asarray((vectors * (values.clip(min=0) + floor)**-.5) @ vectors.T, np.float32)


def spectrum_features(epochs, flicker):
    z = BASIS[flicker] @ epochs
    energy = np.sqrt(np.mean(np.abs(z)**2, axis=-1, keepdims=True))
    # A floor limits influence of harmonics with no appreciable response.
    norm = z / np.maximum(.045, energy)
    a, b = TRI
    cross = norm[..., a] * norm[..., b].conj()
    features = np.concatenate((np.abs(norm)**2, cross.real, cross.imag,
                               np.log1p(20*np.abs(z))), axis=-1)
    return features.reshape(len(epochs),-1)


class NineSpatialPosition:
    """Fit only to personally labelled band-1 epochs at the nine published rows."""
    def __init__(self, calibration, labels):
        x = center_epochs(calibration)
        labels = np.asarray(labels)
        if (labels.shape!=(len(x),) or labels.dtype.kind not in "iu" or not len(labels)
                or labels.min()<0 or labels.max()>=200):
            raise ValueError("Expected zero-based target labels")
        groups = np.unique(labels//5)
        order = np.argsort(labels)
        if not np.array_equal(labels[order], (5*groups[:,None]+np.arange(5)).ravel()):
            raise ValueError("Collect each of five fixations once per calibrated flicker")
        self.whitener = spatial_map(x)
        x = (x[order] @ self.whitener).reshape(len(groups),5,N_TIMES,N_CHANNELS)
        features = np.stack([spectrum_features(e,g) for e,g in zip(x,groups)])
        self.location = np.mean(features,axis=(0,1))
        self.scale = features.std(axis=(0,1))+.12
        features = self.standardize(features)
        common = features.mean(axis=1)
        target = features-common[:,None]
        kernel = (.08+np.exp(-.5*((ROWS[:,None]-ROWS[groups])/2.0)**2
                             -.5*((COLUMNS[:,None]-COLUMNS[groups])/1.8)**2))
        kernel /= kernel.sum(1,keepdims=True)
        centers = .25*target.mean(axis=0,keepdims=True)+.75*np.einsum("gf,fpd->gpd",kernel,target)
        baseline = kernel @ common
        baseline[groups] = .5*common + .5*baseline[groups]
        residual = (target-centers[groups]).reshape(len(labels), -1).astype(np.float64)
        d = residual.shape[-1]
        # Within-class scatter is rank-deficient at single-repeat budgets.
        # A diagonal target and the Woodbury identity keep the inverse small.
        diag = .65*np.mean(residual**2,axis=0)+.06
        z = residual*np.sqrt(.35/len(residual))
        m = centers.reshape(200, d)
        middle = np.eye(len(residual)) + (z/diag) @ z.T
        weights = m/diag - (((m/diag) @ z.T) @ cho_solve(cho_factor(middle), z/diag))
        self.weights = np.asarray(weights.reshape(40,5,d),np.float32)
        self.bias = np.asarray(-np.sum(self.weights*(baseline[:,None]+.5*centers),axis=-1),np.float32)

    def standardize(self, features):
        return np.clip((features-self.location)/self.scale, -4, 4)

    def scores(self, epochs):
        x = center_epochs(epochs) @ self.whitener
        scores = np.empty((len(x),40,5), np.float32)
        for g in range(40):
            feat = self.standardize(spectrum_features(x,g))
            scores[:,g] = feat @ self.weights[g].T + self.bias[g]
        scores -= scores.mean(axis=-1,keepdims=True)
        return scores.reshape(len(x),200)
