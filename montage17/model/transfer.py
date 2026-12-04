"""Transfer filters derived from the four external participants."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh


FREQUENCIES = 8.0 + np.tile(np.arange(8), 5) + .2 * np.repeat(np.arange(5), 8)
BAND_WEIGHTS = (np.arange(1, 6) ** -1.25 + .25).astype(np.float32)


def lagged(x, offsets):
    """Add delayed coordinates, extending endpoints within the provided window."""
    times = np.arange(x.shape[-2])
    return np.concatenate([x[..., np.clip(times + lag, 0, len(times)-1), :]
                           for lag in offsets], axis=-1)


def normalize_rows(x):
    flat = x.reshape(len(x), -1)
    return flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-8)


@dataclass
class DonorBand:
    features: np.ndarray
    feature_gram: np.ndarray
    average: np.ndarray

    @classmethod
    def from_means(cls, donors):
        """Input [donor,class,time,channel], each trial mean from other people."""
        donors = np.asarray(donors, dtype=np.float32)
        samples = donors.shape[2]
        donors = donors - donors.mean(axis=2, keepdims=True)
        donors /= np.maximum(np.sqrt(np.mean(donors**2, axis=(1,2,3), keepdims=True)), 1e-8)
        average = donors.mean(axis=0)
        stack = donors.transpose(1,2,0,3).reshape(200, samples, -1)
        stack = lagged(stack, (-5, -2, 0, 2, 5))
        flat = stack.reshape(-1, stack.shape[-1])
        values, axes = eigh(flat.T @ flat / len(flat))
        # Compress highly correlated source channels/lags before the local ridge fits.
        values, axes = values[-32:], axes[:, -32:]
        features = stack @ (axes / np.sqrt(values.clip(min=0) + .01 * values[-1]))
        features = np.ascontiguousarray(features)
        return cls(features, features.swapaxes(1,2) @ features / samples, average)

    def calibrate(self, observed, labels):
        """Only the labelled rows are supplied by the caller."""
        observed = observed - observed.mean(axis=1, keepdims=True)
        source = self.features[labels]
        cross = source.swapaxes(1,2) @ observed / self.features.shape[1]
        target = np.arange(200)
        distance = FREQUENCIES[target//5, None] - FREQUENCIES[labels//5]
        kernel = np.exp(-.5 * (distance/1.6)**2)
        same = target[:, None] % 5 == labels % 5
        weights = (.12 + .88 * kernel) * (.25 + .75 * same)
        weights /= weights.sum(axis=1, keepdims=True)
        weights = weights.astype(np.float32)
        d = source.shape[-1]
        gram = (weights @ self.feature_gram[labels].reshape(len(labels), -1)).reshape(200,d,d)
        xy = (weights @ cross.reshape(len(labels), -1)).reshape(200,d,-1)
        ridge = .10 * np.trace(gram,axis1=1,axis2=2)/d + 1e-6
        gram[:, np.arange(d), np.arange(d)] += ridge[:, None]
        return self.features @ np.linalg.solve(gram, xy)


@dataclass
class BandReadout:
    axes: np.ndarray
    patterns: np.ndarray
    contrasts: np.ndarray

    @classmethod
    def fit(cls, templates, observed, labels):
        """Estimate a noise metric from calibration residuals and donor predictions."""
        template = lagged(templates, (-3, 0, 3))
        residual = lagged(observed - templates[labels], (-3, 0, 3))
        def covariance(x):
            rows = x.reshape(-1, x.shape[-1]).astype(np.float64)
            return rows.T @ rows / len(rows)
        noise = covariance(residual)
        signal = covariance(template - template.mean(axis=0))
        noise += np.eye(len(noise)) * max(.035 * np.trace(noise)/len(noise), 1e-8)
        eigenvalues, axes = eigh(signal, noise)
        quality = np.maximum(eigenvalues, 1e-9)
        axes *= np.sqrt(quality/(quality+.08))
        axes = axes.astype(np.float32)
        projected = template @ axes
        residuals = projected.reshape(40,5,projected.shape[1],-1)
        residuals = (residuals-residuals.mean(axis=1,keepdims=True)).reshape(projected.shape)
        return cls(axes, normalize_rows(projected), normalize_rows(residuals))

    def scores(self, queries):
        queries = queries - queries.mean(axis=1, keepdims=True)
        test = normalize_rows(lagged(queries,(-3,0,3)) @ self.axes)
        raw = test @ self.patterns.T
        position = test @ self.contrasts.T
        return raw * np.abs(raw), position


class TransferDecoder:
    """A fold-specific model. Query scoring is independent of labels and batch order."""
    def __init__(self, donor_bands, calibration, labels):
        labels = np.asarray(labels)
        if (labels.ndim != 1 or labels.dtype.kind not in "iu" or not len(labels)
                or labels.min()<0 or labels.max()>=200 or len(np.unique(labels))!=len(labels)):
            raise ValueError("Expected distinct zero-based calibration target IDs")
        if len(donor_bands)!=5 or len(calibration)!=5:
            raise ValueError("Expected five band-specific templates and five calibration arrays")
        self.readouts = []
        self.donors = donor_bands
        for donor, observed in zip(donor_bands,calibration):
            # Identical channel/time samples can arrive strided or contiguous.
            # Use a common BLAS layout before float32 reductions and near ties.
            observed = np.ascontiguousarray(observed, dtype=np.float32)
            if observed.shape!=(len(labels),*donor.average.shape[1:]) or not np.isfinite(observed).all():
                raise ValueError("Invalid calibration epochs")
            observed = observed-observed.mean(axis=1,keepdims=True)
            templates = donor.calibrate(observed, labels)
            self.readouts.append(BandReadout.fit(templates, observed, labels))

    def scores(self, queries):
        if len(queries)!=5:
            raise ValueError("Expected five bands")
        n = len(queries[0])
        fitted = np.zeros((n,200), np.float32)
        position = np.zeros_like(fitted)
        prior = np.zeros_like(fitted)
        for w, band, donor, raw in zip(BAND_WEIGHTS,self.readouts,self.donors,queries):
            raw = np.ascontiguousarray(raw, dtype=np.float32)
            if raw.shape!=(n,*donor.average.shape[1:]) or not np.isfinite(raw).all():
                raise ValueError("Invalid query epochs")
            a,b = band.scores(raw)
            fitted += w*a
            position += w*b
            r = normalize_rows(raw-raw.mean(axis=1,keepdims=True)) @ normalize_rows(donor.average).T
            prior += w*r*np.abs(r)
        return fitted, position, prior
