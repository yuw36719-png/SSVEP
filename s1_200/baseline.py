"""Single-subject port of the authors' fixed-window 200-target FB-TDCA.

MATLAB equivalents: TDCA_Classification.m and its TDCA_function directory.
Indices accepted by load_offline are one-based. Block indices in this module
are zero-based. No random estimation, pooling of test trials or score tuning.
"""
from pathlib import Path

import h5py
import numpy as np
from scipy import io, linalg, signal


FS = 250
LATENCY = 35
LAGS = 5
BAND_LOW = (6, 14, 22, 30, 38)
CHANNEL9 = (22, 28, 29, 30, 32, 33, 34, 60, 64)
FREQUENCIES = np.repeat([8 + c + .2 * r for r in range(5) for c in range(8)], 5)


def _indices(values, size, minimum=0):
    a = np.asarray(values)
    if (a.ndim != 1 or a.size == 0 or a.dtype.kind not in "iu"
            or np.any(a < minimum) or np.any(a >= minimum + size)
            or len(np.unique(a)) != len(a)):
        raise ValueError("Expected unique in-range integer indices")
    return a.astype(int)


def load_offline(path, channels_one_based):
    """Read the author's sole offline variable into [class,block,channel,time]."""
    path = str(Path(path))
    channels = _indices(channels_one_based, 66, minimum=1) - 1
    if h5py.is_hdf5(path):
        # v7.3 reverses all four MATLAB axes. Sorting here preserves any
        # caller-specified order once the HDF5 fancy indexing has completed.
        order = np.argsort(channels)
        with h5py.File(path, "r") as handle:
            arr = handle["data250Hz"]
            if arr.shape != (18, 200, 185, 66) or arr.dtype != np.float32:
                raise ValueError("Unexpected HDF5 shape/dtype for offline EEG")
            data = arr[:, :, :, channels[order]].transpose(1, 0, 3, 2)
            data = data[:, :, np.argsort(order), :]
    else:
        arr = io.loadmat(path, variable_names=["data250Hz"])["data250Hz"]
        if arr.shape != (66, 185, 200, 18) or arr.dtype != np.float32:
            raise ValueError("Unexpected MATLAB shape/dtype for offline EEG")
        data = arr[channels].transpose(2, 3, 0, 1)
    if not np.isfinite(data).all():
        raise ValueError("Release contains nonfinite EEG")
    return np.ascontiguousarray(data)


def prepare_bands(raw):
    """Match bp40_FB2.m: independent zero-phase filtering of full 185-point trials."""
    if raw.ndim != 4 or raw.shape[:2] != (200, 18) or raw.shape[-1] != 185:
        raise ValueError("Expected [200,18,channels,185] offline epochs")
    out = []
    for lo in BAND_LOW:
        wp = np.array([lo, 90]) / (FS / 2.)
        ws = np.array([lo - 2, 100]) / (FS / 2.)
        n, wn = signal.cheb1ord(wp, ws, 3, 40)
        b, a = signal.cheby1(n, .5, wn, btype="bandpass")
        band = np.empty(raw.shape, dtype=np.float64)
        # MATLAB filtfilt(B,A,x) uses an odd reflection of 3 * filter order.
        edge = 3 * (max(len(a), len(b)) - 1)
        for start in range(0, len(raw), 5):
            rows = slice(start, start + 5)
            band[rows] = signal.filtfilt(b, a, raw[rows].astype(np.float64),
                                         axis=-1, padtype="odd", padlen=edge)
        if not np.isfinite(band).all():
            raise ValueError("Nonfinite output of the original filter bank")
        out.append(band)
    return out


def _bases(samples):
    t = np.arange(1, samples + 1) / float(FS)
    freq = FREQUENCIES[::5]
    angles = 2 * np.pi * freq[:, None, None] * t[None, :, None] * np.arange(1, 6)
    z = np.empty((len(freq), samples, 10))
    z[:, :, ::2], z[:, :, 1::2] = np.sin(angles), np.cos(angles)
    z -= z.mean(axis=1, keepdims=True)
    return np.stack([np.linalg.qr(ref, mode="reduced")[0] for ref in z])


def _embedded(x, samples, training):
    """Append lag-major EEG coordinates as in MATLAB cat(1,...)."""
    base = x[..., LATENCY:LATENCY + samples + (LAGS - 1 if training else 0)]
    if not training:
        base = np.pad(base, [(0, 0)] * (base.ndim - 1) + [(0, LAGS - 1)], "constant")
    return np.concatenate([base[..., lag:lag + samples] for lag in range(LAGS)], axis=-2)


def _scatter(x):
    """Sum channel-by-channel scatter over all leading trials, in BLAS."""
    d = x.shape[-2]
    return (x @ x.swapaxes(-1, -2)).reshape(-1, d, d).sum(axis=0)


def _fit_band(band, training, samples, bases):
    # Per flicker, five classes have one identical reference projection.
    c = band.shape[2]
    d = LAGS * c
    means = np.empty((200, d, samples))
    sw = np.zeros((d, d))
    sb = np.zeros_like(sw)
    grand_sum = np.zeros((d, 2 * samples))
    for g, q in enumerate(bases):
        labels = slice(5 * g, 5 * g + 5)
        x = _embedded(band[labels][:, training], samples, True)
        means[labels] = x.mean(axis=1)
        xp = np.concatenate((x, (x @ q) @ q.T), axis=-1)
        xp -= xp.mean(axis=-1, keepdims=True)
        class_mean = xp.mean(axis=1)
        sw += _scatter(xp - class_mean[:, None])
        sb += _scatter(class_mean)
        grand_sum += class_mean.sum(axis=0)
    sw /= len(training) * 200
    grand = grand_sum / 200
    sb = sb / 200 - grand @ grand.T
    # MATLAB eig(Sw\Sb) returns Euclidean unit eigenvectors. No ridge.
    vals, vec = linalg.eig(linalg.solve(sw, sb))
    chosen = vec[:, np.argsort(vals.real)[::-1][:c]]
    if np.max(np.abs(chosen.imag)) > 1e-8:
        raise ArithmeticError("Complex selected TDCA eigenvectors")
    vec = np.ascontiguousarray(chosen.real)
    # Store uncentred means for scoring; temporal centring was only for scatter.
    templates = vec.T @ means
    template_with_projection = np.empty_like(templates)
    template_norm2 = np.empty(200)
    for g, q in enumerate(bases):
        labels = slice(5 * g, 5 * g + 5)
        m = templates[labels]
        mq = m @ q
        template_with_projection[labels] = m + mq @ q.T
        template_norm2[labels] = np.sum(m ** 2, axis=(1, 2)) + np.sum(mq ** 2, axis=(1, 2))
    return vec, template_with_projection.reshape(200, -1), template_norm2


def _query_band(epochs, samples, bases, model):
    vec, template, template_norm2 = model
    x = vec.T @ _embedded(epochs, samples, False)
    # P_g^2=P_g. Inner product of [x, x P_g] and [m, m P_g] equals
    # inner product of x and m + m P_g. Norm of x P_g equals norm of x Q_g.
    numer = x.reshape(len(x), -1) @ template.T
    q_all = np.concatenate(list(bases), axis=1)
    projected = (x @ q_all).reshape(len(x), x.shape[1], 40, 10)
    query_norm2 = (np.sum(x ** 2, axis=(1, 2))[:, None]
                   + np.sum(projected ** 2, axis=(1, 3)))
    denom = np.sqrt(np.repeat(query_norm2, 5, axis=1) * template_norm2[None, :])
    if np.any(denom <= 0) or not np.isfinite(denom).all():
        raise ArithmeticError("Undefined cosine for a TDCA candidate")
    return numer / denom


def tdca_scores(bands, train_blocks, test_blocks, samples):
    """Return scores [test block,record in block,200] in the requested block order."""
    tr = _indices(train_blocks, 18)
    te = _indices(test_blocks, 18)
    if len(tr) < 2 or np.intersect1d(tr, te).size:
        raise ValueError("Unregularized TDCA needs at least two disjoint training blocks")
    if samples not in (25, 50, 75, 100, 125):
        raise ValueError("Window must be on the fixed-window grid 100-500 ms")
    if len(bands) != 5 or any(b.shape != bands[0].shape for b in bands):
        raise ValueError("Expected all five matched author filter bands")
    if bands[0].shape[:2] != (200, 18) or bands[0].shape[-1] != 185:
        raise ValueError("Expected uncropped full trials")
    bases = _bases(samples)
    score = np.zeros((len(te), 200, 200))
    for i, band in enumerate(bands):
        model = _fit_band(band, tr, samples, bases)
        w = (i + 1.) ** (-1.25) + .25
        for b, block in enumerate(te):
            r = _query_band(band[:, block], samples, bases, model)
            score[b] += w * r * np.abs(r)
    return score

