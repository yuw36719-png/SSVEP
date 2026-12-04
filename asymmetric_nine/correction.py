"""Within-region calibration using mutual prediction between the two labelled blocks."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .readout import NineChannelDecoder


RIDGE = .10


def correction_features(locations):
    centered = locations - locations.mean(axis=-1, keepdims=True)
    rms = np.sqrt(np.mean(centered**2, axis=-1, keepdims=True)).clip(min=.15)
    return np.concatenate((centered / rms, np.ones_like(rms)), axis=-1)


def estimate_correction(locations, labels):
    locations = np.asarray(locations, dtype=np.float64)
    labels = np.asarray(labels)
    if (locations.shape != (400, 5) or not np.isfinite(locations).all()
            or labels.shape != (400,) or labels.dtype.kind not in "iu"
            or not np.array_equal(np.bincount(labels, minlength=5), np.repeat(80, 5))):
        raise ValueError("Require cross-predicted conditional scores and labels for two blocks")
    features = correction_features(locations)
    ids = np.arange(400)

    def loss(w):
        coeff = w.reshape(6, 5)
        scores = locations + features @ coeff
        lp = scores - logsumexp(scores, axis=1, keepdims=True)
        gradient = np.exp(lp)
        gradient[ids, labels] -= 1
        return (-lp[ids, labels].mean() + .5 * RIDGE * (w @ w),
                (features.T @ gradient / len(labels)).ravel() + RIDGE * w)

    result = minimize(loss, np.zeros(30), jac=True, method="L-BFGS-B",
                      options={"maxiter": 120, "ftol": 1e-10})
    if not result.success:
        raise ValueError(result.message)
    return result.x.reshape(6, 5).astype(np.float32)


def apply_personalization(joint_logits, correction_coef, strength):
    """Retain each flicker's probability mass and adjust its five conditional odds."""
    joint = np.asarray(joint_logits)
    coeff = np.asarray(correction_coef)
    if (joint.ndim != 2 or joint.shape[1] != 200 or coeff.shape != (6,5)
            or not np.isfinite(joint).all() or not np.isfinite(coeff).all()
            or strength not in (0., .5)):
        raise ValueError("Invalid joint logits, affine correction, or development strength")
    if strength == 0:
        return joint
    grouped = joint.reshape(-1, 40, 5)
    loc = grouped + strength * (correction_features(grouped) @ coeff)
    adjusted = loc - logsumexp(loc, axis=2, keepdims=True) + logsumexp(grouped, axis=2, keepdims=True)
    return adjusted.reshape(joint.shape)


def fit_from_calibration(raw, bands, labels, donor_bands, weights):
    """Cross-predict both calibration blocks using only the marked trials and the fixed sources.

    Arrays [2,200,9,185] and [5,2,200,9,185] can have different orders in
    the two blocks. Labels [2,200] restore the true location only after scoring.
    """
    raw = np.asarray(raw)
    bands = np.asarray(bands)
    labels = np.asarray(labels)
    if (raw.shape != (2, 200, 9, 185) or bands.shape != (5, 2, 200, 9, 185)
            or labels.shape != (2, 200) or labels.dtype.kind not in "iu"
            or not np.all(np.sort(labels, axis=1) == np.arange(200))):
        raise ValueError("Require two complete labelled nine-electrode blocks")
    true_group_scores = []
    true_positions = []
    ids = np.arange(200)
    for first, second in ((0, 1), (1, 0)):
        model = NineChannelDecoder(raw[first], bands[:, first], labels[first], donor_bands, weights)
        score = model.scores(raw[second], bands[:, second]).reshape(200, 40, 5)
        true_group_scores.append(score[ids, labels[second] // 5])
        true_positions.append(labels[second] % 5)
    return estimate_correction(np.concatenate(true_group_scores), np.concatenate(true_positions))
