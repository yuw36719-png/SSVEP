"""Fit the selected nine-electrode decoder on two labelled blocks of 200 targets."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from .cache import ROWS, padded_prefix, verify_cache
from .correction import apply_personalization, fit_from_calibration
from .readout import NineChannelDecoder, encode, joint_scores
from .repeat_templates import RepeatTemplates, encode as encode_templates, load_donors
from .transfer import DonorBand


DONORS = (2, 3, 4, 5)


def check_epochs(raw, bands):
    raw, bands = np.asarray(raw), np.asarray(bands)
    if (raw.ndim != 3 or raw.shape[1:] != (9, 185) or not len(raw)
            or bands.shape != (5, *raw.shape)):
        raise ValueError("Supply [N,9,185] raw and [5,N,9,185] prefix-filtered bands")
    # Recreate the archived interface padding solely from the observable prefix.
    return padded_prefix(raw), padded_prefix(bands)


def calibration_indices(labels, blocks):
    """Rows indexed by repeat and label. Physical block IDs support arbitrary mixing."""
    if blocks is None:
        return np.argsort(labels, kind="stable").reshape(200, 2).T
    blocks = np.asarray(blocks)
    if blocks.shape != (400,):
        raise ValueError("Expected one physical block identifier per calibration trial")
    unique = np.unique(blocks)
    if len(unique) != 2:
        raise ValueError("Supply exactly two distinct calibration block IDs")
    order = []
    for block in unique:
        rows = np.flatnonzero(blocks == block)
        idx = rows[np.argsort(labels[rows], kind="stable")]
        if not np.array_equal(labels[idx], np.arange(200)):
            raise ValueError("Each physical calibration block must cover all 200 targets once")
        order.append(idx)
    return np.stack(order)


def source_bands(cache, subjects):
    bands=[]
    for index in range(1,6):
        means=[]
        for s in subjects:
            x=np.load(cache/f"S{s}"/f"band{index}.npy",mmap_mode="r")
            means.append(x[...,35:160].mean(axis=1).swapaxes(1,2))
        bands.append(DonorBand.from_means(means))
    return bands


@lru_cache(maxsize=1)
def donor_assets(cache):
    verify_cache(cache, DONORS)
    return source_bands(cache, DONORS), load_donors(cache, DONORS)


def unit_rms(x, axis):
    return x / np.maximum(np.sqrt(np.mean(x*x, axis=axis, keepdims=True)), 1e-5)


def fuse_scores(base, templates, weights):
    base = base.reshape(-1, 40, 5)
    templates = templates.reshape(base.shape)
    marginal = logsumexp(base, axis=2)
    base_position = base - base.mean(2, keepdims=True)
    centered = templates - templates.mean(2, keepdims=True)
    position = np.stack((np.clip(unit_rms(centered, (1, 2)), -8, 8),
                         unit_rms(centered, 2)), axis=-1)
    group = np.stack((templates.max(2), templates.mean(2)), axis=-1)
    group = unit_rms(group - group.mean(1, keepdims=True), 1)
    group = np.concatenate((marginal[:, :, None], group), axis=-1)
    position = np.concatenate((base_position[:, :, :, None], position), axis=-1)
    marginal = group @ np.asarray(weights["group"], np.float32)
    location = position @ np.asarray(weights["position"], np.float32)
    return (marginal[:, :, None] + location
            - logsumexp(location, axis=2, keepdims=True)).reshape(-1, 200)


class NineChannel400Decoder:
    """Nine fixed electrodes, two physical calibration blocks and 200 target scores.

    raw is [400,9,185] and bands is [5,400,9,185]. The actual observable
    EEG prefix contains 160 samples, including a 35-sample response delay.
    Labels are target IDs 0 to 199. Block IDs allow arbitrary calibration order.
    The donor cache must contain the selected channels of S2 to S5.
    """

    def __init__(self, raw, bands, labels, *, rows=ROWS, donor_cache,
                 calibration_blocks=None, personalize=True):
        if tuple(rows) != ROWS:
            raise ValueError(f"Supply the selected electrode order {ROWS}")
        labels = np.asarray(labels)
        if (labels.shape != (400,) or labels.dtype.kind not in "iu"
                or not np.array_equal(np.sort(labels), np.repeat(np.arange(200), 2))):
            raise ValueError("Expected exactly two labelled calibration trials per target")
        raw, bands = check_epochs(raw, bands)
        if len(raw) != 400:
            raise ValueError("Expected 400 calibration epochs")
        if personalize and calibration_blocks is None:
            raise ValueError("Personalization needs the physical block ID of each calibration trial")
        index = calibration_indices(labels, calibration_blocks)

        spec = json.loads(Path(__file__).with_name("weights.json").read_text(encoding="utf-8"))
        self.fusion = spec["fusion"]
        if tuple(self.fusion["source_subjects"]) != DONORS or tuple(self.fusion["channel_rows_one_based"]) != ROWS:
            raise ValueError("Incompatible donor identities or electrode order in the frozen weights")
        self.readout_weights = spec["readout"]["weights"]
        self.template_weights = spec["templates"]["weights"]
        self.strength = spec["personalization"]["strength"] if personalize else 0.
        sources, temporal = donor_assets(Path(donor_cache).resolve())
        single_repeat_weights = spec["one_repeat"]["full"]
        self.reader = NineChannelDecoder(raw[index].mean(axis=0), bands[:, index].mean(axis=1),
                                         np.arange(200), sources, single_repeat_weights)
        self.templates = RepeatTemplates(bands[..., 35:160].swapaxes(-1, -2), labels, temporal)
        self.correction = None
        if self.strength:
            self.correction = fit_from_calibration(raw[index], bands[:, index], labels[index],
                                                   sources, single_repeat_weights)

    def _uncorrected(self, raw, bands):
        raw, bands = check_epochs(raw, bands)
        base = joint_scores(encode(self.reader.components(raw, bands)), self.readout_weights)
        parts = self.templates.features(bands[..., 35:160].swapaxes(-1, -2))
        learned = joint_scores(encode_templates(parts), self.template_weights)
        joint = fuse_scores(base, learned, self.fusion)
        if joint.shape != (len(raw), 200) or not np.isfinite(joint).all():
            raise ValueError("Invalid joint score array")
        return joint

    def scores_both(self, raw, bands):
        """Return (uncorrected, corrected) scores from a fit with personalization."""
        if self.correction is None:
            raise ValueError("Fitting with personalize=True is required for both score arrays")
        joint = self._uncorrected(raw, bands)
        corrected = apply_personalization(joint, self.correction, self.strength)
        return joint, corrected

    def scores(self, raw, bands):
        """Return [N,200] scores for unlabelled epochs in their supplied order."""
        if self.correction is None:
            return self._uncorrected(raw, bands)
        return self.scores_both(raw, bands)[1]

    def predict(self, raw, bands):
        """Return target IDs, with region = ID // 5 and position = ID % 5."""
        return self.scores(raw, bands).argmax(axis=1)
