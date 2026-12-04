"""Calibration and single-trial scoring for the three published 17-block configurations.

Use :func:`configuration` to choose the published sensor layout and decision window.
Donor means, calibration blocks, and frozen readouts must use that same configuration.
"""
from dataclasses import dataclass
import numpy as np

from asymmetric_nine.decoder import fuse_scores
from asymmetric_nine.readout import encode, joint_scores
from asymmetric_nine.repeat_templates import encode as encode_templates
from .donor_time import BAND_WEIGHTS, DonorTimeBasis
from .readout import ChannelDecoder
from .templates import MultiRepeatBand
from .transfer import DonorBand
from .window import START, STORED, pad_observed


LEFT9 = (7, 12, 14, 19, 28, 32, 33, 34, 57)
MIXED21 = (4, 6, 12, 14, 16, 17, 20, 21, 23, 28, 30, 32, 33, 34, 39, 44, 47, 50, 51, 57, 58)
_TARGETS = np.arange(200)


@dataclass(frozen=True)
class Configuration:
    layout: str
    rows: tuple
    samples: int

    @property
    def prefix(self):
        """Observed samples, including the 35-sample visual latency."""
        return START + self.samples


def configuration(layout, seconds):
    """Select left9 at 0.2 or 0.5 s, or mixed21 at 0.5 s. Rows are one-based MAT indices."""
    allowed = {("left9", 0.2): (LEFT9, 50), ("left9", 0.5): (LEFT9, 125),
               ("mixed21", 0.5): (MIXED21, 125)}
    if (layout, seconds) not in allowed:
        raise ValueError("Available configurations are left9 0.2 s, left9 0.5 s and mixed21 0.5 s")
    rows, samples = allowed[layout,seconds]
    return Configuration(layout, rows, samples)


@dataclass
class DonorModels:
    config: Configuration
    spatial: list
    temporal: list


def build_donors(config, band_means):
    """Fit donor models using five [4,200,time,channels] arrays from S2–S5.

    Each array is the mean over all physical blocks from each donor after
    independent per-trial prefix filtering and latency removal.
    """
    spatial, temporal = [], []
    for band in band_means:
        # Match the source experiments' row-major stack of per-donor means.
        band = np.ascontiguousarray(band, dtype=np.float32)
        if band.shape != (4,200,config.samples,len(config.rows)) or not np.isfinite(band).all():
            raise ValueError("Expected one finite response mean per donor and target")
        spatial.append(DonorBand.from_means(band))
        temporal.append(DonorTimeBasis(band.reshape(4,40,5,config.samples,len(config.rows))))
    if len(spatial) != 5:
        raise ValueError("Expected five ordered filter bands")
    return DonorModels(config, spatial, temporal)


def _check_epochs(config, raw, bands):
    x, bank = np.asarray(raw), np.asarray(bands)
    if (x.ndim != 3 or not len(x) or x.shape[1:] != (len(config.rows),STORED)
            or bank.shape != (5,*x.shape)):
        raise ValueError("Expected raw [trial,channel,185] and filtered [5,trial,channel,185] epochs")
    return x, bank


class SingleRepeat:
    """Fit one labelled template per class, as used by the calibration-only correction.

    Templates may be labelled averages from multiple physical calibration blocks.
    The public readout weights are the one-repeat artifact's 'full' field.
    """
    def __init__(self, config, raw_mean, band_mean, labels, donors, weights):
        x, bank = _check_epochs(config, raw_mean, band_mean)
        if donors.config != config:
            raise ValueError("Calibration and donors must use the same montage and window")
        self.config = config
        self.core = ChannelDecoder(x,bank,np.asarray(labels),donors.spatial,weights,config.samples)

    def components(self, raw, bands):
        x, bank = _check_epochs(self.config, raw, bands)
        return self.core.components(x, bank)

    def scores(self, raw, bands):
        """Return one 200-class score vector per independent unlabelled query."""
        return joint_scores(encode(self.components(raw,bands)), self.core.weights)


class RepeatDecoder:
    """Fit the native personal and repeat-template branches from 17 physical blocks.

    Calibration axes are [17,200,channel,185] and [5,17,200,channel,185], with
    canonical target order inside each block. Test trials may arrive singly or
    in any order. The separate correction is estimated only from calibration.
    """
    def __init__(self, config, raw_blocks, band_blocks, donors, weights):
        x, bank = np.asarray(raw_blocks), np.asarray(band_blocks)
        if x.shape != (17,200,len(config.rows),STORED) or bank.shape != (5,*x.shape):
            raise ValueError("Expected exactly 17 complete calibration blocks per target and five filter bands")
        if (tuple(weights["rows"]) != config.rows or weights["prefix_samples"] != config.prefix
                or weights["decision_samples"] != config.samples or weights["calibration_trials"] != 3400
                or tuple(weights["donor_subjects"]) != (2,3,4,5)):
            raise ValueError("Frozen readout weights do not match the requested configuration")
        self.config = config
        self.weights = weights
        # Match the released float32 sequential raw-template average.
        raw_mean = x[0,...,:config.prefix].copy()
        for block in x[1:]:
            raw_mean += block[..., :config.prefix]
        raw_mean /= 17
        band_mean = bank[..., :config.prefix].mean(axis=1)
        self.base = SingleRepeat(config, pad_observed(raw_mean), pad_observed(band_mean),
                                 _TARGETS, donors, weights["readout"])
        self.templates = []
        for band, donor in zip(bank, donors.temporal, strict=True):
            windows = band[..., START:config.prefix].swapaxes(-1,-2)
            self.templates.append(MultiRepeatBand(windows, donor))

    def scores(self, raw, bands):
        """Return pre-correction 200-class scores in canonical target order."""
        x, bank = _check_epochs(self.config, raw, bands)
        base = self.base.scores(x, bank)
        response = bank[...,START:self.config.prefix].swapaxes(-1,-2)
        repeat = [w*m.score(q) for w,m,q in zip(BAND_WEIGHTS,self.templates,response,strict=True)]
        temporal = joint_scores(encode_templates(np.sum(repeat,axis=0)),self.weights["templates"])
        return fuse_scores(base,temporal,self.weights["fusion"])
