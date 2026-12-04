"""Calculate personal, transfer and original B component scores."""
import numpy as np

from s1_200 import migration
from .window import START
from . import personal
from .harmonic_position import ConditionalPosition
from .position_aux import PhaseInvariantPosition
from .transfer import TransferDecoder


def validate(raw, bands):
    raw, bands = np.asarray(raw), np.asarray(bands)
    if (raw.ndim != 3 or raw.shape[1] < 1 or raw.shape[-1] != 185 or bands.shape != (5, *raw.shape)
            or not np.isfinite(raw).all() or not np.isfinite(bands).all()):
        raise ValueError("Expected finite multichannel epochs and five matching filter bands")
    return raw, bands


def window(bands, samples):
    return np.ascontiguousarray(bands[..., START:START+samples].swapaxes(-1, -2), dtype=np.float32)


class LowCalibrationDecoder:
    def __init__(self, raw, bands, labels, donor_bands, samples):
        self.samples = samples
        raw, bands = validate(raw, bands)
        labels = np.asarray(labels)
        if labels.shape != (len(raw),) or not np.array_equal(np.sort(labels), np.arange(200)):
            raise ValueError("Expected exactly one labelled epoch for each of the 200 targets")
        filtered = window(bands, self.samples)
        self.personal = personal.fit(filtered[:3], labels)
        self.position = ConditionalPosition(filtered[0], labels)
        self.amplitude = PhaseInvariantPosition(window(raw, self.samples), labels)
        self.transfer = TransferDecoder(donor_bands, filtered, labels)
        order = np.argsort(labels)
        self.frozen = migration.fit(raw[order][None], bands[:, order][:, None], "adapted", self.samples)

    def components(self, raw, bands):
        raw, bands = validate(raw, bands)
        filtered = window(bands, self.samples)
        return (self.personal.scores(filtered[:3]), self.position.scores(filtered[0]),
                self.amplitude.scores(window(raw, self.samples)), self.frozen.scores(raw, bands),
                self.transfer.scores(filtered))
