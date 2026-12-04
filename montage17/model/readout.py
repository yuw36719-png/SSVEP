"""Frozen region and position readouts for the selected electrodes."""
import numpy as np

from .components import LowCalibrationDecoder, window
from .spatial import SpatialPosition
from .spatial_templates import SpatialTemplates
from .window import canonical_epochs


from asymmetric_nine.readout import encode, joint_scores


def reference_scores(model, raw, bands):
    personal, harmonic, amplitude, frozen, source = model.components(raw, bands)
    fitted, contrast, prior = source
    return dict(personal=personal, harmonic=harmonic, amplitude=amplitude, transfer=fitted,
                contrast=contrast, prior=prior, frozen_b=frozen)


class ChannelDecoder:
    """Score a single complete set of labelled templates with fixed donor features."""

    def __init__(self, raw, bands, labels, donor_bands, weights, samples):
        self.samples = samples
        if np.asarray(raw).ndim != 3 or raw.shape[1] < 1 or raw.shape[-1] != 185:
            raise ValueError("Expected channels and 185 stored samples")
        if not np.array_equal(np.sort(labels), np.arange(200)):
            raise ValueError("Expected one labelled epoch per target")
        raw, bands = canonical_epochs(raw, self.samples), canonical_epochs(bands, self.samples)
        self.weights = weights
        self.reference=LowCalibrationDecoder(raw,bands,labels,donor_bands, self.samples)
        self.spatial=SpatialPosition(window(bands[0], self.samples),labels)
        self.templates=SpatialTemplates(bands,labels, self.samples)

    def components(self,raw,bands):
        raw, bands = canonical_epochs(raw, self.samples), canonical_epochs(bands, self.samples)
        result=reference_scores(self.reference,raw,bands)
        result["spatial"]=self.spatial.scores(window(bands[0], self.samples))
        result["template"],result["template_position"]=self.templates.components(bands)
        return result

    def scores(self,raw,bands):
        return joint_scores(encode(self.components(raw,bands)),self.weights)
