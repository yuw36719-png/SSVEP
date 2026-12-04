"""Frozen region and position readouts for the selected nine electrodes."""
import numpy as np
from scipy.special import logsumexp

from .components import LowCalibrationDecoder, standardized, window
from .nine_spatial import NineSpatialPosition
from .nine_templates import NineTemplates


GROUP_KEYS = ("personal","transfer","template","prior","frozen_b")
POS_KEYS = ("personal","transfer","contrast","harmonic","amplitude","spatial",
            "template","template_position","frozen_b")


def reference_scores(model, raw, bands):
    personal, harmonic, amplitude, frozen, source = model.components(raw, bands)
    fitted, contrast, prior = source
    return dict(personal=personal, harmonic=harmonic, amplitude=amplitude, transfer=fitted,
                contrast=contrast, prior=prior, frozen_b=frozen)


def encode(scores):
    n=len(scores["personal"])
    group_fields=[]
    position_fields=[]
    keys=tuple(dict.fromkeys(GROUP_KEYS+POS_KEYS))
    for key in keys:
        s=np.asarray(scores[key],dtype=np.float32)
        if s.shape!=(n,200) or not np.isfinite(s).all():
            raise ValueError(f"Invalid nine-channel component {key}")
        g=s.reshape(n,40,5)
        if key in GROUP_KEYS:
            # A flicker can express either a shared response over its positions
            # or one particularly well matched position.
            group_fields.extend((standardized(g.max(2)), standardized(g.mean(2))))
        if key in POS_KEYS:
            centered=g-g.mean(-1,keepdims=True)
            global_rms=np.sqrt((centered**2).mean(axis=(1,2),keepdims=True)).clip(min=1e-6)
            local_rms=np.sqrt((centered**2).mean(axis=2,keepdims=True)).clip(min=1e-6)
            position_fields.extend((np.clip(centered/global_rms,-8,8),centered/local_rms))
    return np.stack(group_fields,axis=-1), np.concatenate(position_fields,axis=-1)


def joint_scores(features, weight):
    group,pos=features
    flicker=group @ np.asarray(weight["flicker"],np.float32)
    coeff=np.asarray(weight["position"],np.float32)
    position=pos @ coeff[:-1]+coeff[-1]
    log_position=position-logsumexp(position,axis=2,keepdims=True)
    return (flicker[:,:,None]+log_position).reshape(len(group),200)


class NineChannelDecoder:
    """Score a single complete set of labelled templates with fixed donor features."""

    def __init__(self, raw, bands, labels, donor_bands, weights):
        if np.asarray(raw).ndim != 3 or raw.shape[1:] != (9,185):
            raise ValueError("Expected nine channels and 185 stored samples")
        if not np.array_equal(np.sort(labels), np.arange(200)):
            raise ValueError("Expected one labelled epoch per target")
        self.weights = weights
        self.reference=LowCalibrationDecoder(raw,bands,labels,donor_bands)
        self.spatial=NineSpatialPosition(window(bands[0]),labels)
        self.templates=NineTemplates(bands,labels)

    def components(self,raw,bands):
        result=reference_scores(self.reference,raw,bands)
        result["spatial"]=self.spatial.scores(window(bands[0]))
        result["template"],result["template_position"]=self.templates.components(bands)
        return result

    def scores(self,raw,bands):
        return joint_scores(encode(self.components(raw,bands)),self.weights)
