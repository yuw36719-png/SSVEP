"""Original personal B for region selection, repeat-aware templates for within-region fixation."""
import importlib
import json
from pathlib import Path
import sys

import numpy as np

SOURCE=Path(__file__).resolve().parent
if str(SOURCE) not in sys.path:
    sys.path.insert(0,str(SOURCE))
import migration

ROWS=(22,28,29,30,32,33,34,60,64)
BRANCHES={"spatial":("b_repeat_spatial","RepeatSpatial"), "field":("b_repeat_field","RepeatField"),
          "topography":("b_topography","PersonalTopography")}


def position_contrast(scores):
    values=np.asarray(scores,dtype=np.float64)
    if values.ndim!=2 or values.shape[1]!=200 or not np.isfinite(values).all():
        raise ValueError("Expected finite single-trial scores over all 200 targets")
    positions=values.reshape(-1,40,5)
    residual=positions-positions.mean(2,keepdims=True)
    scale=np.sqrt(np.mean(residual**2,axis=(1,2),keepdims=True)).clip(min=1e-10)
    return residual/scale,scale


def combine_scores(base, evidence, setup):
    """Keep B's best flicker and rank its five fixation candidates by template evidence."""
    if not setup["experts"]:
        return np.asarray(base)
    contrast,scale=position_contrast(base)
    extra=np.mean([position_contrast(evidence[key])[0] for key in setup["experts"]],axis=0)
    a=float(setup["fraction"])
    if not 0<=a<=1:
        raise ValueError("Mixing fraction must be between zero and one")
    loc=(1-a)*contrast+a*extra
    # All positions in a flicker receive the same offset to keep the original
    # maximum. No calibration confusion matrix or position-specific intercepts.
    best=np.asarray(base,dtype=np.float64).reshape(-1,40,5).max(2,keepdims=True)
    return (best+(loc-loc.max(2,keepdims=True))*scale).reshape(-1,200)


class PersonalB:
    def __init__(self, raw, bank, *, channel_rows=ROWS, choice=None):
        """Fit on two labelled repeats in canonical target order, shape [2,200,9,185]."""
        raw,bank=np.asarray(raw),np.asarray(bank)
        if (tuple(channel_rows)!=ROWS or raw.shape!=(2,200,9,185) or bank.shape!=(5,*raw.shape)
                or not np.isfinite(raw).all() or not np.isfinite(bank).all()):
            raise ValueError("Supply the two full calibration repeats on the official nine electrodes")
        if choice is None:
            choice=json.loads((SOURCE/"personal_b_choice.json").read_text(encoding="utf-8"))
        self.choice=choice
        self.base=migration.fit(raw,bank,"adapted",125)
        self.templates={}
        for name in choice["experts"]:
            module,cls=BRANCHES[name]
            self.templates[name]=getattr(importlib.import_module(module),cls)(raw,bank)

    @classmethod
    def from_labelled(cls,raw,bank,labels,blocks,*,channel_rows=ROWS):
        """Fit from 400 trial records in arbitrary order with their labels and block IDs."""
        raw,bank,labels,blocks=map(np.asarray,(raw,bank,labels,blocks))
        if (raw.shape!=(400,9,185) or bank.shape!=(5,*raw.shape) or labels.shape!=(400,)
                or labels.dtype.kind not in "iu" or blocks.shape!=(400,) or len(np.unique(blocks))!=2):
            raise ValueError("Require 400 trials and two complete labelled calibration blocks")
        idx=[]
        for block in np.unique(blocks):
            rows=np.flatnonzero(blocks==block)
            rows=rows[np.argsort(labels[rows])]
            if not np.array_equal(labels[rows],np.arange(200)):
                raise ValueError("Each calibration block must contain each target exactly once")
            idx.append(rows)
        index=np.stack(idx)
        return cls(raw[index],bank[:,index],channel_rows=channel_rows)

    def scores(self,raw,bank):
        """Only EEG is required at inference. Return one score per candidate target."""
        base=self.base.scores(raw,bank)
        evidence={name:model.scores(raw,bank) for name,model in self.templates.items()}
        return combine_scores(base,evidence,self.choice)

    def predict(self,raw,bank):
        return self.scores(raw,bank).argmax(1)

