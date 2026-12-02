"""Compile one-shot personal templates into a single matrix per query representation."""
import copy
import torch
from torch import nn
from torch.nn import functional as F


def normalized(x):
    return F.normalize(x.flatten(-2),dim=-1,eps=1e-7)


class EnrolledReadout(nn.Module):
    """Deploy the encoder and precombined templates after the 40-trial calibration."""
    def __init__(self, model, cal):
        super().__init__()
        if cal.shape[:2]!=(1,40):
            raise ValueError("expected one labeled physical response for each of the 40 keys")
        self.encoder=copy.deepcopy(model.encode).eval()
        with torch.no_grad():
            observed=model.encode(cal)
            harmonic,pop_h,registered=model.templates(observed)
            templates=(harmonic,observed,model.population[None],pop_h[None],registered)
            metric=hasattr(model,"metric_weights")
            weights=(model.metric_weights if metric else model.weights).softmax(0)
            factor=model.logit_scale.exp().clamp(4,90)
            combined=sum(weights[i]*normalized(template)[0] for i,template in enumerate(templates))
            self.register_buffer("templates",(factor*combined).contiguous())
            if metric:
                lag,inv=model.innovations(observed-registered)
                self.register_buffer("lag",lag)
                self.register_buffer("inverse",inv)
                self.register_buffer("common",registered.mean(1,keepdim=True))
                precise=weights[5]*normalized(self.whiten(harmonic))[0]+weights[6]*normalized(self.whiten(registered))[0]
                self.register_buffer("precise_templates",(factor*precise).contiguous())

    def whiten(self,x):
        v=x-self.common
        return self.inverse[:,None]@(v[...,1:]-self.lag*v[...,:-1])

    def forward(self, query):
        return self.latent_scores(self.encoder(query))

    def latent_scores(self, signal):
        scores=normalized(signal)@self.templates.T
        if hasattr(self,"precise_templates"):
            scores=scores+normalized(self.whiten(signal))@self.precise_templates.T
        return scores
