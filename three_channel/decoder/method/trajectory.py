"""Evaluate plausible latency trajectories with frequency-local discriminant filters."""
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp
from delay import DelayBand, DelayConfig, DelayDecoder, smooth_design
from subspace import filtered, patches


@dataclass(frozen=True)
class TrajectoryConfig(DelayConfig):
    scan_ms: float = 8.
    adaptive_scan: bool = True
    envelope: int = 3
    groups: int = 2
    metric_width: float = 2.
    global_share: float = .25
    segments: int = 2
    drift_cost: float = .060
    path_weight: float = .45
    path_temp: float = .0


class Region:
    def __init__(self,band,ids,cfg):
        self.w=band.w
        self.pattern=band.pattern[ids].copy()
        self.k=len(ids)
        self.cfg=cfg
        q=band.qflat.reshape(125,band.k,-1)[:,ids]
        self.q=np.ascontiguousarray(q).reshape(125,-1)
        self.ids=ids

    def portions(self,x):
        cfg=self.cfg
        u=x @ self.w
        n,t,r=u.shape
        norm=(u*u).sum(axis=(1,2))[:,None]
        if cfg.projected and cfg.use_projection_norm:
            proj=(u.swapaxes(1,2) @ self.q).reshape(n,r,self.k,-1)
            norm=norm+cfg.projected*(proj*proj).sum(axis=(1,3))
        slices=np.array_split(np.arange(t),cfg.segments)
        width=self.pattern.shape[1]
        values=[]
        for idx in slices:
            seg=slice(idx[0],idx[-1]+1)
            pat=self.pattern[:,:,seg].reshape(self.k*width,-1)
            values.append((u[:,seg].reshape(n,-1) @ pat.T).reshape(n,self.k,width))
        return np.stack(values,axis=2)/np.maximum(np.sqrt(norm)[:,:,None,None],1e-10)


class TrajectoryDecoder(DelayDecoder):
    def fit(self,x,f,phase):
        cfg=self.cfg
        banks,aligned,trust,phase=self.calibration(x,f,phase)
        fields=self.make_fields(aligned,trust,f,phase)
        self.regions=[]
        groups=np.array_split(np.argsort(f),cfg.groups)
        for bank,al,field in zip(banks,aligned,fields):
            regions=[]
            for ids in groups:
                metric=np.exp(-.5*((f-np.mean(f[ids]))/cfg.metric_width)**2)
                metric=cfg.global_share+(1-cfg.global_share)*metric if cfg.groups>1 else None
                band=DelayBand().fit(bank,al,trust,f,phase,cfg,field,metric,self.posterior)
                regions.append(Region(band,ids,cfg))
            self.regions.append(regions)
        return self

    def make_fields(self,aligned,trust,f,phase):
        return [smooth_design(a,f,phase,self.cfg,trust) for a in aligned]

    def contributions(self,x):
        cfg=self.cfg
        all_bands=[]
        for b,regions in enumerate(self.regions):
            data=patches(filtered(x,b),cfg.lag)
            val=np.empty((len(x),40,cfg.segments,2*cfg.jitter+1))
            for reg in regions:
                val[:,reg.ids]=reg.portions(data)
            all_bands.append(val)
        return np.stack(all_bands,axis=-1)

    def combine_segments(self,pieces):
        cfg=self.cfg
        glob=pieces.sum(axis=2)
        score=self.combine(glob)
        if cfg.segments==1 or not cfg.path_weight:
            return score
        # Sum of these segment rewards equals the signed squared correlation for
        # a constant lag. The dynamic model allows slow drift across segments.
        bw=np.arange(1,cfg.bands+1)**(-cfg.weight_power)+.25
        reward=(pieces*np.abs(glob[:,:,None,:,:])*bw).sum(axis=-1)
        lag=np.arange(-cfg.jitter,cfg.jitter+1)
        bias=cfg.test_prior*(abs(lag)/max(cfg.jitter,1))**2
        cost=cfg.drift_cost*(lag[:,None]-lag[None,:])**2
        state=reward[:,:,0]-bias/cfg.segments
        for i in range(1,cfg.segments):
            trans=state[:,:,:,None]-cost
            if cfg.path_temp:
                state=cfg.path_temp*logsumexp(trans/cfg.path_temp,axis=2)
            else:
                state=trans.max(axis=2)
            state+=reward[:,:,i]-bias/cfg.segments
        dynamic=state.max(axis=-1)
        constant=(reward.sum(axis=2)-bias).max(axis=-1)
        return score+cfg.path_weight*(dynamic-constant)

    def scores(self,x):
        return self.combine_segments(self.contributions(x))
