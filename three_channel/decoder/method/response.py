"""Estimate the stimulus-neighborhood response and target-dependent latency prior."""
from dataclasses import dataclass
import numpy as np
from scipy.special import softmax
from decoder import Config, oscillators
from trajectory import TrajectoryConfig, TrajectoryDecoder


@dataclass(frozen=True)
class ResponseConfig(TrajectoryConfig):
    bands: int = 3
    envelope: int = 4
    use_projection_norm: bool = False
    segments: int = 1
    path_weight: float = 0.
    neighbor: float = .0
    neighbor_ridge: float = .07
    screen_control: bool = False
    layout_weight: float = .45
    same_target: float = .12
    uncertainty: bool = False
    extra_harm: float = 0.
    uncertainty_cov: float = 0.
    confusion: float = 0.
    time_weight: float = 0.
    res_periodic: float | None = None
    res_aperiodic: float = .04
    res_adapt: float = 0.
    res_envelope: int = 1


def neighbors(control):
    labels=np.arange(40).reshape(5,8)
    if control:
        labels=np.random.default_rng(917).permutation(40).reshape(5,8)
    arms=[]
    for dr,dc in ((-1,0),(1,0),(0,-1),(0,1)):
        dest=np.zeros(40,dtype=int)
        visible=np.zeros(40,dtype=bool)
        for r,c in np.ndindex(5,8):
            r2,c2=r+dr,c+dc
            if 0<=r2<5 and 0<=c2<8:
                dest[labels[r,c]]=labels[r2,c2]
                visible[labels[r,c]]=True
        arms.append((dest,visible))
    return arms


def surround(aligned,f,p,base,cfg,trust):
    k,n,d=base.shape
    # Nearby stimuli all flicker on the same screen. Their frequencies and phases
    # are known for every candidate fixation, including on a new trial.
    low=oscillators(f,p,Config(harmonics=3,latency=cfg.latency,envelope=2),n)
    columns=[]
    if cfg.neighbor:
        screen=getattr(cfg,"screen",None)
        for ids,valid in (screen.arms if screen is not None else neighbors(cfg.screen_control)):
            columns.append(low[ids]*valid[:,None,None])
    if cfg.extra_harm:
        t=np.arange(n)/250+.14-cfg.latency
        ang=2*np.pi*f[:,None,None]*t[None,:,None]*np.arange(1,4)+p[:,None,None]*np.arange(1,4)
        carrier=2*np.pi*60*t[None,:,None]
        side=np.concatenate([carrier-ang,carrier+ang],axis=2)
        columns.append(cfg.extra_harm*np.concatenate([np.cos(side),np.sin(side)],axis=2))
    design=np.concatenate(columns,axis=2)
    # Remove the attended stimulus' periodic subspace before fitting the residual.
    q=np.linalg.qr(oscillators(f,p,Config(harmonics=cfg.harmonics,envelope=2,latency=cfg.latency),n))[0]
    design=design-q @ (q.swapaxes(1,2) @ design)
    y=aligned.mean(axis=0)-base
    gram=design.swapaxes(1,2) @ design
    cross=design.swapaxes(1,2) @ y
    w=np.exp(-.5*((f[:,None]-f)/2.4)**2)*trust
    w/=w.sum(axis=1,keepdims=True)
    a=np.einsum("ij,jhl->ihl",w,gram)
    cov=np.einsum("ij,jhd->ihd",w,cross)
    reg=cfg.neighbor_ridge*n
    beta=np.linalg.solve(a+reg*np.eye(a.shape[-1]),cov)
    return design @ beta


class ResponseDecoder(TrajectoryDecoder):
    def make_fields(self,aligned,trust,f,phase):
        cfg=self.cfg
        position=np.arange(len(f))
        row=(position//8-2)/2
        col=(position%8-3.5)/3.5
        if getattr(cfg,"screen",None) is not None:
            row,col=cfg.screen.axes(position)
        design=np.stack([np.ones_like(f),row,col,row*col,row**2-0.5,col**2-.43],axis=1)
        observation=self.calibration_lags.mean(axis=0)
        coef=np.linalg.solve(design.T @ design+2*np.eye(design.shape[1]),design.T @ observation)
        self.lag_center=-(cfg.layout_weight*(design @ coef)+cfg.same_target*observation)
        self.lag_center=np.clip(self.lag_center,-cfg.jitter,cfg.jitter)
        base=super().make_fields(aligned,trust,f,phase)
        if cfg.neighbor or cfg.extra_harm:
            base=[m+(cfg.neighbor if cfg.neighbor else 1.)*surround(x,f,phase,m,cfg,trust)
                  for x,m in zip(aligned,base)]
        return base

    def combine(self,e):
        cfg=self.cfg
        weight=np.arange(1,e.shape[-1]+1)**(-cfg.weight_power)+.25
        score=(e*abs(e)*weight).sum(axis=-1)
        lags=np.arange(-cfg.jitter,cfg.jitter+1)
        dist=lags[None,:]-self.lag_center[:,None]
        around=softmax(-.5*(dist/.6)**2,axis=-1) if cfg.uncertainty else np.maximum(1-abs(dist),0)
        anchor=(score*around).sum(axis=-1)
        prior=cfg.test_prior*(dist/max(cfg.jitter,1))**2
        return (1-cfg.pooling)*anchor+cfg.pooling*(score-prior).max(axis=-1)
