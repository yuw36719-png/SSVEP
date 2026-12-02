"""A participant-episodic time-convolution model with personal harmonic response templates."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def group_ids(ds,g):
    from common import DEV,CONFIRM
    if ds=="wang":return list(DEV) if g==0 else list(CONFIRM)[g-1::4]
    return list(range(g+1,71,5))


def prepare(x):
    from scipy.signal import butter,sosfiltfilt
    output=[]
    for lo,hi in ((5,75),(14,85),(25,90)):
        sos=butter(4,[lo,hi],fs=250,btype="bandpass",output="sos")
        y=sosfiltfilt(sos,x,axis=-2)[...,35:,:].astype("f4")
        y-=y.mean(axis=-2,keepdims=True)
        y/=np.maximum(np.sqrt((y*y).mean(axis=(-2,-1),keepdims=True)),1e-12)
        output.append(y.swapaxes(-1,-2))
    return np.stack(output,axis=-3).astype("f4")


def stimulus(f,p,row):
    # Use the measured response window's origin as the common phase reference.
    t=np.arange(125)/250
    phase=2*np.pi*f[:,None]*t+p[:,None]-2*np.pi*f[:,None]*.008*row[:,None]
    h=np.arange(1,7)
    angles=phase[:,:,None]*h
    waves=np.concatenate((np.cos(angles),np.sin(angles)),-1).transpose(0,2,1)
    decoder=np.linalg.pinv(waves.transpose(0,2,1)).transpose(0,2,1)
    # Coordinates for smoothing calibrated responses across stimulus frequencies.
    distance=np.subtract.outer(f,f).astype("f4")**2
    return [torch.from_numpy(np.ascontiguousarray(v,dtype="f4")) for v in (waves,decoder,distance)]


class Encoder(nn.Module):
    def __init__(self,ch,d):
        super().__init__()
        self.map=nn.Conv1d(3*ch,d,1,bias=False)
        self.temporal=nn.Sequential(nn.Conv1d(d,d,9,padding=4,groups=d,bias=False),nn.Conv1d(d,d,1,bias=False),
                                    nn.GroupNorm(3,d),nn.SiLU(),nn.Conv1d(d,d,7,padding=3,groups=d,bias=False),
                                    nn.Conv1d(d,d,1,bias=False))
        self.direct=nn.Conv1d(3*ch,d,11,padding=5,bias=False)
        self.norm=nn.GroupNorm(3,d)

    def forward(self,x):
        size=x.shape
        u=x.reshape(-1,size[-3]*size[-2],size[-1])
        u=self.norm(self.direct(u)+self.map(u)+self.temporal(self.map(u)))
        u=u-u.mean(-1,keepdim=True)
        return u.reshape(*size[:-3],u.shape[-2],u.shape[-1])


def dot(query,templates):
    shape=query.shape
    q=F.normalize(query.flatten(-2),dim=-1,eps=1e-7)
    k=F.normalize(templates.flatten(-2),dim=-1,eps=1e-7)
    return q@k.transpose(-1,-2)


class PersonalHarmonics(nn.Module):
    def __init__(self,ch,f,p,row,d=18):
        super().__init__()
        self.encode=Encoder(ch,d)
        wave,dec,dist=stimulus(f,p,row)
        self.register_buffer("wave",wave);self.register_buffer("dec",dec);self.register_buffer("dist",dist)
        self.width=nn.Parameter(torch.tensor(0.))
        self.population=nn.Parameter(torch.randn(40,d,125)*.018)
        self.population_harmonics=nn.Parameter(torch.randn(40,d,12)*.03)
        self.weights=nn.Parameter(torch.tensor([1.,0.,.5,0.]))
        self.logit_scale=nn.Parameter(torch.tensor(3.5))
        self.own=nn.Parameter(torch.tensor(-1.9))

    def scores(self,support,query):
        # support and query have batch, targets/trials, bands, electrodes, samples.
        cal=self.encode(support)
        q=self.encode(query)
        coeff=cal@self.dec
        sigma=.4+2.4*self.width.sigmoid()
        smooth=(-self.dist/(2*sigma.square())).masked_fill(torch.eye(40,device=q.device,dtype=torch.bool),-1e4).softmax(-1)
        smooth_coeff=torch.einsum("ij,bjdh->bidh",smooth,coeff)
        own=self.own.sigmoid()
        predicted=((1-own)*smooth_coeff+own*coeff)@self.wave
        population=self.population.unsqueeze(0)
        pop_h=(self.population_harmonics@self.wave).unsqueeze(0)
        parts=torch.stack((dot(q,predicted),dot(q,cal),dot(q,population),dot(q,pop_h)),dim=-1)
        return (parts@self.weights.softmax(0))*self.logit_scale.exp().clamp(4,90)
