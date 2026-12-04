"""Region and within-region templates in a shared spatial basis."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from .personal import FREQ, make_field
from .window import START


def lag_coordinates(x):
    """Use the same decision samples in all channels and extend within the window."""
    time = np.arange(x.shape[-2])
    return np.concatenate([x[...,np.clip(time+lag,0,len(time)-1),:] for lag in (-3,0,3)],axis=-1)


def vectors(x):
    return np.ascontiguousarray(x.reshape(len(x),-1))


def epochs(bands, samples):
    x = np.asarray(bands)
    if x.ndim != 4 or x.shape[0] != 5 or x.shape[2] < 1 or x.shape[-1] != 185 or not np.isfinite(x).all():
        raise ValueError("Expected five full 185-point bands on the input montage")
    return np.ascontiguousarray(x[...,START:START+samples].swapaxes(-1,-2),dtype=np.float32)


def row_norm(x):
    return np.sqrt(np.sum(x*x,axis=-1)).clip(min=1e-8)


@dataclass
class Group:
    index: np.ndarray
    axes: np.ndarray
    template: np.ndarray
    norm: np.ndarray
    common: np.ndarray
    contrast: np.ndarray
    contrast_bias: np.ndarray
    common_power: np.ndarray

    def scores(self, x):
        u=vectors(x @ self.axes)
        norm=row_norm(u)[:,None]
        dot=u @ self.template.T
        corr=dot/(norm*self.norm)
        common_signal=u @ self.common.T
        amp=np.maximum(common_signal/self.common_power,0)
        # For each candidate frequency, remove its shared waveform and use the
        # observed trial gain in the position-dependent Gaussian likelihood.
        pos=(u @ self.contrast.T).reshape(len(u),-1,5)-amp[:,:,None]*self.contrast_bias
        pos=pos.reshape(len(u),-1)/(norm*self.norm)
        return corr, pos


class Band:
    def __init__(self,x,y,width):
        samples = x.shape[1]
        harmonic, transient=make_field(x,y,width,3)
        template=(harmonic+.25*transient).reshape(200,samples,x.shape[-1])
        template[y] += .05*(x-template[y])
        template-=template.mean(axis=1,keepdims=True)
        observed=x-x.mean(axis=1,keepdims=True)
        repeated=lag_coordinates(template)
        noise=lag_coordinates(observed-template[y])
        grams=noise.swapaxes(1,2) @ noise/samples
        pos=repeated.reshape(40,5,samples,-1)
        contrasts=(pos-pos.mean(axis=1,keepdims=True)).reshape(repeated.shape)
        # A second signal scatter emphasizes the small between-position response
        # differences which are lost if all five fixation positions are averaged.
        sig=repeated.swapaxes(1,2) @ repeated/samples
        diff=contrasts.swapaxes(1,2) @ contrasts/samples
        self.groups=[]
        for region in range(4):
            flicker=np.flatnonzero(np.arange(40)%8//2==region)
            ids=(5*flicker[:,None]+np.arange(5)).ravel()
            center=FREQ[flicker].mean()
            def local(f):
                w=.20+.80*np.exp(-.5*((f-center)/1.5)**2)
                return w/w.sum()
            n=np.einsum('k,kij->ij',local(FREQ[y//5]),grams)
            weight=local(np.repeat(FREQ,5))
            total=np.einsum('k,kij->ij',weight,sig)
            delta=np.einsum('k,kij->ij',weight,diff)
            total += delta*(np.trace(total)/max(np.trace(delta),1e-10))
            n+= .02*np.trace(n)/len(n)*np.eye(len(n))
            val,axes=eigh(total,n)
            quality=np.maximum(val,1e-9)
            axes=(axes*np.sqrt(quality/(quality+.075))).astype(np.float32)
            tm=vectors(repeated[ids]@axes)
            shared=tm.reshape(len(flicker),5,-1).mean(axis=1)
            d=tm.reshape(len(flicker),5,-1)-shared[:,None,:]
            bias=(d*shared[:,None,:]+.5*d*d).sum(axis=2)
            self.groups.append(Group(ids,axes,tm,row_norm(tm),shared,
                                     vectors(d.reshape(tm.shape)),bias,row_norm(shared)**2))

    def scores(self,x):
        x=lag_coordinates(x-x.mean(axis=1,keepdims=True))
        out=np.empty((len(x),200),dtype=np.float32)
        position=np.empty_like(out)
        for region in self.groups:
            out[:,region.index],position[:,region.index]=region.scores(x)
        return out,position


class SpatialTemplates:
    """Fit on labelled calibration only, score unlabelled queries in any order."""
    def __init__(self,bands,labels,samples,width=1.5):
        self.samples = samples
        x=epochs(bands, self.samples)
        y=np.asarray(labels)
        if (y.shape!=(x.shape[1],) or y.dtype.kind not in "iu" or len(np.unique(y))!=len(y)
                or y.min()<0 or y.max()>=200 or len(np.unique(y%5))!=5):
            raise ValueError("Expected distinct target labels covering all five positions")
        self.bands=[Band(v,y,width) for v in x]

    def components(self,bands):
        x=epochs(bands, self.samples)
        total=np.zeros((x.shape[1],200),np.float32)
        pos=np.zeros_like(total)
        for i,reader in enumerate(self.bands):
            corr,delta=reader.scores(x[i])
            w=(i+1.)**-1.7+.25
            total+=w*corr*np.abs(corr)
            pos+=w*delta*np.abs(corr)
        return total,pos

    def scores(self,bands):
        return self.components(bands)[0]
