"""Portable NumPy-only predictor for a latency model with a single scoring interval."""
import json
import numpy as np


def shifted_queries(x,limit):
    n,t,r=x.shape
    out=np.zeros((n,2*limit+1,t,r),dtype=x.dtype)
    for i,j in enumerate(range(-limit,limit+1)):
        if j==0:
            out[:,i]=x
        elif j>0:
            out[:,i,j:]=x[:,:-j]
            out[:,i,-1]+=x[:,-j:].sum(axis=1)
        else:
            out[:,i,:j]=x[:,-j:]
            out[:,i,0]+=x[:,:-j].sum(axis=1)
    return out.reshape(n*(2*limit+1),-1)


class Portable:

    def __init__(self,arrays):
        self.a=arrays
        self.meta=json.loads(str(arrays["spec"]))

    @classmethod
    def compile(cls,model,dtype="float32",channels=None):
        from subspace import filtered
        from data import CHANNELS
        cfg=model.cfg
        if cfg.segments!=1 or cfg.use_projection_norm or not hasattr(model,"lag_center"):
            raise ValueError("requires one segment, class-independent normalization and a response latency prior")
        meta={key:getattr(cfg,key) for key in ("lag","jitter","pooling","test_prior","uncertainty","bands","weight_power")}
        channels=list(CHANNELS if channels is None else channels)
        if len(channels)*(cfg.lag+1)!=model.regions[0][0].w.shape[0]:
            raise ValueError("channel list differs from the fitted montage")
        meta.update(groups=len(model.regions[0]),dtype=dtype,fs=250,shape=[160,len(channels)],channels=channels)
        arrays={"spec":np.asarray(json.dumps(meta)),"center":model.lag_center.astype(dtype)}
        for b,regions in enumerate(model.regions):
            arrays[f"filter{b}"]=filtered(np.eye(160),b).astype(dtype)
            for g,reg in enumerate(regions):
                key=f"{b}_{g}"
                arrays["ids"+key]=reg.ids
                arrays["spa"+key]=reg.w.astype(dtype)
                arrays["pat"+key]=np.ascontiguousarray(reg.pattern[:,cfg.jitter].reshape(reg.k,-1).T,dtype=dtype)
        return cls(arrays)

    def scores(self,raw):
        meta=self.meta
        x=np.asarray(raw,dtype=meta["dtype"])
        if x.ndim==2:
            x=x[None]
        if x.ndim!=3 or list(x.shape[1:])!=meta["shape"] or not np.isfinite(x).all():
            raise ValueError(f"expected finite observations of shape {meta['shape']} per trial")
        n=len(x)
        lag,jitter=meta["lag"],meta["jitter"]
        score=np.zeros((n,40,2*jitter+1),dtype=x.dtype)
        for b in range(meta["bands"]):
            y=self.a[f"filter{b}"] @ x
            p=np.concatenate([y[:,35-i:160-i] for i in range(lag+1)],axis=-1)
            weight=(b+1)**(-meta["weight_power"])+.25
            for g in range(meta["groups"]):
                key=f"{b}_{g}"
                ids=self.a["ids"+key]
                u=p @ self.a["spa"+key]
                norm=np.maximum(np.sqrt(np.einsum("ntr,ntr->n",u,u)),1e-10)
                corr=shifted_queries(u,jitter) @ self.a["pat"+key]
                corr=corr.reshape(n,2*jitter+1,len(ids)).transpose(0,2,1)/norm[:,None,None]
                score[:,ids]+=weight*corr*abs(corr)
        offset=np.arange(-jitter,jitter+1)-self.a["center"][:,None]
        if meta["uncertainty"]:
            around=np.exp(-.5*(offset/.6)**2)
            around/=around.sum(axis=1,keepdims=True)
        else:
            around=np.maximum(1-abs(offset),0)
        first=(score*around).sum(axis=-1)
        best=(score-meta["test_prior"]*(offset/max(jitter,1))**2).max(axis=-1)
        return (1-meta["pooling"])*first+meta["pooling"]*best
