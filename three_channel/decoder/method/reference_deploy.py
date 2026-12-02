"""Portable, batched msSAME-TDCA with the same fitted templates as the authors."""
import numpy as np


class ReferencePredictor:

    def __init__(self,a):
        self.a=a

    def scores(self,raw):
        x=np.asarray(raw,dtype=self.a["q"].dtype)
        if x.ndim==2:
            x=x[None]
        n=len(x)
        t=125
        lag=int(self.a.get("lag",5))
        q=self.a["q"]
        out=np.zeros((n,40),dtype=x.dtype)
        for i in range(5):
            y=self.a[f"filter{i}"] @ x
            y=np.pad(y,((0,0),(0,lag),(0,0)))
            patch=np.concatenate([y[:,j:j+t] for j in range(lag+1)],axis=2)
            u=patch @ self.a[f"w{i}"]
            r=u.shape[-1]
            z=(u.transpose(0,2,1) @ q).reshape(n,r,40,-1)
            sums=u.sum(axis=2) @ self.a["mean_op"]
            power=(u*u).sum(axis=(1,2))[:,None]+(z*z).sum(axis=(1,3))-sums**2/(2*r*t)
            corr=(u.reshape(n,-1) @ self.a[f"g{i}"])/np.sqrt(np.maximum(power,1e-15))
            out+=((i+1)**-1.25+.25)*corr*abs(corr)
        return out[:,self.a["inverse_order"]]
