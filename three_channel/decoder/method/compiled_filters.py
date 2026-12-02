"""Precompute the exact finite-window temporal filters for both enrolled neural readers."""
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt


class ResponseBank:
    def __init__(self):
        # Each column is one possible raw input impulse; only visible samples generate padding.
        raw=np.pad(np.eye(125),((35,0),(0,0)),mode="edge")
        ops=[]
        for low,high in ((5,75),(14,85),(25,90)):
            sos=butter(4,[low,high],fs=250,btype="bandpass",output="sos")
            ops.append(sosfiltfilt(sos,raw,axis=0)[35:])
        self.operators=np.ascontiguousarray(np.stack(ops))

    def single(self,x):
        if x.ndim!=2 or x.shape[0]!=125 or not np.isfinite(x).all():
            raise ValueError("expected a finite 125-by-channel physical trial")
        y=(self.operators@x).astype("f4")
        y-=y.mean(axis=-2,keepdims=True)
        y/=np.maximum(np.sqrt((y*y).mean(axis=(-2,-1),keepdims=True)),1e-12)
        return torch.from_numpy(np.ascontiguousarray(y.swapaxes(1,2)))[None,None]
