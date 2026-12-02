"""Align transient sensor covariances using one observed trial and the calibration block."""
import numpy as np
from scipy.signal import butter, sosfiltfilt

BANDS={"wide":((4,80),),"hf":((55,90),),"ends":((4,7),(55,90)),"diag":((4,80),)}


def covariance(x,limits,diag):
    bank=[]
    for low,high in limits:
        sos=butter(3,(low,high),fs=250,btype="bandpass",output="sos")
        v=sosfiltfilt(sos,x,axis=1)
        v-=v.mean(1,keepdims=True)
        c=v.swapaxes(1,2)@v
        d=c.shape[-1]
        if diag:
            c=np.eye(d)[None]*c
        c=c/np.maximum(c.trace(axis1=1,axis2=2)[:,None,None]/d,1e-20)
        bank.append(.95*c+.05*np.eye(d))
    return np.mean(bank,axis=0)
