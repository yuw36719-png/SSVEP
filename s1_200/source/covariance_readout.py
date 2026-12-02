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


def transforms(ref,query,kind,strengths):
    a,u=np.linalg.eigh(ref)
    inv=(u*a**-.5)@u.T
    root=(u*a**.5)@u.T
    obs=covariance(query,BANDS[kind],kind=="diag")
    white=inv@obs@inv
    eig,vec=np.linalg.eigh((white+white.swapaxes(-1,-2))/2)
    eig=np.clip(eig,.12,8)
    for strength in strengths:
        adapt=inv@(vec*eig[:,None,:]**(-strength/2))@vec.swapaxes(1,2)@root
        yield strength,adapt

