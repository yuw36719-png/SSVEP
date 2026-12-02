"""Give the same per-trial spatial correction to the upstream TDCA comparator."""
import numpy as np
from scipy.signal import sosfiltfilt
from reference import author_function


def compact_base(source,native_len,kind,f,lag,projection):
    env,tb=author_function(source,kind)
    latency=.14 if kind=="Benchmark" else .13
    delay=int(latency*250)
    end=.5+latency+.5+lag/250
    length=int(np.ceil(end*250)+1)-125
    pre=(tb.PreProcessing if kind=="Benchmark" else tb.PreProcessing_BETA)(".",.5,end,fs_down=250)
    p=projection.transpose(2,0,1)
    _,vec=np.linalg.eigh(p)
    q=vec[:,:,-10:]
    out=dict(q=np.ascontiguousarray(q.transpose(1,0,2)).reshape(125,-1),mean_op=(1+p.sum(axis=-1)).T,
             inverse_order=np.argsort(np.argsort(f)),lag=np.int64(lag))
    eye=np.pad(np.eye(native_len),((0,length-native_len),(0,0)),mode="edge")
    for b,lo in enumerate((5,14,22,30,38)):
        sos=pre._get_iir_sos_band([lo,90],[lo-2,92])
        out[f"filter{b}"]=sosfiltfilt(sos,eye,axis=0)[delay:delay+125]
    return out


def add_subband(params,b,w,mu,proj):
    # The upstream general eigensolver may promote the whole matrix when a
    # discarded low-eigenvalue pair is complex. Selected filters must be real.
    w=np.real_if_close(w,tol=1000)
    if np.iscomplexobj(w):
        raise ArithmeticError("selected TDCA filters have non-negligible imaginary components")
    target=mu.transpose(2,0,1)
    target=target-target.mean(axis=(1,2),keepdims=True)
    g=target[:,:,:125]+target[:,:,125:]@proj.transpose(2,0,1)
    g=g.transpose(0,2,1).reshape(40,-1)/np.linalg.norm(target.reshape(40,-1),axis=1)[:,None]
    params[f"g{b}"]=np.ascontiguousarray(g.T)
    params[f"w{b}"]=w
