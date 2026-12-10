from functools import lru_cache
import numpy as np
from scipy import linalg,signal

@lru_cache(maxsize=None)
def filt(j):
    lo=(6,14,22,30,38)[j]
    order,wn=signal.cheb1ord([lo,90],[lo-2,100],3,40,fs=250)
    sos=signal.cheby1(order,.5,wn,btype="bandpass",fs=250,output="sos")
    return sos,6*order

def _bases(samples):
    t=np.arange(1,samples+1)/250.
    freq=np.asarray([8+c+.2*r for r in range(5) for c in range(8)])
    angles=2*np.pi*freq[:,None,None]*t[None,:,None]*np.arange(1,6)
    z=np.empty((40,samples,10))
    z[:,:,::2],z[:,:,1::2]=np.sin(angles),np.cos(angles)
    z-=z.mean(axis=1,keepdims=True)
    return np.stack([np.linalg.qr(ref,mode="reduced")[0] for ref in z])

@lru_cache(None)
def temporal(w,j):
    # Exact finite-prefix zero-phase operator. A channel offset cancels in a
    # band-pass filter; subtract it explicitly before the float32 product.
    length=35+w
    sos,pad=filt(j)
    from scipy.signal import sosfiltfilt
    h=sosfiltfilt(sos,np.eye(length),axis=-1,padlen=min(pad,length-1))[:,15:]
    return np.ascontiguousarray(h,dtype="float32")

def wave(x,w,j):
    obs=x[...,:35+w]
    if obs.shape[-1]!=35+w:raise ValueError("incomplete prefix")
    return (obs-obs[...,:1])@temporal(w,j)

def lagged(y):
    t=y.shape[-1]
    ext=np.pad(y,[(0,0)]*(y.ndim-1)+[(0,4)])
    return np.concatenate([ext[...,i:i+t] for i in range(5)],axis=-2)

@lru_cache(None)
def bases(t):
    q=_bases(t).astype("float32")
    return q,np.ascontiguousarray(np.concatenate(list(q),axis=1))

def compile_model(v,means,q):
    n,d,t=means.shape;k=n//40
    v=np.ascontiguousarray(v,dtype="float32")
    m=v.T@means
    g=(m.reshape(40,k,v.shape[1],t)@q[:,None]).reshape(n,v.shape[1],10)
    additive=(g.reshape(40,k,v.shape[1],10)@q[:,None].swapaxes(-1,-2)).reshape(m.shape)
    norm=(m*m).sum((1,2))+(g*g).sum((1,2))
    return (v,np.ascontiguousarray((m+additive).reshape(n,-1)),norm)

def bandscore(x,m,qa):
    v,template,norm=m;shape=x.shape[:-2]
    z=v.T@x.reshape(-1,*x.shape[-2:])
    numer=z.reshape(len(z),-1)@template.T
    h=(z@qa).reshape(len(z),z.shape[1],40,10)
    den=(z*z).sum((1,2))[:,None]+(h*h).sum((1,3))
    return (numer/np.sqrt(np.maximum(np.repeat(den,len(norm)//40,axis=1)*norm,1e-18))).reshape(*shape,len(norm))

@lru_cache(None)
def design(w,j,neighbors):
    row,col=np.divmod(np.arange(40),8)
    fs=8+col+.2*row
    phi=(5*col+row)*.35*np.pi
    t=np.arange(35+w)/250
    # Shared transient envelope permits onset and sustained responses to differ.
    env=np.clip((t-.065)/.13,0,1)
    loc=[(0,0),(0,1),(0,-1),(1,0),(-1,0)] if neighbors else [(0,0)]
    res=[]
    for dr,dc in loc:
        rr=row+dr;cc=col+dc;ok=(rr>=0)&(rr<5)&(cc>=0)&(cc<8)
        ids=np.clip(rr*8+cc,0,39)
        z=(2*np.pi*fs[ids,None]*(t-.12)+phi[ids,None])[:,:,None]*np.arange(1,6)
        h=np.concatenate([np.cos(z),np.sin(z)],axis=2)
        a=np.concatenate([h*env[:,None],h*env[:,None]**2],axis=2)
        a*=ok[:,None,None]
        res.append(a)
    a=np.ascontiguousarray(np.concatenate(res,axis=2).swapaxes(1,2),"float32")
    # Templates are fitted in the same finite-prefix filtered space as the EEG.
    a=(a-a[...,:1])@temporal(w,j)
    a=np.ascontiguousarray(a.transpose(0,2,1))
    gram=a.swapaxes(1,2)@a
    weight=np.exp(-.5*((fs[:,None]-fs[None,:])/1.35)**2)
    weight/=weight.sum(1,keepdims=True)
    gram=(weight@gram.reshape(40,-1)).reshape(gram.shape)
    d=gram.shape[-1]
    gram+=.035*(gram.trace(axis1=1,axis2=2)/d)[:,None,None]*np.eye(d)
    solver=np.ascontiguousarray(np.linalg.solve(gram,a.swapaxes(1,2)).swapaxes(1,2),"float32")
    return a,weight.astype("float32"),solver

def smooth(mu,w,j,neighbors):
    n,c,t=mu.shape;k=n//40
    y=mu.reshape(40,k,c,t)
    common=y.mean(0)
    feat=(y-common).transpose(0,3,1,2).reshape(40,t,k*c)
    a,weight,solver=design(w,j,neighbors)
    cross=a.swapaxes(1,2)@feat
    avg=(weight@cross.reshape(40,-1)).reshape(cross.shape)
    recon=(solver@avg).reshape(40,t,k,c).transpose(0,2,3,1)
    return (common+recon).reshape(mu.shape)

def fit_band(x,s):
    b,n,d,t=x.shape;k=n//40
    assert n==40*k and t==s
    qs=_bases(s).astype("float32")
    means=x.mean(0)
    sw=np.zeros((d,d),dtype=float);sb=sw.copy()
    grand=np.zeros((d,2*t))
    for i,q in enumerate(qs):
        ids=slice(i*k,(i+1)*k)
        obs=x[:,ids]
        aug=np.concatenate((obs,(obs@q)@q.T),axis=-1)
        aug-=aug.mean(-1,keepdims=True)
        mu=aug.mean(0); residual=(aug-mu).transpose(2,0,1,3).reshape(d,-1)
        sw+=residual@residual.T
        aa=mu.transpose(1,0,2).reshape(d,-1)
        sb+=aa@aa.T;grand+=mu.sum(0)
    sw/=n*b;sb=sb/n-(grand/n)@(grand/n).T
    sw.flat[::d+1]+=max(1e-8,1e-4*sw.trace()/d)
    eig,v=linalg.eigh(sb,sw)
    v=v[:,-min(d//5,24):]
    # Euclidean normalization matches MATLAB's relative component convention.
    v=np.asarray(v/np.linalg.norm(v,axis=0),dtype="float32",order="C")
    m=v.T@means
    proj=np.empty_like(m);norm=np.empty(n,dtype="float32")
    for i,q in enumerate(qs):
        ids=slice(i*k,(i+1)*k);mq=m[ids]@q
        proj[ids]=m[ids]+mq@q.T
        norm[ids]=(m[ids]**2).sum((-1,-2))+(mq**2).sum((-1,-2))
    return v,proj.reshape(n,-1),norm,qs

def raw_filter(v,coef,w,j):
    n,r,t=coef.shape;c=v.shape[0]//5
    ct=(v@coef).reshape(n,5,c,t)
    res=np.zeros((n,c,t),dtype="float32")
    for lag in range(5):res[...,lag:]+=ct[:,lag,:,:t-lag]
    # Adjoint of (x-x_first)@H.
    raw=res@temporal(w,j).T
    raw[...,0]-=raw.sum(-1)
    return raw.reshape(n,-1)

def readouts(z,us,view,w,j,conditional,with_distance=False):
    u=view.T@z
    b,n,r,t=u.shape
    residual=u-u.mean(0)
    rc=residual.transpose(2,0,1,3).reshape(r,-1)
    e,p=linalg.eigh(rc@rc.T/rc.shape[1])
    ws=(p/np.sqrt(np.maximum(e,.03*e.mean()))).T.astype("float32")
    rr=ws@residual
    tf=rr.reshape(-1,t)
    e,p=linalg.eigh(tf.T@tf/len(tf))
    ix=e>.025*max(e.mean(),1e-12)
    wt=np.ascontiguousarray(p[:,ix]/np.sqrt(np.maximum(e[ix],.06*e.mean())),"float32")
    m=((ws@view.T@lagged(us))@wt).reshape(n,-1)
    rcode=(rr@wt).reshape(b*n,-1)
    cov=rcode.T@rcode/(n*(b-1));d=len(cov)
    cov*=.55;cov.flat[::d+1]+=.45*cov.trace()/(.55*d)
    k=n//40
    anchor=np.repeat(m.reshape(40,k,-1).mean(1),k,axis=0) if conditional else np.broadcast_to(m.mean(0),m.shape)
    weight=linalg.solve(cov,(m-anchor).T,assume_a="pos").T
    bias=np.sum(.5*(m+anchor)*weight,axis=1)
    coef=ws.T@weight.reshape(n,r,-1)@wt.T
    result=raw_filter(view,coef.astype("float32"),w,j),bias
    if with_distance:
        gram=(m-anchor)@weight.T
        diag=np.diag(gram)
        return (*result,.5*(diag[:,None]+diag[None,:]-gram-gram.T))
    return result

