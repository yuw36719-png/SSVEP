from pathlib import Path
import json,itertools
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,xlogy
P=json.loads((Path(__file__).resolve().parent/'protocol.json').read_text())
MS=np.arange(20,501,20)
TIMES=np.r_[0:10,11:25:2]
Q=np.asarray(P['thresholds'],'f')
PATCH=np.arange(200)//5
SAME=PATCH[:,None]==PATCH[None,:]
def basic_features(z,ids):
    """Time, [block,] query, rival. No labels or statistics pooled over queries."""
    n=len(ids)
    y=z.argmax(-1)
    best=np.take_along_axis(z,y[...,None],-1)[...,0]
    sd=np.maximum(z.std(-1),1.e-6)
    peak=(best-z.mean(-1))/sd
    np.put_along_axis(z,y[...,None],-np.inf,-1)
    alt=z.argmax(-1)
    second=np.take_along_axis(z,alt[...,None],-1)[...,0]
    gap=best-second
    mg=gap/sd
    z-=second[...,None]
    z/=2.5
    np.exp(z,out=z)
    crowd=np.log(z.sum(-1))
    same=ids[y]//5==ids[alt]//5
    center=ids[y]%5==4
    rival_center=ids[alt]%5==4
    prev=np.zeros_like(mg)
    prev[1:]=np.where(y[1:]==y[:-1],gap[:-1],-gap[:-1])
    agree=np.zeros_like(mg)
    agree[1:]=y[1:]==y[:-1]
    agree[2:]+=(y[2:]==y[:-2])
    t=np.broadcast_to(np.log(MS[:len(z)]/100).reshape((-1,)+(1,)*(y.ndim-1)),y.shape).astype('f')
    g=(gap/5).clip(0,4)
    a=mg.clip(0,2)
    d=np.log(sd/10)
    X=np.stack([np.ones_like(g),g,a,crowd,peak-2.5,t,t*t,d,same,center,rival_center,
           np.clip(prev/6,-2,2),agree*.5,np.full_like(g,np.log(n/80)),g*t,g*same,g*d,
           same*t,crowd*t,(peak-2.5)*t],axis=-1).astype('f')
    return y,X,mg,expit(crowd-gap/2.5)

def fit_risk(x,y):
    """Two penalized logistic regressions. Inputs from disjoint training blocks only."""
    reg=np.eye(x.shape[1],dtype='f')*22
    reg[0,0]=.1
    w=np.zeros((x.shape[1],2),'f')
    for j in range(2):
        a=w[:,j].copy()
        for _ in range(9):
            p=expit(x@a)
            delta=x.T@(y[:,j]-p)-reg@a
            h=x.T@(x*(p*(1-p))[:,None])+reg
            step=np.linalg.solve(h,delta)
            a+=step
            if abs(step).max()<.0002:break
        w[:,j]=a
    return w

def risks(X,w):
    pr=expit(X@w)
    now,later=pr[...,0],pr[...,1]
    return now,now-.65*np.minimum(now,later)

def energy(dist):
    # Keep cross-patch and same-patch rivals on a common calibrated scale.
    t=np.median(dist[:,~SAME],axis=1)/np.array([8.,10.,12.,15.,19.])
    h=np.exp(-dist/t[:,None,None])
    for m in h:np.fill_diagonal(m,0)
    return np.mean(h,0)

def order_menus(c):
    # Greedy drop followed by best single exchanges for a fixed N.
    active=np.ones(200,bool)
    load=c.sum(1)
    out={}
    for n in range(199,39,-1):
        i=np.argmax(np.where(active,load,-np.inf))
        active[i]=False;load-=c[:,i]
        if n not in P['sizes']:continue
        m=active.copy();w=load.copy()
        for _ in range(18):
            a=np.flatnonzero(m);b=np.flatnonzero(~m)
            diff=w[b][None,:]-w[a][:,None]-c[np.ix_(a,b)]
            i,j=np.unravel_index(diff.argmin(),diff.shape)
            if diff[i,j]>=-1.e-8:break
            m[a[i]]=False;m[b[j]]=True
            w+=c[:,b[j]]-c[:,a[i]]
        out['mix'+str(n)]=np.flatnonzero(m)
    return out

def recipes(dist):
    e=energy(dist)
    out=order_menus(e)
    # Compare vertical/horizontal opposition in each patch. Also admit a
    # different number of positions in each patch along a 1-2-4 path.
    k=np.arange(40)*5
    h=e[k,k+2];v=e[k+1,k+3]
    pairs=k[:,None]+np.where((v<=h)[:,None],np.array([1,3]),np.array([0,2]))
    out['pair80']=np.sort(pairs.ravel())
    clean=np.minimum(v,h)
    cost4=sum(e[k+a,k+b] for a,b in itertools.combinations(range(4),2))-clean
    for n in [40,48,56,64,72,80,88,96,104,112,120,128,136,144,152]:
        if n<=80:
            use=np.stack([k+4,k+4],1)
            ix=clean.argsort()[:n-40];use[ix]=pairs[ix]
            ids=np.unique(use)
        else:
            ix=cost4.argsort()[:(n-80)//2]
            ids=np.unique(np.r_[pairs.ravel(),(k[ix,None]+np.arange(4)).ravel()])
        assert len(ids)==n
        out['patch'+str(n)]=ids
    return out

def features(x,ids):
    z=np.ascontiguousarray(x[...,ids[:,None],ids])
    y,A,_,_=basic_features(z.copy(),ids)
    # Track the current leader's earlier support and earlier rivals.
    take=lambda a,i:np.take_along_axis(a,i[...,None],-1)[...,0]
    win=take(z,y)
    z2=z.copy()
    np.put_along_axis(z2,y[...,None],-np.inf,-1)
    alt=z2.argmax(-1)
    gap=win-take(z,alt)
    keep=np.zeros_like(gap)
    for i in range(1,len(gap)):keep[i]=np.where(y[i]==y[i-1],np.minimum(keep[i-1]+1,6),0)
    prior=np.zeros_like(z)
    for i in range(1,len(gap)):prior[i]=.58*prior[i-1]+.42*(z[i-1]-win[i-1,...,None])
    support=take(prior,y)
    hist=np.clip((support-take(prior,alt))/6,-2,2)
    relative=np.clip((support-prior.max(-1))/5,-3,0)
    dz=np.zeros_like(gap);back=np.zeros_like(gap)
    dz[1:]=(take(z[:-1],y[1:])-take(z[:-1],alt[1:]))
    back[2:]=(take(z[:-2],y[2:])-take(z[:-2],alt[2:]))
    slope=np.clip((gap-dz)/5,-2,2)
    flip=np.zeros_like(gap)
    flip[1:]=(y[1:]==alt[:-1])&(alt[1:]==y[:-1])
    # Relative evidence for this patch from all its off-menu targets, current look only.
    allz=x[...,ids,:].reshape(*y.shape,40,5)
    patch=ids[y]//5
    pool=allz.mean(-1)
    related=take(pool,patch)
    poolspread=np.maximum(pool.std(-1),1.e-5)
    patchpeak=((related-pool.mean(-1))/poolspread).clip(-3,5)-2
    patchdiff=((related-pool.max(-1))/poolspread).clip(-3,0)
    t=A[...,5];g=A[...,1];same=A[...,8]
    H=np.stack([hist,relative,keep/6,(dz/6).clip(-2,2),(back/7).clip(-2,2),
                slope,flip,hist*same,t*hist,g*relative,patchpeak,patchdiff,
                patchpeak*same,patchdiff*same,patchpeak*g],-1)
    return y,np.concatenate([A,H.astype('f')],axis=-1)

def summarize_inner(E,p,g,off):
    stop=g[...,None]<=Q
    stop[-1]=True
    times=stop.argmax(0)
    k=(times,np.arange(len(times))[:,None])
    a=np.stack([.35*(~E[k])+.65*(1-p[k]),MS[times]],axis=-1)
    return np.add.reduceat(a,off[:-1],axis=0)

def patch_values(x,idx):
    return np.take_along_axis(x,idx[...,None,None],axis=-2)[...,0,:]

def position(x,idx):
    # idx is true patch on training examples, predicted patch at inference.
    z=x.reshape(*x.shape[:-1],40,5)
    loc=patch_values(z,idx)
    L=(loc-loc.mean(-1,keepdims=True))/4
    mean=z.mean(-1)
    dev=mean.std(-1,keepdims=True).clip(1.e-5)
    glob=z.mean(-2)
    glob=(glob-glob.mean(-1,keepdims=True))/dev
    neigh=[]
    r=idx//8;c=idx%8
    for off,ok in [(1,c<7),(-1,c>0),(8,r<4),(-8,r>0)]:
        nn=patch_values(z,(idx+off).clip(0,39))
        neigh.append(np.where(ok,(nn.mean(-1)-mean.mean(-1))/dev[...,0],0))
    t=np.broadcast_to(np.log(MS[:len(x)].astype('f')/100).reshape((-1,)+(1,)*(idx.ndim-1)),idx.shape)
    scalars=np.stack([np.ones_like(t),t,*neigh],-1)
    scale=np.log(dev/10)
    shared=np.concatenate([L.clip(-3,3),glob.clip(-1,1)*3,scalars,L.clip(-3,3)*t[...,None],
                           ((scale-.45*t[...,None])*L).clip(-2,2)],-1)
    # Integrate scores of this same patch over prior observations, even on a switch.
    prev=np.zeros_like(z)
    for i in range(1,len(x)):prev[i]=.55*prev[i-1]+.45*z[i-1]
    lag=patch_values(prev,idx);lag=(lag-lag.mean(-1,keepdims=True))/4
    last=patch_values(np.concatenate((z[:1],z[:-1])),idx)
    last=(last-last.mean(-1,keepdims=True))/4
    slow=prev.mean(-2);slow=(slow-slow.mean(-1,keepdims=True))/dev
    full=np.concatenate([shared,lag.clip(-3,3),((last-L)).clip(-1.5,1.5),slow.clip(-1,1)*3],-1)
    return L,full

def normalized(x,v):
    # Trial-local scaling only. No batch or future statistics.
    return v*(x.std(-1,keepdims=True)/v.std(-1,keepdims=True).clip(1.e-6)).clip(.18,2.)

def representations(x,z,idx):
    L,A=position(x,idx)
    local=z.reshape(*z.shape[:-1],40,5)
    raw=patch_values(local,idx)
    B=(raw-raw.mean(-1,keepdims=True))/4
    mean=local.mean(-1)
    spread=mean.std(-1,keepdims=True).clip(1.e-5)
    common=local.mean(-2)
    common=(common-common.mean(-1,keepdims=True))/spread
    past=np.zeros_like(local)
    for i in range(1,len(local)):past[i]=.55*past[i-1]+.45*local[i-1]
    lag=patch_values(past,idx)
    lag=(lag-lag.mean(-1,keepdims=True))/4
    t=np.log(MS[:len(x)].astype('f')/100).reshape((-1,)+(1,)*idx.ndim)
    B=B.clip(-3,3)
    extra=np.concatenate([B,(B-L).clip(-2,2),B*t,(lag-B).clip(-2,2),common.clip(-1,1)*3],-1)
    return L,np.concatenate([A,extra],-1)

def fit_position(A,L,Y,d):
    # Shrink adjustments towards the original Gaussian ranks, not towards a uniform decoder.
    X=np.ascontiguousarray(A[...,:d].reshape(-1,d),dtype='d')
    Z=L.reshape(-1,5).astype('d')*(4/3)
    y=Y.ravel()
    ix=np.arange(len(y))
    def loss(w):
        h=Z+X@w.reshape(d,5)
        h-=h.max(1,keepdims=True)
        e=np.exp(h);tot=e.sum(1)
        obj=(np.log(tot)-h[ix,y]).sum()+75.*(w@w)
        r=e/tot[:,None];r[ix,y]-=1
        return obj,(X.T@r).ravel()+150*w
    opt=minimize(loss,np.zeros(d*5),jac=True,method='L-BFGS-B',options={'ftol':1.e-8,'maxiter':200})
    assert opt.success and np.isfinite(opt.fun),opt.message
    return opt.x.reshape(d,5).tolist()

def correct(x,v,ids,w,eta,alpha):
    # The two full score vectors first choose a patch. Re-ranking changes only its available positions.
    mix=(1-eta)*x+eta*v
    if alpha==0:return mix
    top=ids[mix[...,ids].argmax(-1)]//5
    L,A=representations(x,v,top)
    candidates=top[...,None]*5+np.arange(5)
    allow=np.zeros(200,bool);allow[ids]=True
    prior=np.take_along_axis(mix,candidates,-1)
    fitted=4*L+3*(A@np.asarray(w,'f'))
    new=(1-alpha)*prior+alpha*fitted
    new+=mix[...,ids].max(-1,keepdims=True)-np.where(allow[candidates],new,-np.inf).max(-1,keepdims=True)
    np.put_along_axis(mix,candidates,np.where(allow[candidates],new,prior),-1)
    return mix

def utility(hits,wait,num,n):
    p=hits/num
    value=np.log2(n)+(xlogy(p,p)+xlogy(1-p,(1-p)/(n-1)))/np.log(2)
    return 60000*value/(500+wait/num)

