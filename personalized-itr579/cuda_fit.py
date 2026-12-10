import numpy as np
import torch as T
from scipy import linalg
from concurrent.futures import ThreadPoolExecutor
import operators as dec
from operators import design
T.set_num_threads(1)
T.set_float32_matmul_precision('highest')
pool=ThreadPoolExecutor(5)
WEIGHTS=np.arange(1,6)**-1.25+.25
def cuda(x):
    return T.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=T.float32)

def cpu(x):
    return x.detach().cpu().numpy()

def embed(x):
    t=x.shape[-1]
    ext=T.nn.functional.pad(x,(0,4))
    return T.cat([ext[...,k:k+t] for k in range(5)],-2)

def folds():
    outer=[np.array([i]) for i in range(18)]
    inner=list(np.array_split(np.arange(18),3))
    val=outer+inner
    train=[np.setdiff1d(np.arange(18),v) for v in val]
    weights=np.zeros((21,18),np.float32)
    for i,(u,v) in enumerate(zip(train,val)):
        assert len(u)==(17 if i<18 else 12) and not set(u)&set(v)
        weights[i,u]=1/len(u)
    return train,val,weights

TRAIN,VAL,W=folds()
def scatter(x):
    # One matrix for each physical block or each training-fold mean.
    # Split the 200 targets into 40 small matrix products and sum in double.
    b,n,d,t=x.shape
    a=x.reshape(b,40,n//40,d,t).transpose(2,3).reshape(b*40,d,-1)
    return (a@a.mT).reshape(b,40,d,d).double().sum(1)

def augmented(z,q):
    b,n,d,t=z.shape
    a=z.reshape(b,40,n//40,d,t)
    h=(a@q[:,None])@q[:,None].mT
    g=T.cat([z,h.reshape_as(z)],-1)
    return g-g.mean(-1,keepdim=True)

def eig(pair):
    b,w=pair
    w.flat[::331]+=max(1.e-8,1.e-4*w.trace()/330)
    _,v=linalg.eigh(b,w,subset_by_index=[306,329],check_finite=False)
    return (v/np.linalg.norm(v,axis=0)).T.astype('float32')

def whiten(a,temporal=False):
    e,p=linalg.eigh(a,check_finite=False)
    ix=e>.025*max(e.mean(),1e-12) if temporal else np.ones(len(e),bool)
    return p[:,ix]/np.sqrt(np.maximum(e[ix],(.06 if temporal else .03)*e.mean()))

def smooth(mu,w,j):
    a,wt,solver=map(cuda,design(w,j,True))
    b,n,c,t=mu.shape
    y=mu.view(b,40,n//40,c,t)
    common=y.mean(1,keepdim=True)
    feat=(y-common).flatten(2,3).transpose(-1,-2)
    cross=a.mT@feat
    avg=(wt@cross.flatten(2)).view_as(cross)
    rec=(solver@avg).transpose(-1,-2).reshape_as(y)
    return .55*mu+.45*(common+rec).reshape_as(mu)

def spatial(z,mu,q,weights):
    # S_w = mean(class second moment) - second moment of class means.
    # The holdout coefficients are exactly zero. Blockwise statistics never
    # combine trials before separating the training blocks.
    n=mu.size(1)
    sec=T.cat([scatter(augmented(chunk,q)) for chunk in z.split(3)])
    means=[]; centers=[]
    for chunk in mu.split(3):
        a=augmented(embed(chunk),q)
        means.append(scatter(a))
        g=a.double().mean(1)
        centers.append(g@g.mT)
    moment=T.cat(means)/n
    sb=moment-T.cat(centers)
    sw=(weights.double()@sec.flatten(1)).reshape_as(moment)/n-moment
    aa,bb=cpu(sb),cpu(sw)
    return [pool.submit(eig,(b,w)) for b,w in zip(aa,bb)]

def whiten_batch(x,temporal):
    bases=list(pool.map(lambda a:whiten(a,temporal),cpu(x)))
    dims=np.array([t.shape[1] for t in bases])
    r=dims.max()
    data=np.zeros((len(bases),x.shape[-1],r),np.float32)
    for i,p in enumerate(bases):data[i,:,:p.shape[1]]=p
    return cuda(data),cuda(dims)

def gauss(u,tr,te,m):
    # u: folds x 18 x targets x 12 x time. Fit exclusively on tr.
    b,k=tr.shape
    n=u.size(2);t=u.size(-1)
    row=T.arange(b,device=u.device)[:,None]
    res=u[row,tr]
    res-=res.mean(1,keepdim=True)
    rc=res.transpose(1,3).reshape(b,12,-1)
    ws,_=whiten_batch((rc@rc.mT)/rc.shape[-1],False)
    rr=(ws.mT[:,None]@res.reshape(b,-1,12,t))
    tf=rr.reshape(b,-1,t)
    wt,sizes=whiten_batch((tf.mT@tf)/tf.shape[1],True)
    code=(rr@wt[:,None]).reshape(b,k*n,-1)
    cov=code.mT@code/(n*(k-1))
    eye=cov.diagonal(dim1=-2,dim2=-1)
    ridge=.45*eye.sum(1)/(12*sizes)
    cov*=.55
    eye+=ridge[:,None]
    means=(ws.mT[:,None]@m[:,:,-12:]@wt[:,None]).flatten(2)
    anchor=means.mean(1,keepdim=True)
    # Padded time modes are zero in the RHS, query and residual.
    chol,flag=T.linalg.cholesky_ex(cov)
    coef=T.cholesky_solve((means-anchor).mT,chol).mT
    bias=(.5*(means+anchor)*coef).sum(-1)
    y=u[row,te].reshape(b,-1,12,t)
    query=(ws.mT[:,None]@y@wt[:,None]).flatten(2)
    return query@coef.mT-bias[:,None],flag

def band(x,w,j,q,qa,weights):
    y=x@cuda(dec.temporal(w,j))
    z=embed(y)
    mu=(weights@y.flatten(1)).reshape(21,*y.shape[1:])
    futures=spatial(z,mu,q,weights)
    m=smooth(mu,w,j)
    t,n=y.size(-1),y.size(1)
    # Batched channels, shared only for data-independent application of filters.
    flat=z.movedim(2,0).reshape(330,-1)
    v=cuda(np.stack([f.result() for f in futures]))
    u=(v[:,-12:].reshape(-1,330)@flat).reshape(21,12,18,n,t).permute(0,2,3,1,4)
    del flat
    out=[]; flags=[]
    for start,end in [(0,6),(6,12),(12,18),(18,21)]:
        ss=slice(start,end);b=end-start
        tr=T.as_tensor(np.stack(TRAIN[ss]),device='cuda')
        te=T.as_tensor(np.stack(VAL[ss]),device='cuda')
        vm=v[ss,None]@embed(m[ss])
        mh=vm.reshape(b,40,n//40,24,t)@q[:,None]
        aug=vm+(mh@q[:,None].mT).reshape_as(vm)
        norm=vm.square().sum((-2,-1))+mh.square().sum((-2,-1)).view(b,n)
        query=v[ss,None]@z[te].reshape(b,-1,330,t)
        num=query.flatten(2)@aug.flatten(2).mT
        h=(query@qa).view(b,-1,24,40,10)
        den=query.square().sum((-1,-2))[:,:,None]+h.square().sum((2,4))
        r=num/(den.repeat_interleave(n//40,-1)*norm[:,None]).clamp_min(1e-18).sqrt()
        g,flag=gauss(u[ss],tr,te,vm)
        flags.append(flag)
        out.append((20*r*r.abs()+.5*g/sum(WEIGHTS)).reshape(-1,n,n))
    return T.cat(out),T.cat(flags)

@T.inference_mode()
def window(x,ms):
    w=ms//4
    q,qa=map(cuda,dec.bases(w+20))
    weights=cuda(W)
    prefix=x[...,:35+w]-x[...,:1]
    total=0.; flags=[]
    for j,gw in enumerate(WEIGHTS):
        score,flag=band(prefix,w,j,q,qa,weights)
        total=total+float(gw)*score
        flags.append(flag)
    out=cpu(total)
    assert not T.cat(flags).any().item() and np.isfinite(out).all()
    return out[:18],out[18:]

@T.inference_mode()
def model(x,ms):
    w=ms//4
    prefix=x[...,:35+w]-x[...,:1]
    y=prefix@cuda(dec.temporal(w,0))
    weights=cuda(W)
    mu=(weights@y.flatten(1)).reshape(21,*y.shape[1:])
    t=y.size(-1)
    z=embed(y)
    sec=T.cat([scatter(chunk) for chunk in z.split(3)])
    moments=[];within=[]
    for m in mu.split(3):
        moments.append(scatter(embed(m)))
        g=m.view(len(m),40,5,66,t)
        residual=(g-g.mean(2,keepdim=True)).reshape_as(m)
        within.append(scatter(embed(residual)))
    aa=cpu(T.cat(within)/200)
    bb=cpu(((weights.double()@sec.flatten(1)).view(21,330,330)-T.cat(moments))/200)
    jobs=[pool.submit(eig,(b,s)) for b,s in zip(aa,bb)]
    # Partial pooling of the within-patch response over all 40 codes.
    g=mu.view(21,40,5,66,t)
    m=(.74*g+.26*(g.mean(2,keepdim=True)+g.mean(1,keepdim=True)-g.mean((1,2),keepdim=True))).reshape_as(mu)
    flat=z.movedim(2,0).reshape(330,-1)
    v=cuda(np.stack([a.result()[-12:] for a in jobs]))
    u=(v.reshape(-1,330)@flat).reshape(21,12,18,200,t).permute(0,2,3,1,4)
    del flat,z
    out=[]
    for a,b in [(0,6),(6,12),(12,18),(18,21)]:
        s=slice(a,b)
        tr=T.as_tensor(np.stack(TRAIN[s]),device='cuda')
        te=T.as_tensor(np.stack(VAL[s]),device='cuda')
        logits,flag=gauss(u[s],tr,te,v[s,None]@embed(m[s]))
        assert not flag.any().item()
        out.append(logits.reshape(-1,200,200))
    res=cpu(T.cat(out))
    assert np.isfinite(res).all() and res.shape==(36,200,200)
    return res

LOOKS=[40,80,120,180,260]
def distance(u,tr,m):
    b,k=tr.shape
    n=u.size(2);t=u.size(-1)
    row=T.arange(b,device=u.device)[:,None]
    res=u[row,tr]
    res-=res.mean(1,keepdim=True)
    rc=res.transpose(1,3).reshape(b,12,-1)
    ws,_=whiten_batch((rc@rc.mT)/rc.shape[-1],False)
    rr=ws.mT[:,None]@res.reshape(b,-1,12,t)
    tf=rr.reshape(b,-1,t)
    wt,sizes=whiten_batch((tf.mT@tf)/tf.shape[1],True)
    code=(rr@wt[:,None]).reshape(b,k*n,-1)
    cov=code.mT@code/(n*(k-1))
    eye=cov.diagonal(dim1=-2,dim2=-1)
    ridge=.45*eye.sum(1)/(12*sizes)
    cov*=.55
    eye+=ridge[:,None]
    means=(ws.mT[:,None]@m[:,:,-12:]@wt[:,None]).flatten(2)
    means-=means.mean(1,keepdim=True)
    coef=T.cholesky_solve(means.mT,T.linalg.cholesky(cov))
    gram=means@coef
    diag=gram.diagonal(dim1=-2,dim2=-1)
    return .5*(diag[:,:,None]+diag[:,None,:]-gram-gram.mT)

@T.inference_mode()
def build(x,ms):
    w=ms//4
    q=cuda(dec.bases(w+20)[0])
    x=x[...,:35+w]-x[...,:1]
    weights=cuda(W)
    result=0.
    for j,gw in enumerate(WEIGHTS):
        y=x@cuda(dec.temporal(w,j))
        z=embed(y)
        mu=(weights@y.flatten(1)).reshape(21,*y.shape[1:])
        futures=spatial(z,mu,q,weights)
        m=smooth(mu,w,j)
        t,n=y.size(-1),y.size(1)
        flat=z.movedim(2,0).reshape(330,-1)
        v=cuda(np.stack([f.result() for f in futures]))
        u=(v[:,-12:].reshape(-1,330)@flat).reshape(21,12,18,n,t).permute(0,2,3,1,4)
        del flat
        out=[]
        for start,end in [(0,6),(6,12),(12,18),(18,21)]:
            ss=slice(start,end)
            tr=T.as_tensor(np.stack(TRAIN[ss]),device='cuda')
            vm=v[ss,None]@embed(m[ss])
            out.append(distance(u[ss],tr,vm))
        result=result+float(gw)*T.cat(out)/sum(WEIGHTS)
    a=cpu(result)
    assert np.isfinite(a).all() and np.allclose(a,a.transpose(0,2,1),atol=.0001)
    return a

