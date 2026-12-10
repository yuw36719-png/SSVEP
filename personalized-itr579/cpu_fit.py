"""Independent NumPy/SciPy implementation of the full 200-target EEG decoder."""
import numpy as np
from scipy import linalg
import operators as op
from raw_eeg import LOOKS
WEIGHTS=np.arange(1,6)**-1.25+.25
VAL=[np.array([i]) for i in range(18)]+list(np.array_split(np.arange(18),3))
TRAIN=[np.setdiff1d(np.arange(18),v) for v in VAL]
W=np.zeros((21,18),np.float32)
for k,tr in enumerate(TRAIN):W[k,tr]=1/len(tr)

def local_filter(z):
    b,n,d,t=z.shape
    mu=z.reshape(b,40,5,d,t).mean(0)
    diff=(mu-mu.mean(1,keepdims=True)).transpose(2,0,1,3).reshape(d,-1)
    between=(diff@diff.T).astype('d')/n
    within=np.zeros((d,d))
    for i in range(40):
        r=(z[:,5*i:5*i+5]-mu[i]).transpose(2,0,1,3).reshape(d,-1)
        within+=r@r.T
    within/=b*n
    within.flat[::d+1]+=max(1e-8,1e-4*within.trace()/d)
    _,v=linalg.eigh(between,within,subset_by_index=(d-12,d-1),check_finite=False)
    return (v/np.linalg.norm(v,axis=0)).astype('f')

def fold(eeg,ms,k):
    w=ms//4
    train=eeg[TRAIN[k],...,:35+w]
    query=eeg[VAL[k],...,:35+w]
    raw=(query-query[...,:1]).reshape(-1,66*(35+w))
    global_scores=0.;dist=0.
    for j,weight in enumerate(WEIGHTS):
        y=op.wave(train,w,j);z=op.lagged(y)
        v,_,_,q=op.fit_band(z,w+20)
        mu=y.mean(0)
        template=.55*mu+.45*op.smooth(mu,w,j,True)
        out=op.readouts(z,template,v[:,-12:],w,j,False,with_distance=ms in LOOKS)
        a,b=out[:2]
        if ms in LOOKS:dist+=weight*out[2]/WEIGHTS.sum()
        g=(raw@a.T-b).reshape(len(query),200,200)
        bank=op.compile_model(v,op.lagged(template),q)
        r=op.bandscore(op.lagged(op.wave(query,w,j)),bank,op.bases(w+20)[1])
        global_scores+=weight*(20*r*abs(r)+.5*g/WEIGHTS.sum())
        if j==0:
            mean=mu.reshape(40,5,66,-1)
            prior=mean.mean(1,keepdims=True)+mean.mean(0,keepdims=True)-mean.mean((0,1),keepdims=True)
            tmpl=(.74*mean+.26*prior).reshape(mu.shape)
            a,b=op.readouts(z,tmpl,local_filter(z),w,j,False)
            local_scores=(raw@a.T-b).reshape(len(query),200,200)
    return global_scores,local_scores,dist

def window(eeg,ms):
    pairs=[fold(eeg,ms,k) for k in range(21)]
    base=np.concatenate([p[0] for p in pairs])
    loc=np.concatenate([p[1] for p in pairs])
    extra={'dist':np.stack([p[2] for p in pairs])} if ms in LOOKS else {}
    return base[:18],base[18:],loc[:18],loc[18:],extra

