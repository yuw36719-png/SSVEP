"""Re-estimate all 270 individual menus from inner blocks and replay held-out data."""
import os
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import itertools,json,hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import xlogy
import model as m
ROOT=Path(__file__).resolve().parent
UNIFORM={'u'+''.join(map(str,c)):np.flatnonzero(np.isin(np.arange(200)%5,c))
         for k in range(1,6) for c in itertools.combinations(range(5),k)}
CALIBRATE=('u0','u1','u4','u02','u13','u013','u01234')
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(source,sid,part):
    xs=[];vs=[];dist=[]
    for ms in m.MS:
        with np.load(source/f'S{sid:02d}'/f'{ms}.npz') as f:
            assert int(f['sid'])==sid and int(f['ms'])==ms
            w=f['weights'];assert w.shape==(21,18)
            for i,row in enumerate(w):
                exc=[i] if i<18 else range(6*(i-18),6*(i-17))
                assert np.array_equal(np.flatnonzero(row==0),exc)
                np.testing.assert_allclose(row[row!=0],1/(18-len(exc)))
            xs.append(f['global_'+part]);vs.append(f['local_'+part])
            if part=='inner' and 'dist' in f:
                assert ms in [40,80,120,180,260];dist.append(f['dist'])
    x=np.stack(xs);v=np.stack(vs)
    assert x.shape==v.shape==(25,18,200,200) and np.isfinite(x).all() and np.isfinite(v).all()
    if part=='inner': assert np.shape(dist)==(5,21,200,200)
    return x,m.normalized(x,v),np.asarray(dist)

def calibrate_group(sid,g,x,v,dist):
    candidates={**UNIFORM,**m.recipes(dist[:,18+g])}
    names=list(candidates)
    n=np.array([len(v) for v in candidates.values()])
    off=np.r_[0,n.cumsum()]
    feats=[];errors=[]
    for ids in candidates.values():
        y,z=m.features(x,ids)
        feats.append(z)
        errors.append(y!=np.arange(len(ids)))
    X=np.ascontiguousarray(np.concatenate(feats,2).swapaxes(0,1))
    E=np.ascontiguousarray(np.concatenate(errors,2).swapaxes(0,1))
    del feats,errors
    keep=np.repeat([s in CALIBRATE for s in names],n)
    ts=m.TIMES
    inputs=X[:,ts][:,:,keep].reshape(6,-1,X.shape[-1]).copy()
    targets=np.stack([E[:,ts],E[:,np.minimum(ts+4,24)]],-1)[:,:,keep].reshape(6,-1,2).astype('f')
    def train(exclude,d):
        ix=[i for i in range(6) if i not in exclude]
        return m.fit_risk(np.ascontiguousarray(inputs[ix,:,:d]).reshape(-1,d),targets[ix].reshape(-1,2))
    sc=np.zeros((6,len(n),len(m.Q),2))
    for i,j in itertools.combinations(range(6),2):
        w=train([i,j],20)
        for b,val in ((i,j),(j,i)):
            p,r=m.risks(X[val,...,:20],w)
            sc[b]+=m.summarize_inner(E[val],p,r,off)
    rows=[]
    trial=np.broadcast_to(np.arange(200),x.shape[:-1])
    L,A=m.representations(x,v,trial//5)
    for b in range(6):
        bid=g*6+b
        nv=n[:,None]
        utility=m.utility(sc[b,:,:,0],sc[b,:,:,1],nv*5,nv).mean(-1)
        utility[len(UNIFORM):]-=2.
        menu=names[int(utility.argmax())]
        ids=({**UNIFORM,**m.recipes(dist[:,bid])})[menu]
        valid=np.delete(np.arange(6),b)
        a,l,y=(q[ts][:,valid] for q in (A,L,trial%5))
        position=m.fit_position(a,l,y,a.shape[-1])
        rows.append(dict(sid=sid,block=bid+1,menu=menu,ids=(ids+1).tolist(),n=len(ids),
            inner_fit=(np.flatnonzero(np.arange(18)//6!=g)+1).tolist(),
            calibration=(6*g+valid+1).tolist(),outer_fit=(np.delete(np.arange(18),bid)+1).tolist(),
            risk=train([b],X.shape[-1]).tolist(),position=position))
    return rows

def calibrate(job):
    sid,source,out=job
    x,v,dist=read(source,sid,'inner')
    rows=[]
    for g in range(3):
        sl=slice(6*g,6*g+6)
        rows.extend(calibrate_group(sid,g,x[:,sl],v[:,sl],dist))
    p=out/'locks'/f'S{sid:02d}.json'
    p.write_text(json.dumps(rows,separators=(',',':')))
    print(f'locked S{sid:02d}',flush=True)
    return sha(p)

def replay(job):
    sid,source,out=job
    p=out/'locks'/f'S{sid:02d}.json'
    assert sha(p)==json.loads((out/'lock_hashes.json').read_text())[p.stem]
    x,v,_=read(source,sid,'outer')
    rows=[]
    for b,f in enumerate(json.loads(p.read_text())):
        assert f['sid']==sid and f['block']==b+1
        assert set(f['outer_fit'])==set(range(1,19))-{b+1}
        assert not set(f['calibration'])&set(f['inner_fit']) and set(f['inner_fit']+f['calibration'])==set(f['outer_fit'])
        ids=np.asarray(f['ids'])-1
        assert len(np.unique(ids))==f['n']==len(ids)
        z=x[:,b].copy()
        z[:,ids]=m.correct(x[:,b,ids],v[:,b,ids],ids,f['position'],.22,.8)
        y,A=m.features(z,ids)
        p,gain=m.risks(A,np.array(f['risk'],'f'))
        ok=gain<=np.float32(.05);ok[-1]=True
        ti=ok.argmax(0)
        idx=(ti,np.arange(len(ids)))
        rows.append(pd.DataFrame(dict(sid=sid,block=b+1,menu=f['menu'],n=len(ids),target=ids+1,
            pred=ids[y[idx]]+1,ms=m.MS[ti],risk=p[idx],criterion=gain[idx])))
    return pd.concat(rows,ignore_index=True)

def measure(t):
    n=t.n.to_numpy()
    e=(t.target!=t.pred).to_numpy()
    q=e.mean();ms=t.ms.mean()
    info=(np.log2(n)-e*np.log2(n-1)).mean()+(xlogy(q,q)+xlogy(1-q,1-q))/np.log(2)
    return dict(accuracy=1-q,ms=ms,itr=60000*info/(500+ms),wait140=60000*info/(640+ms),
                recorded_cycle=60*info,hits=int((~e).sum()),trials=len(t))

def summarize(t,out):
    subjects=[];folds=[]
    assert not t.duplicated(['sid','block','target']).any()
    for s,r in t.groupby('sid'):
        groups=r.groupby('block')
        assert len(groups)==18
        ns=groups.n.first()
        assert (ns==groups.size()).all()
        counts={int(n):int(freq) for n,freq in ns.value_counts().sort_index().items()}
        subjects.append(dict(sid=s,n_min=int(ns.min()),n_mean=ns.mean(),n_max=int(ns.max()),
                       n_by_fold=json.dumps(counts),**measure(r)))
        for b,rb in groups:
            assert rb.n.nunique()==1 and rb.menu.nunique()==1
            folds.append(dict(sid=s,block=b,menu=rb.menu.iloc[0],n=int(rb.n.iloc[0]),ids=' '.join(map(str,rb.target)),
                              **measure(rb)))
    pd.DataFrame(folds).to_csv(out/'folds.csv',index=False)
    subjects=pd.DataFrame(subjects)
    subjects.to_csv(out/'subjects.csv',index=False)
    summary={k:float(subjects[k].mean()) for k in ['accuracy','ms','itr','wait140','recorded_cycle','n_mean']}
    summary.update(hits=int(subjects.hits.sum()),trials=len(t),folds=len(folds),subjects=len(subjects))
    return summary
def run(source,out,workers,exact=True):
    (out/'locks').mkdir(exist_ok=True,parents=True)
    jobs=[(s,source,out) for s in range(1,16)]
    with ProcessPoolExecutor(workers) as pool:
        hashes=list(pool.map(calibrate,jobs))
        (out/'lock_hashes.json').write_text(json.dumps({f'S{s:02d}':v for s,v in enumerate(hashes,1)},indent=2))
        t=pd.concat(pool.map(replay,jobs),ignore_index=True)
    summary=summarize(t,out)
    t.to_csv(out/'trials.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    expected=json.loads((ROOT/'reference/historical_menus.json').read_text())
    computed=[]
    for s in range(1,16):
        computed.extend(json.loads((out/'locks'/f'S{s:02d}.json').read_text()))
    assert len(expected)==len(computed)==270
    ndiff=sum(any(a[k]!=b[k] for k in ['sid','block','menu','ids']) for a,b in zip(expected,computed))
    key=['sid','block','target']
    ref=pd.read_csv(ROOT/'reference/decisions.csv.gz')
    both=t.merge(ref,on=key,suffixes=('','_archive'),how='outer',indicator=True,validate='one_to_one')
    shared=both[both._merge=='both']
    result=dict(**summary,menu_differences=ndiff,unmatched_trial_keys=len(both)-len(shared),
                prediction_or_time_differences=int(((shared.pred!=shared.pred_archive)|(shared.ms!=shared.ms_archive)).sum()))
    compare=pd.read_csv(ROOT/'reference/summary.csv').set_index('arm').loc['fine_fused']
    result['itr_delta']=float(summary['itr']-compare.itr)
    (out/'verification.json').write_text(json.dumps(result,indent=2))
    if exact:
        assert not any(result[k] for k in ['menu_differences','unmatched_trial_keys','prediction_or_time_differences']),result
        assert abs(result['itr_delta'])<1e-7
    print(json.dumps(result,indent=2),flush=True)
    return result

