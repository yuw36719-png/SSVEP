"""The development-only spectral proxy used in the electrode search."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib

import numpy as np
from scipy.signal.windows import tukey
from threadpoolctl import threadpool_limits
from s1_200.baseline import load_offline

ROOT = Path(__file__).resolve().parents[2]
FREQUENCIES = 8.0 + np.tile(np.arange(8), 5) + .2 * np.repeat(np.arange(5), 8)
SPARSE_TARGETS = np.sort((5 * np.argsort(FREQUENCIES)[2::5, None] + np.arange(5)).ravel())
FREQ_ROWS,FREQ_COLS=np.divmod(np.arange(40),8)
PHASE=(5*FREQ_COLS+FREQ_ROWS)*.35*np.pi
ANGLE=(2*np.pi*FREQUENCIES[:,None]*(np.arange(125)/250+.01)+PHASE[:,None])
BASIS=(np.exp(-1j*np.arange(1,7)[None,:,None]*ANGLE[:,None,:])*tukey(125,.35)/125).astype(np.complex64)


def spectra(path,rows):
    # Each calibration/query is cropped before any temporal transformation.
    x=load_offline(path,rows)[...,35:160].copy()
    x-=x.mean(-1,keepdims=True)
    x=x.reshape(40,5,18,len(rows),125).transpose(0,1,2,4,3)
    z=BASIS[:,None,None]@x
    values=np.concatenate((z.real,z.imag,abs(z)),axis=3)
    return values.reshape(200,18,18,len(rows))


def statistics(train,query,labels):
    g=labels//5
    scale=np.sqrt((train**2).mean(axis=(0,2),keepdims=True)).clip(min=1e-6)
    train=train/scale
    query=query/scale
    region=np.unique(g)
    width=1.6
    weight=np.exp(-.5*((FREQUENCIES[:,None]-FREQUENCIES[region])/width)**2)
    weight=(weight/weight.sum(1,keepdims=True)).astype(np.float32)
    raw=train.reshape(len(region),5,*train.shape[1:])
    means=(weight@raw.reshape(len(region),-1)).reshape(40,5,*raw.shape[2:])
    means[region]+=.06*(raw-means[region])
    residual=train-means[g,labels%5]
    residual=residual.reshape(-1,train.shape[-1])
    cov=(residual.T@residual)/len(residual)
    cov+=np.diag(.06*cov.diagonal()+1e-5)
    avg=means.mean(axis=1)
    own_group=np.arange(200)//5
    centered=means[own_group]-avg[own_group,None]
    q=2*(query-avg[own_group])[:,None]-centered
    pair=q.swapaxes(2,3)@centered
    return pair,cov


def accuracy(stats,covs,indices):
    i=np.asarray(indices)
    cov=covs[:,i[:,None],i]
    # Different electrode subsets have different noise metrics. No evaluation
    # participant or test block contributes to the within-fold covariance.
    inv=np.linalg.inv(cov).transpose(1,2,0)
    zz=stats[i[:,None],i]
    scores=np.einsum("ijf,ijfkp->fkp",inv,zz,optimize=False)
    hit=scores.argmax(axis=2)==np.arange(200)%5
    return int(hit[::2].sum()),int(hit[1::2].sum())



def check_eeg(official, table, config):
    rows = sorted({*config["anchors"], *(r for pair in config["paired_candidate_labels"] for r in pair[:2])})
    ids = {r:i for i,r in enumerate(rows)}
    manifest = (ROOT/"ssvep200_validation/inputs.sha256").read_text(encoding="utf-8")
    hashes = {Path(name).stem: sha for sha,name in (l.split("  ",1) for l in manifest.splitlines())}
    covariances = []
    stats = np.empty((len(rows),len(rows),60,200,5), np.float32)
    with threadpool_limits(limits=1):
        for subject in range(1,6):
            path = official/f"S{subject}.mat"
            with path.open("rb") as stream:
                assert hashlib.file_digest(stream,"sha256").hexdigest() == hashes[path.stem]
            values = spectra(path, rows)
            for k in config["test_blocks_zero_based"]:
                for targets in (np.arange(200), SPARSE_TARGETS):
                    pair,cov = statistics(values[targets,(k+1)%18],values[:,k],targets)
                    stats[:,:,len(covariances)] = pair.transpose(2,3,0,1)
                    covariances.append(cov)
        covs = np.stack(covariances)
        def count(subset):
            return accuracy(stats,covs,[ids[r] for r in subset])
        with ThreadPoolExecutor(max_workers=4) as pool:
            for subset, counts in zip(table,pool.map(count,table),strict=True):
                if counts != table[subset]:
                    raise ValueError(f"Proxy scores differ for {subset}: {counts} vs {table[subset]}")
    print(f"Verified all {len(table)} row subsets against S1–S5.")
