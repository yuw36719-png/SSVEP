"""Rebuild the 17-block decoder from the official offline EEG recordings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[variable]="1"

import h5py
import numpy as np
from scipy import io, signal
from scipy.optimize import minimize
from scipy.special import logsumexp

from asymmetric_nine.cache import coefficients
from asymmetric_nine.correction import apply_personalization, correction_features
from .model import RepeatDecoder, SingleRepeat, build_donors, configuration


HERE=Path(__file__).resolve().parent
CONDITIONS={"left9_05":("left9",.5),"left9_02":("left9",.2),"mixed21_05":("mixed21",.5)}
DONORS=(2,3,4,5)
DEVELOPMENT=(1,2,3,4,5)
EVALUATION=tuple(range(6,16))
BLOCKS=tuple(range(18))
TARGETS=np.arange(200)
RIDGE=.10


def sha256(path):
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def official_hashes():
    manifest=HERE.parent/"ssvep200_validation"/"inputs.sha256"
    return {Path(name).name:digest for digest,name in
            (line.split("  ",1) for line in manifest.read_text("utf8").splitlines())}


def read_prefix(official,subject,cfg):
    path=official/f"S{subject}.mat"
    if sha256(path)!=official_hashes()[path.name]:
        raise ValueError(f"Unexpected official MAT checksum for {path.name}")
    rows=np.asarray(cfg.rows)-1
    if h5py.is_hdf5(path):
        with h5py.File(path,"r") as h:
            data=h["data250Hz"]
            if data.shape!=(18,200,185,66) or data.dtype!=np.float32:
                raise ValueError(f"Unexpected HDF5 axes or dtype in {path.name}")
            prefix=data[:,:,:cfg.prefix,rows].transpose(1,0,3,2)
    else:
        data=io.loadmat(path,variable_names=["data250Hz"])["data250Hz"]
        if data.shape!=(66,185,200,18) or data.dtype!=np.float32:
            raise ValueError(f"Unexpected MATLAB axes or dtype in {path.name}")
        prefix=data[rows,:cfg.prefix].transpose(2,3,0,1)
    if not np.isfinite(prefix).all():
        raise ValueError(f"Nonfinite EEG within the observation prefix in {path.name}")
    return np.ascontiguousarray(prefix)


def filtered(prefix,spec):
    b,a,pad=spec
    if not pad<prefix.shape[-1]:
        raise ValueError("Filter pad exceeds the acquired prefix")
    return signal.filtfilt(b,a,prefix.astype(np.float64,copy=False),axis=-1,padtype="odd",padlen=pad)


def holder(prefix):
    return np.pad(prefix,[(0,0)]*(prefix.ndim-1)+[(0,185-prefix.shape[-1])],mode="edge")


@lru_cache(maxsize=1)
def donor_assets(official,condition):
    cfg=configuration(*CONDITIONS[condition])
    means=np.empty((5,len(DONORS),200,cfg.samples,len(cfg.rows)),np.float64)
    for d,subject in enumerate(DONORS):
        raw=read_prefix(official,subject,cfg)
        for band,spec in enumerate(coefficients()):
            # A chunk retains all 18 physical blocks for each donor/target.
            for start in range(0,200,10):
                sl=slice(start,start+10)
                window=np.ascontiguousarray(filtered(raw[sl],spec))[...,35:cfg.prefix]
                means[band,d,sl]=window.mean(axis=1).swapaxes(1,2)
    return build_donors(cfg,means)


def subject_blocks(official,subject,cfg):
    prefix=read_prefix(official,subject,cfg)
    raw=np.ascontiguousarray(holder(prefix.swapaxes(0,1)))
    banks=np.empty((5,*raw.shape),np.float64)
    for b in BLOCKS:
        for band,spec in enumerate(coefficients()):
            banks[band,b]=holder(filtered(prefix[:,b],spec))
    return raw,banks


def load_weights(condition,cfg):
    root=HERE/"weights"/condition
    outer,inner=[json.loads((root/f"{key}.json").read_bytes()) for key in ("outer","inner")]
    if (tuple(outer["rows"])!=tuple(cfg.rows) or tuple(inner["rows"])!=tuple(cfg.rows)
        or any((w["prefix_samples"],w["decision_samples"])!=(cfg.prefix,cfg.samples) for w in (outer,inner))
        or tuple(outer["development_subjects"])!=DEVELOPMENT or tuple(outer["donor_subjects"])!=DONORS
        or tuple(inner["development"])!=DEVELOPMENT or outer["calibration_blocks"]!=17
        or outer["calibration_trials"]!=3400 or outer["strength"]!=.5):
        raise ValueError(f"Inconsistent weights for {condition}")
    return outer,inner["full"]


def retained_mean(blocks,indices):
    total=blocks[indices[0]].copy()
    for b in indices[1:]:
        total+=blocks[b]
    total/=len(indices)
    return total


def score_queries(reader,raw,bands,block,seed):
    # Physical target order is restored only after independently scoring the shuffled queries.
    order=np.random.default_rng(seed+block).permutation(200)
    joint=reader.scores(raw[block,order],np.stack([band[block,order] for band in bands]))
    if joint.shape!=(200,200) or not np.isfinite(joint).all():
        raise ValueError(f"Invalid joint scores for physical block {block+1}")
    return joint[np.argsort(order)]


def inner_grid(cfg,raw,bands,donors,weight,tests):
    grid={k:{} for k in tests}
    for first,second in combinations(BLOCKS,2):
        directions=[(held,validation) for held,validation in ((first,second),(second,first)) if held in grid]
        if not directions:
            continue
        train=tuple(b for b in BLOCKS if b not in (first,second))
        reader=SingleRepeat(cfg,retained_mean(raw,train),
                            np.stack([retained_mean(band,train) for band in bands]),TARGETS,donors,weight)
        for held,validation in directions:
            joint=score_queries(reader,raw,bands,validation,94109)
            grid[held][validation]=joint.reshape(200,40,5)[TARGETS,TARGETS//5]
    return grid


def correction_from_inner(locations):
    if locations.shape!=(17,200,5) or not np.isfinite(locations).all():
        raise ValueError("Expected all 17 inner validation blocks")
    scores=np.asarray(locations,np.float64).reshape(-1,5)
    features=correction_features(scores)
    positions=np.tile(TARGETS%5,17)
    idx=np.arange(len(positions))

    def loss(weights):
        adjusted=scores+features@weights.reshape(6,5)
        lp=adjusted-logsumexp(adjusted,axis=1,keepdims=True)
        err=np.exp(lp)
        err[idx,positions]-=1
        gradient=(features.T@err/len(scores)).ravel()+RIDGE*weights
        return -lp[idx,positions].mean()+.5*RIDGE*(weights@weights),gradient

    fit=minimize(loss,np.zeros(30),jac=True,method="L-BFGS-B",options={"maxiter":120,"ftol":1e-10})
    if not fit.success:
        raise RuntimeError(f"Personal correction fit failed: {fit.message}")
    return fit.x.reshape(6,5).astype(np.float32)


def decisions(full,uncorrected):
    out={}
    for name,z in (("full",full),("uncorrected",uncorrected)):
        out[name]=z.argmax(1).astype(np.uint8)
        out[name+"_five"]=z.reshape(200,40,5)[TARGETS,TARGETS//5].argmax(1).astype(np.uint8)
    return out


def check_decisions(condition,subject,k,cfg,train,predictions):
    path=HERE/"results"/condition/f"S{subject:02d}.npz"
    with np.load(path,allow_pickle=False) as archive:
        if (int(archive["subject"])!=subject or tuple(archive["rows"])!=tuple(cfg.rows)
            or int(archive["test"][k])!=k or not np.array_equal(archive["train"][k],train)
            or (int(archive["prefix_samples"]),int(archive["decision_samples"]))!=(cfg.prefix,cfg.samples)):
            raise ValueError(f"Released split or montage mismatch in {path.name}")
        for name,pred in predictions.items():
            if not np.array_equal(pred,archive[name][k]):
                raise ValueError(f"Decision mismatch for {condition}/S{subject}/block {k+1}/{name}")


def replay_person(condition,official,output,subject,tests,check):
    cfg=configuration(*CONDITIONS[condition])
    outer,single=load_weights(condition,cfg)
    donors=donor_assets(official,condition)
    raw,banks=subject_blocks(official,subject,cfg)
    grid=inner_grid(cfg,raw,banks,donors,single,tests)
    target=output/condition
    target.mkdir(parents=True,exist_ok=True)
    for k in tests:
        train=np.delete(np.arange(18),k)
        inner=np.stack([grid[k][b] for b in train])
        coef=correction_from_inner(inner)
        decoder=RepeatDecoder(cfg,raw[train],np.stack([b[train] for b in banks]),donors,outer)
        joint=score_queries(decoder,raw,banks,k,12403)
        full=apply_personalization(joint,coef,.5)
        pred=decisions(full,joint)
        if check:
            check_decisions(condition,subject,k,cfg,train,pred)
        path=target/f"S{subject:02d}_b{k+1:02d}.npz"
        with NamedTemporaryFile(dir=target,prefix=path.stem+".",suffix=".partial",delete=False) as out:
            tmp=Path(out.name)
            np.savez_compressed(out,full=full,uncorrected=joint,inner=inner,coef=coef,subject=subject,test=k,
                train=train,rows=cfg.rows,donors=DONORS,decision_samples=cfg.samples,prefix_samples=cfg.prefix,
                target_labels=TARGETS,**{key+"_prediction":v for key,v in pred.items()})
        tmp.replace(path)
        print(f"{condition} S{subject:02d} block {k+1:02d}: {np.count_nonzero(pred['full']==TARGETS)}/200 -> {path}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--condition",choices=tuple(CONDITIONS),required=True)
    p.add_argument("--official",type=Path,required=True,help="Directory containing the original S2.mat to S15.mat")
    p.add_argument("--output",type=Path,required=True,help="Destination for reconstructed scores and predictions")
    p.add_argument("--subjects",type=int,nargs="+",choices=EVALUATION,default=EVALUATION)
    p.add_argument("--blocks",type=int,nargs="+",choices=range(1,19),default=tuple(range(1,19)),
                   help="One-based physical test block numbers, default all 18")
    p.add_argument("--jobs",type=int,default=1,help="Concurrent participants; each process holds its own donor and target data")
    p.add_argument("--check",action="store_true",help="Compare the four decision vectors with the released trial-level archive")
    a=p.parse_args()
    if a.jobs<1 or len(set(a.subjects))!=len(a.subjects) or len(set(a.blocks))!=len(a.blocks):
        p.error("Choose distinct subjects and blocks, and a positive worker count")
    args=(a.condition,a.official.resolve(),a.output.resolve())
    tests=tuple(sorted(b-1 for b in a.blocks))
    if a.jobs==1 or len(a.subjects)==1:
        for subject in a.subjects:
            replay_person(*args,subject,tests,a.check)
    else:
        with ProcessPoolExecutor(max_workers=min(a.jobs,len(a.subjects))) as pool:
            jobs=[pool.submit(replay_person,*args,s,tests,a.check) for s in a.subjects]
            for job in jobs:
                job.result()


if __name__=="__main__":
    main()
