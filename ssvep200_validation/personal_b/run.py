"""Build reproducible single-trial scores using only two complete personal calibration blocks."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib
import json
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "s1_200"
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(HERE.parent / "calibration_curve"))
import numpy as np
from run_curve import prepare_input, sha

ROWS = (22,28,29,30,32,33,34,60,64)
NAMES = {"spatial":("b_repeat_spatial","RepeatSpatial"), "field":("b_repeat_field","RepeatField"),
         "topography":("b_topography","PersonalTopography")}
WORK = ROOT.parent / "personal_b_work"
OUT = HERE / "results"


def load_data(cache, subject):
    folder = cache / f"S{subject}"
    arrays = [np.load(folder/f"{key}.npy",mmap_mode="r",allow_pickle=False)
              for key in ("raw","band1","band2","band3","band4","band5")]
    if any(a.shape != (200,18,9,185) for a in arrays):
        raise ValueError(f"Invalid EEG shape for S{subject}")
    return arrays[0],arrays[1:]


def calibration(raw, bands, k):
    train = [(k+1)%18,(k+2)%18]
    return (np.ascontiguousarray(raw[:,train].swapaxes(0,1)),
            np.stack([b[:,train].swapaxes(0,1) for b in bands]))


def model_class(name):
    module, cls = NAMES[name]
    return getattr(importlib.import_module(module),cls)


def fold_path(work, expert, subject, k):
    return work/expert/f"S{subject:02d}"/f"block{k+1:02d}.npz"


def check_cache(cache, people, data=None):
    actual = {Path(n).stem:h for h,n in (row.split("  ",1) for row in
              (ROOT/"ssvep200_validation/inputs.sha256").read_text().splitlines())}
    for s in people:
        folder = cache/f"S{s}"
        if data is not None:
            prepare_input({"channels_one_based":list(ROWS)},data/f"S{s}.mat",folder,actual[f"S{s}"])
        stamp = json.loads((folder/"cache.json").read_text(encoding="utf-8"))
        if stamp["input_sha256"] != actual[f"S{s}"] or any(
                sha(folder/f"{key}.npy")!=stamp["arrays"][key]
                for key in ("raw","band1","band2","band3","band4","band5")):
            raise ValueError(f"Official cache identity mismatch for S{s}")


def build(task):
    cache, work, expert, s, blocks = task
    raw,bands = load_data(cache,s)
    if expert=="baseline":
        import migration
        import baseline
        source_sha=sha(SOURCE/"migration.py")
    else:
        cls=model_class(expert)
        source_sha=sha(SOURCE/(NAMES[expert][0]+".py"))
    for k in blocks:
        train=[(k+1)%18,(k+2)%18]
        a,b=calibration(raw,bands,k)
        order=np.random.default_rng(220311+k).permutation(200)
        q=np.ascontiguousarray(raw[order,k])
        qb=np.stack([x[order,k] for x in bands])
        model=(migration.fit(a,b,"adapted",125) if expert=="baseline" else cls(a,b))
        scores=np.asarray(model.scores(q,qb))
        if scores.shape!=(200,200) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid {expert} scores for S{s} block {k}")
        if k==0:
            single=model.scores(q[:1],qb[:,:1])
            if (single.argmax()!=scores[0].argmax() or
                    not np.allclose(single,scores[:1],rtol=1e-4,atol=1e-4)):
                raise ValueError(f"{expert} query score depends on the batch")
        extra={}
        if expert=="baseline":
            extra["fb_tdca"]=baseline.tdca_scores(bands,train,[k],125)[0]
        f=fold_path(work,expert,s,k)
        f.parent.mkdir(parents=True,exist_ok=True)
        with f.with_suffix(".tmp").open("wb") as stream:
            np.savez(stream,scores=scores[np.argsort(order)].astype(np.float32),subject=s,
                     train=train,test=k,channel_rows=ROWS,source_sha256=source_sha,**extra)
        f.with_suffix(".tmp").replace(f)
    return s


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--data",type=Path,help="Optional official MAT directory to populate or verify cache")
    parser.add_argument("--work",type=Path,default=WORK)
    parser.add_argument("--stage",choices=("development","evaluation"),required=True)
    parser.add_argument("--expert",choices=(*NAMES,"baseline"),required=True)
    parser.add_argument("--jobs",type=int,default=4)
    args=parser.parse_args()
    if args.jobs<1:
        parser.error("Use a positive worker count")
    people=(1,) if args.stage=="development" else tuple(range(2,16))
    check_cache(args.cache,people,args.data)
    tasks=[(args.cache,args.work,args.expert,s,range(k,k+3)) for s in people for k in range(0,18,3)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures=[pool.submit(build,task) for task in tasks]
        for i,item in enumerate(as_completed(futures),1):
            item.result()
            if i%12==0 or i==len(tasks):
                print(f"{args.expert} {args.stage}: {3*i}/{3*len(tasks)} folds",flush=True)


if __name__=="__main__":
    main()

