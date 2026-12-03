"""Evaluate the frozen B and FB-TDCA at each within-person calibration budget."""
import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
sys.dont_write_bytecode = True
import numpy as np


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, values):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def train_indices(k, n):
    train = (k + np.arange(1, n+1)) % 18
    return np.sort(train) if n == 17 else train


def prepare_input(config, path, cache, expected):
    import baseline
    cache.mkdir(parents=True, exist_ok=True)
    if sha(path) != expected:
        raise ValueError(f"Invalid official MAT checksum: {path.name}")
    files = ["raw"]+[f"band{i}" for i in range(1,6)]
    manifest = cache/"cache.json"
    if manifest.exists():
        record = json.loads(manifest.read_text(encoding="utf-8"))
        if record["input_sha256"] == expected and all(sha(cache/(f+".npy")) == record["arrays"][f] for f in files):
            return
        raise ValueError(f"Cache identity mismatch: {cache}")
    raw = baseline.load_offline(path,config["channels_one_based"])
    arrays = [raw]+baseline.prepare_bands(raw)
    hashes = {}
    for key,value in zip(files, arrays):
        dst = cache/(key+".npy")
        tmp = dst.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.save(f,value,allow_pickle=False)
        tmp.replace(dst)
        hashes[key] = sha(dst)
    write_json(manifest, dict(input_sha256=expected, arrays=hashes))


def read_scores(path, subject, samples, n, k):
    train = train_indices(k,n)
    with np.load(path, allow_pickle=False) as z:
        if (int(z["subject"]),int(z["samples"]),int(z["test"])) != (subject,samples,k+1) or not np.array_equal(z["train"],train+1):
            raise ValueError(f"Fold identity mismatch: {path}")
        data = [z[m] for m in ("adapted","fb_tdca")]
    if any(a.shape != (200,200) or not np.isfinite(a).all() for a in data):
        raise ValueError(f"Invalid scores: {path}")
    return data


def run_part(source, output, subject, samples, n, start, stop):
    sys.path.insert(0,str(source))
    import baseline
    import migration
    import experiment
    folder = output/"scores"/f"S{subject}"/f"n{n:02d}"
    folder.mkdir(parents=True,exist_ok=True)
    cache = output/"cache"/f"S{subject}"
    raw = np.load(cache/"raw.npy",mmap_mode="r")
    bands = [np.load(cache/f"band{i}.npy",mmap_mode="r") for i in range(1,6)]
    for k in range(start,stop):
        path = folder/f"T{samples:03d}_block{k+1:02d}.npz"
        if path.exists():
            read_scores(path,subject,samples,n,k)
            continue
        train = train_indices(k,n)
        if len(np.unique(train)) != n or k in train:
            raise ValueError("Invalid split")
        fb = baseline.tdca_scores(bands,train,[k],samples)[0]
        raw_train = np.ascontiguousarray(raw[:,train].transpose(1,0,2,3))
        bank_train = np.stack([b[:,train].transpose(1,0,2,3) for b in bands])
        model = migration.fit(raw_train,bank_train,"adapted",samples)
        order = np.random.default_rng(experiment.CFG["seed"] + samples*100 + k).permutation(200)
        score = model.scores(np.ascontiguousarray(raw[order,k]), np.stack([b[order,k] for b in bands]))
        b = score[np.argsort(order)]
        if any(v.shape != (200,200) or not np.isfinite(v).all() for v in (b,fb)):
            raise ValueError("Numerical failure")
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez_compressed(f,subject=subject,samples=samples,test=k+1,train=train+1,adapted=b,fb_tdca=fb)
        tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source","data","inputs","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--jobs",type=int,default=6)
    args = parser.parse_args()
    source, output = args.source.resolve(),args.output.resolve()
    sys.path.insert(0,str(source))
    import experiment
    cfg = experiment.CFG
    deps = {k:version(k) for k in cfg["dependencies"]}
    if deps != cfg["dependencies"]:
        raise ValueError("Frozen dependency mismatch")
    inputs = {Path(name).stem:digest for digest,name in (line.split("  ",1) for line in args.inputs.read_text(encoding="ascii").splitlines())}
    outfiles = [source/n for n in ("baseline.py","experiment.py","migration.py","config.json")]+list((source/"source").glob("*.py"))
    protocol = dict(subjects=list(range(1,16)),development_subject=1,confirmation_subjects=list(range(2,16)),
                    calibration_repeats=list(range(2,18)),windows_samples=[125,50],methods=["adapted","fb_tdca"],
                    split="hold out physical block k, train on next n cyclic blocks; n=17 sorted in author order",
                    inputs=inputs,versions=deps,code={p.relative_to(source).as_posix():sha(p) for p in outfiles},
                    runner_sha256=sha(Path(__file__)),uncertainty="paired participants S2-S15; individual pointwise t95 and simultaneous Bonferroni t95 over 32 window-budget comparisons")
    output.mkdir(parents=True,exist_ok=True)
    manifest = output/"protocol.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8"))!=protocol:
        raise ValueError("Previous run uses another protocol")
    write_json(manifest,protocol)
    for s in range(1,16):
        prepare_input(cfg,args.data/f"S{s}.mat",output/"cache"/f"S{s}",inputs[f"S{s}"])
    print("Verified all 15 MAT files and prepared five full-trial filter bands.",flush=True)
    # Interleave participants, windows and budgets. Each job owns unique output files.
    budgets = [2,17,4,8,12,3,5,6,7,9,10,11,13,14,15,16]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        pending = [pool.submit(run_part,source,output,s,w,n,k,k+3)
                   for n in budgets for k in range(0,18,3) for s in range(1,16) for w in (125,50)]
        total = 0
        for future in as_completed(pending):
            future.result()
            total += 3
            if total%90==0:
                print(f"{total}/8640 paired folds complete",flush=True)
    print("Complete: 8640 paired fits for 15 people.",flush=True)


if __name__=="__main__":
    main()
