"""Compute the S1 curve using the frozen decoder on a second host."""
import argparse
import json
import platform
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version

from run_curve import run_part, sha, write_json
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source","raw","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--jobs",type=int,default=12)
    args=parser.parse_args()
    source=args.source.resolve()
    output=args.output.resolve()
    sys.path.insert(0,str(source))
    import experiment
    import baseline
    cfg=experiment.CFG
    deps={key:version(key) for key in cfg["dependencies"]}
    if deps!=cfg["dependencies"] or sha(args.raw)!=cfg["input_npy_sha256"]:
        raise ValueError("S1 dependencies or nine-channel input differ")
    bank_dir=output/"cache"/"S1"
    bank_dir.mkdir(parents=True,exist_ok=True)
    x=np.load(args.raw,allow_pickle=False)
    if x.shape!=(200,18,9,185) or x.dtype!=np.float32 or not np.isfinite(x).all():
        raise ValueError("Unexpected S1 trial layout")
    srcfiles=[source/f for f in ("baseline.py","experiment.py","migration.py","config.json")]
    srcfiles.extend((source/"source").glob("*.py"))
    protocol=dict(subject="S1",input_sha256=sha(args.raw),source_sha256={p.relative_to(source).as_posix():sha(p) for p in srcfiles},
                  curve_runner_sha256=sha(Path(__file__).with_name("run_curve.py")),s1_runner_sha256=sha(Path(__file__)),
                  python=sys.version,architecture=platform.machine(),dependencies=deps,
                  repeats=list(range(2,18)),windows_samples=[125,50],blocks=18,jobs=args.jobs)
    marker=output/"s1_protocol.json"
    if marker.exists() and json.loads(marker.read_text(encoding="utf-8"))!=protocol:
        raise ValueError("Different protocol in existing output")
    write_json(marker,protocol)
    for name,arr in zip(["raw"]+[f"band{i}" for i in range(1,6)],[x]+baseline.prepare_bands(x)):
        np.save(bank_dir/(name+".npy"),arr,allow_pickle=False)
    order=[2,17,3,4,5,6,7,8,9,10,11,12,13,14,15,16]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs=[pool.submit(run_part,source,output,1,w,n,k,k+1) for k in range(18) for n in order for w in (125,50)]
        for i,future in enumerate(as_completed(jobs),1):
            future.result()
            if i%32==0:
                print(f"{i}/576 S1 paired folds",flush=True)
    print("Completed all 576 S1 folds",flush=True)


if __name__=="__main__":
    main()
