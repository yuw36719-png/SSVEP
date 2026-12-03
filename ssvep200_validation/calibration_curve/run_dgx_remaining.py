"""Complete the calibration grid on DGX using verified inputs and prior fold scores."""
import argparse
import csv
import json
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

from run_curve import read_scores, run_part, sha, write_json
import numpy as np


def link_checked(src, dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():
        if not dst.samefile(src) and sha(src)!=sha(dst):
            raise ValueError(f"Conflicting fold scores: {dst.name}")
    else:
        os.link(src,dst)


def prepare(root, output, src, input_meta):
    sys.path.insert(0,str(src))
    import baseline
    for s in range(1,16):
        name=f"S{s}"
        raw=root/"raw"/(name+".npy")
        if sha(raw)!=input_meta[name]["raw_sha256"]:
            raise ValueError(f"Selected EEG differs: {name}")
        cache=output/"cache"/name
        cache.mkdir(parents=True,exist_ok=True)
        link_checked(raw,cache/"raw.npy")
        manifest=cache/"filter_sha256.json"
        if manifest.exists():
            entries=json.loads(manifest.read_text())
            if all(sha(cache/n)==v for n,v in entries.items()) and len(entries)==5:
                continue
            raise ValueError(f"Damaged filter cache for {name}")
        hashes={}
        for i,b in enumerate(baseline.prepare_bands(np.load(raw,allow_pickle=False)),1):
            dest=cache/f"band{i}.npy"
            np.save(dest,b,allow_pickle=False)
            hashes[dest.name]=sha(dest)
        write_json(manifest,hashes)


def guard(source, root, output, subject):
    scratch=output/"guard"
    results=[]
    for samples in (125,50):
        run_part(source,scratch,subject,samples,2,0,1)
        rel=Path("scores")/f"S{subject}"/"n02"/f"T{samples:03d}_block01.npz"
        prior=read_scores(root/rel,subject,samples,2,0)
        new=read_scores(scratch/rel,subject,samples,2,0)
        for m,a,b in zip(("B","FB-TDCA"),prior,new):
            results.append(dict(subject=f"S{subject}",window_samples=samples,calibration=2,test_block=1,method=m,
                                changed_predictions=int((a.argmax(1)!=b.argmax(1)).sum()),
                                max_abs_score_difference=float(np.abs(a-b).max())))
    return results


def run(root,s1,jobs):
    root=root.resolve()
    source=root/"repo"/"s1_200"
    sys.path.insert(0,str(source))
    import experiment
    cfg=experiment.CFG
    deps={n:version(n) for n in cfg["dependencies"]}
    if deps!=cfg["dependencies"]:
        raise ValueError("Numerical environment differs")
    output=root/"experiment"
    output.mkdir(exist_ok=True)
    inputs=json.loads((root/"selected_inputs.json").read_text())
    source_input_sha={Path(name).stem:h for h,name in (line.split("  ",1) for line in
                      (root/"repo"/"ssvep200_validation"/"inputs.sha256").read_text().splitlines())}
    if {k:v["mat_sha256"] for k,v in inputs.items()}!=source_input_sha:
        raise ValueError("Official input fingerprint mismatch")
    sources=[source/f for f in ("config.json","baseline.py","experiment.py","migration.py")]+list((source/"source").glob("*.py"))
    code={p.relative_to(source).as_posix():sha(p) for p in sources}
    s1meta=json.loads((s1/"s1_protocol.json").read_text())
    if s1meta["source_sha256"]!=code or s1meta["curve_runner_sha256"]!=sha(Path(__file__).with_name("run_curve.py")):
        raise ValueError("Frozen S1 sources differ")
    prepare(root,output,source,inputs)
    seed=json.loads((root/"windows_finished.json").read_text())
    for item in seed:
        if sha(root/item["file"])!=item["sha256"]:
            raise ValueError(f"Damaged existing fold: {item['file']}")
    scratch=output/"guard"
    scratch.mkdir(exist_ok=True)
    if not (scratch/"cache").exists():
        (scratch/"cache").symlink_to(output/"cache",target_is_directory=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        guards=[pool.submit(guard,source,root,output,s) for s in range(2,16)]
        comparisons=[v for f in guards for v in f.result()]
    write_json(output/"cross_host_check.json",comparisons)
    if any(r["changed_predictions"] for r in comparisons):
        print("Host guard differs on trial decisions; inspect cross_host_check.json",flush=True)
        raise ValueError("Cross-host predictions differ")
    for item in seed:
        link_checked(root/item["file"],output/item["file"])
    for n in range(2,18):
        for w in (125,50):
            for k in range(18):
                rel=Path("scores")/"S1"/f"n{n:02d}"/f"T{w:03d}_block{k+1:02d}.npz"
                read_scores(s1/rel,1,w,n,k)
                link_checked(s1/rel,output/rel)
    with (output/"windows_completed_folds.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=["file","sha256"])
        writer.writeheader()
        writer.writerows(seed)
    provenance=dict(subjects=list(range(1,16)),development_subject=1,confirmation_subjects=list(range(2,16)),
                    calibration_repeats=list(range(2,18)),windows_samples=[125,50],methods=["adapted","fb_tdca"],
                    split="hold out physical block k; next n cyclic training blocks; n=17 sorted",
                    input_fingerprints=inputs,frozen_code_sha256=code,versions=deps,
                    dgx_python=sys.version.split()[0],dgx_machine=platform.machine(),windows_python="3.13.15",
                    completed_windows_folds=len(seed),completed_dgx_s1_folds=576,remaining_dgx_folds=8640-576-len(seed),
                    calibration_runner_sha256=sha(Path(__file__).with_name("run_curve.py")),
                    dgx_runner_sha256=sha(Path(__file__)),host_guard="14 validation subjects, both windows, test block 1, two calibration blocks",
                    uncertainty="paired t intervals in 14 subjects, plus simultaneous Bonferroni over all 32 window-budget comparisons")
    write_json(output/"protocol.json",provenance)
    print(f"Inputs and cross-host guard verified. {len(seed)} earlier Windows folds and 576 DGX S1 folds retained.",flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        pending=[]
        for n in (17,3,4,5,6,7,8,9,10,11,12,13,14,15,16,2):
            for k in range(0,18,2):
                for s in range(2,16):
                    for w in (125,50):
                        directory=output/"scores"/f"S{s}"/f"n{n:02d}"
                        if all((directory/f"T{w:03d}_block{j+1:02d}.npz").exists() for j in (k,k+1)):
                            continue
                        pending.append(pool.submit(run_part,source,output,s,w,n,k,k+2))
        for i,future in enumerate(as_completed(pending),1):
            future.result()
            if i%100==0:
                print(f"Completed {i}/{len(pending)} DGX work units",flush=True)
    print("All remaining fits complete on DGX.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--s1",type=Path,required=True)
    parser.add_argument("--jobs",type=int,default=16)
    args=parser.parse_args()
    run(args.workspace,args.s1,args.jobs)
