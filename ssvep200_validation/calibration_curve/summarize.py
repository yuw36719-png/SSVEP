"""Summarize all 8,640 paired folds and check previous endpoints trial by trial."""
import argparse
import csv
import itertools
from pathlib import Path

from run_curve import read_scores, write_json
import numpy as np
from scipy.stats import t


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def ref_predictions(reference):
    expected = {}
    for folder, n in (("two_calibrations",2), ("s1_17_calibrations",17)):
        path = reference/"ssvep200_validation"/folder/"predictions.csv"
        with path.open(encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                s = int(r.get("subject","S1")[1:])
                samples = int(250*float(r["window_s"]))
                k = int(r.get("block") or r["test_block"])-1
                y = int(r["target"])-1
                key = (s,n,samples,k)
                if key not in expected:
                    expected[key] = np.full((200,2),-1,dtype=int)
                if expected[key][y,0] != -1:
                    raise ValueError("Duplicate archived trial")
                expected[key][y] = [int(r["B"])-1,int(r["FB_TDCA"])-1]
    with np.load(reference/"s1_200"/"expected"/"trial_decisions.npz") as z:
        for samples in (125,50):
            pair = np.stack([z[f"limited_T{samples:03d}_{method}"][:,:,0]
                             for method in ("adapted","fb_tdca")],axis=-1)
            for k in range(18):
                expected[1,2,samples,k] = pair[k]
    if len(expected) != 576:
        raise ValueError("Incomplete reference points")
    return expected


def ranges(values):
    groups = []
    for _,group in itertools.groupby(enumerate(values), key=lambda item:item[1]-item[0]):
        items = [value for _,value in group]
        groups.append(str(items[0]) if len(items)==1 else f"{items[0]}–{items[-1]}")
    return ", ".join(groups)


def summarize(root, reference):
    dest = root/"results"
    dest.mkdir(exist_ok=True)
    gold = np.arange(200)
    expected = ref_predictions(reference)
    subjects, folds = [], []
    decisions = np.empty((15,16,2,18,200,2),dtype=np.uint8)
    for s in range(1,16):
        for n in range(2,18):
            for wi,samples in enumerate((125,50)):
                counts = []
                for k in range(18):
                    path = root/"scores"/f"S{s}"/f"n{n:02d}"/f"T{samples:03d}_block{k+1:02d}.npz"
                    b,fb = read_scores(path,s,samples,n,k)
                    pair = np.stack([b.argmax(1),fb.argmax(1)],axis=1)
                    key = (s,n,samples,k)
                    if key in expected and not np.array_equal(expected.pop(key),pair):
                        raise ValueError(f"Archived endpoint disagrees at {key}")
                    decisions[s-1,n-2,wi,k] = pair+1
                    correct = pair == gold[:,None]
                    hits = correct.sum(axis=0)
                    counts.append(hits)
                    folds.append(dict(subject=f"S{s}",repeats=n,window_s=samples/250,test_block=k+1,
                                      trials=200,b_correct=hits[0],fb_correct=hits[1]))
                array = np.array(counts)
                b,fb = (int(x) for x in array.sum(0))
                delta = array[:,0]-array[:,1]
                subjects.append(dict(subject=f"S{s}",repeats=n,window_s=samples/250,trials=3600,
                                     b_correct=b,fb_correct=fb,b_acc_pct=b/36,fb_acc_pct=fb/36,
                                     diff_pp=(b-fb)/36,blocks_won=int((delta>0).sum()),
                                     blocks_tied=int((delta==0).sum()),blocks_lost=int((delta<0).sum())))
    if expected or len(subjects)!=480 or len(folds)!=8640:
        raise ValueError("Incomplete grid or unchecked archived endpoints")
    accum = []
    flags = []
    for w in (.5,.2):
        for n in range(2,18):
            entries = [r for r in subjects if r["subject"]!="S1" and r["repeats"]==n and r["window_s"]==w]
            diff = np.array([r["diff_pp"] for r in entries])
            mean = float(diff.mean())
            se = diff.std(ddof=1)/np.sqrt(14)
            h = se*t.ppf(.975,13)
            sim = se*t.ppf(1-.05/(2*32),13)
            accum.append(dict(repeats=n,window_s=w,subjects=14,b_acc_pct=np.mean([r["b_acc_pct"] for r in entries]),
                              fb_acc_pct=np.mean([r["fb_acc_pct"] for r in entries]),diff_pp=mean,
                              point95_lo=mean-h,point95_hi=mean+h,sim95_lo=mean-sim,sim95_hi=mean+sim,
                              subjects_won=int((diff>0).sum()),subjects_tied=int((diff==0).sum()),
                              subjects_lost=int((diff<0).sum()),net_correct=sum(r["b_correct"]-r["fb_correct"] for r in entries)))
        rowset = [r for r in accum if r["window_s"]==w]
        s1 = [r for r in subjects if r["subject"]=="S1" and r["window_s"]==w]
        flags.append(dict(window_s=w,group_mean_B_higher=ranges([r["repeats"] for r in rowset if r["diff_pp"]>0]),
                          group_sim95_B_higher=ranges([r["repeats"] for r in rowset if r["sim95_lo"]>0]),
                          group_sim95_FB_higher=ranges([r["repeats"] for r in rowset if r["sim95_hi"]<0]),
                          group_sim95_contains_zero=ranges([r["repeats"] for r in rowset if r["sim95_lo"]<=0<=r["sim95_hi"]]),
                          s1_B_higher=ranges([r["repeats"] for r in s1 if r["diff_pp"]>0]),
                          s1_FB_higher=ranges([r["repeats"] for r in s1 if r["diff_pp"]<0])))
    write_csv(dest/"subjects.csv",subjects)
    write_csv(dest/"folds.csv",folds)
    write_csv(dest/"group.csv",accum)
    write_csv(dest/"advantage_ranges.csv",flags)
    np.savez_compressed(dest/"predictions.npz",predictions=decisions,
                        subject=np.arange(1,16),calibrations=np.arange(2,18),window_samples=[125,50],
                        test_block=np.arange(1,19),true_target=np.arange(1,201),method=["B","FB-TDCA"])
    write_json(dest/"verification.json",dict(folds=len(folds),subject_points=len(subjects),
               unique_physical_trials=15*3600,paired_trial_budget_window_rows=decisions.size//2,
               endpoint_folds_matched=576,endpoint_paired_predictions_matched=576*200))
    print(flags,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--repo",type=Path,required=True)
    args = parser.parse_args()
    summarize(args.output,args.repo)
