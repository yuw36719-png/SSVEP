"""Recompute published curves and paired t intervals from the archived class predictions."""
import argparse
import csv
import io
import zipfile
from pathlib import Path

from summarize import ref_predictions
from run_curve import train_indices
import numpy as np
from scipy.stats import t


def records(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def check(path,repo):
    with np.load(path/"predictions.npz",allow_pickle=False) as packed:
        for key,coords in dict(subject=range(1,16),calibrations=range(2,18),window_samples=(125,50),
                               test_block=range(1,19),true_target=range(1,201),method=("B","FB-TDCA")).items():
            np.testing.assert_array_equal(packed[key],list(coords))
        pred = packed["predictions"]
    if pred.shape != (15,16,2,18,200,2) or pred.min()<1 or pred.max()>200:
        raise ValueError("Invalid prediction tensor")
    hits = (pred==np.arange(1,201)[:,None]).sum(axis=4)
    accuracy = hits.sum(axis=3)/36
    rows = records(path/"folds.csv")
    seen = set()
    for r in rows:
        key = (int(r["subject"][1:])-1,int(r["repeats"])-2,{.5:0,.2:1}[float(r["window_s"])],int(r["test_block"])-1)
        if key in seen or int(r["trials"])!=200:
            raise ValueError("Invalid fold table")
        seen.add(key)
        np.testing.assert_array_equal(hits[key], [int(r["b_correct"]),int(r["fb_correct"])])
    if len(seen)!=8640:
        raise ValueError("Missing fold")
    seen.clear()
    for r in records(path/"subjects.csv"):
        key = (int(r["subject"][1:])-1,int(r["repeats"])-2,{.5:0,.2:1}[float(r["window_s"])])
        if key in seen or int(r["trials"])!=3600:
            raise ValueError("Invalid subject table")
        seen.add(key)
        np.testing.assert_allclose(accuracy[key],[float(r["b_acc_pct"]),float(r["fb_acc_pct"])],atol=1e-10,rtol=0)
    if len(seen)!=480:
        raise ValueError("Missing subject point")
    seen.clear()
    for r in records(path/"group.csv"):
        key = (int(r["repeats"])-2,{.5:0,.2:1}[float(r["window_s"])])
        if key in seen or int(r["subjects"])!=14:
            raise ValueError("Invalid group table")
        seen.add(key)
        values = accuracy[1:,key[0],key[1],:]
        d = values[:,0]-values[:,1]
        mean = d.mean()
        half = t.ppf(.975,13)*d.std(ddof=1)/np.sqrt(14)
        simultaneous = t.ppf(1-.05/64,13)*d.std(ddof=1)/np.sqrt(14)
        calculated = [*values.mean(axis=0),mean,mean-half,mean+half,mean-simultaneous,mean+simultaneous]
        names = ("b_acc_pct","fb_acc_pct","diff_pp","point95_lo","point95_hi","sim95_lo","sim95_hi")
        np.testing.assert_allclose(calculated,[float(r[k]) for k in names],atol=1e-10,rtol=0)
        np.testing.assert_array_equal([(d>0).sum(),(d==0).sum(),(d<0).sum()],
                                      [int(r[k]) for k in ("subjects_won","subjects_tied","subjects_lost")])
    if len(seen)!=32:
        raise ValueError("Missing group point")
    archived = ref_predictions(repo)
    for (s,n,samples,k),expected in archived.items():
        np.testing.assert_array_equal(pred[s-1,n-2,{125:0,50:1}[samples],k],expected+1)
    print("Verified 1,728,000 paired decisions, 8,640 folds, 480 subject points, 32 group contrasts and 576 archived endpoint folds.")


def check_archive(path, archive_path, subject):
    if subject not in range(1,16):
        raise ValueError("Expected subject 1–15")
    with np.load(path/"predictions.npz",allow_pickle=False) as data:
        predictions=data["predictions"][subject-1]
    names=set()
    with zipfile.ZipFile(archive_path) as archive:
        for n in range(2,18):
            for wi,samples in enumerate((125,50)):
                for k in range(18):
                    name=f"S{subject}/n{n:02d}/T{samples:03d}_block{k+1:02d}.npz"
                    names.add(name)
                    with np.load(io.BytesIO(archive.read(name)),allow_pickle=False) as fold:
                        if (int(fold["subject"]),int(fold["samples"]),int(fold["test"]))!=(subject,samples,k+1):
                            raise ValueError("Incorrect score archive identity: "+name)
                        np.testing.assert_array_equal(fold["train"],train_indices(k,n)+1)
                        for mi,method in enumerate(("adapted","fb_tdca")):
                            scores=fold[method]
                            if scores.shape!=(200,200) or not np.isfinite(scores).all():
                                raise ValueError("Invalid score matrix: "+name)
                            np.testing.assert_array_equal(scores.argmax(axis=1)+1,predictions[n-2,wi,k,:,mi])
        if sorted(archive.namelist())!=sorted(names):
            raise ValueError("Missing, duplicated or unexpected folds")
    print(f"Verified S{subject} score ZIP: 576 folds, 1,152 class-score matrices.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--score-archive",type=Path)
    parser.add_argument("--subject",type=int,choices=range(1,16))
    args=parser.parse_args()
    if (args.score_archive is None)!=(args.subject is None):
        parser.error("Supply --subject and --score-archive together")
    check(args.results,args.repo)
    if args.score_archive is not None:
        check_archive(args.results,args.score_archive,args.subject)
