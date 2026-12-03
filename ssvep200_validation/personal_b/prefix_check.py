"""Replay the frozen personal B update from independent 160-sample EEG prefixes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path

from run import SOURCE, ROOT, ROWS, calibration, sha
import numpy as np
from scipy import signal, stats
from baseline import BAND_LOW, FS
from personal_b import PersonalB, combine_scores

PEOPLE = tuple(range(2,16))
TARGET = np.arange(200)
KEYS = ("raw","band1","band2","band3","band4","band5")
OUT = Path(__file__).resolve().parent / "results/prefix"


def coefficients(low):
    wp = np.array([low,90]) / (FS/2.)
    ws = np.array([low-2,100]) / (FS/2.)
    order,limit = signal.cheb1ord(wp,ws,3,40)
    b,a = signal.cheby1(order,.5,limit,btype="bandpass")
    return b,a,3*(max(len(a),len(b))-1)


def transform(x, coeff):
    """Crop before any numeric processing, then pad from the last observable sample."""
    prefix = x[...,:160]
    if prefix.shape[-1]!=160 or not np.isfinite(prefix).all():
        raise ValueError("Require the first 160 observed samples")
    if coeff is not None:
        b,a,edge=coeff
        prefix = signal.filtfilt(b,a,prefix.astype(np.float64),axis=-1,padtype="odd",padlen=edge)
    return np.pad(prefix, [(0,0)]*(prefix.ndim-1)+[(0,25)],mode="edge")


def prefix_data(cache, verified_prefix, person):
    folder = cache/f"S{person}"
    origin = dict((Path(n).stem,h) for h,n in (line.split("  ",1) for line in
                  (ROOT/"ssvep200_validation/inputs.sha256").read_text().splitlines()))
    source = json.loads((folder/"cache.json").read_text(encoding="utf-8"))
    if source["input_sha256"]!=origin[f"S{person}"] or sha(folder/"raw.npy")!=source["arrays"]["raw"]:
        raise ValueError(f"Official raw identity mismatch for S{person}")
    raw=np.load(folder/"raw.npy",mmap_mode="r",allow_pickle=False)
    if raw.shape!=(200,18,9,185) or raw.dtype!=np.float32:
        raise ValueError("Wrong official nine-channel dimensions or dtype")
    result=[]
    for key,coeff in zip(KEYS,(None,*(coefficients(low) for low in BAND_LOW))):
        if verified_prefix is not None:
            array=np.load(verified_prefix/f"S{person}"/f"{key}.npy",mmap_mode="r",allow_pickle=False)
            if array.shape!=raw.shape or array.dtype!=(np.float32 if coeff is None else np.float64):
                raise ValueError("Malformed candidate prefix array")
        else:
            array=np.empty(raw.shape,dtype=np.float32 if coeff is None else np.float64)
        for start in range(0,200,10):
            sl=slice(start,start+10)
            value=transform(raw[sl],coeff)
            if verified_prefix is None:
                array[sl]=value
            elif not np.array_equal(array[sl],value):
                raise ValueError(f"Regenerated EEG differs: S{person} {key}, target {start+1}")
        example=np.array(raw[[0,199],[0,17]])
        changed=example.copy()
        changed[...,160:]=np.nan
        if (not np.array_equal(transform(example,coeff),transform(changed,coeff))
                or not np.array_equal(transform(example[:1],coeff),transform(changed,coeff)[:1])):
            raise ValueError("Future EEG or neighboring record changed a prefix transform")
        result.append(array)
    return result[0],result[1:]


def subject(task):
    cache,prefix,out,s=task
    raw,bands=prefix_data(cache,prefix,s)
    pred={method:[] for method in ("base","new","base_five","new_five")}
    for k in range(18):
        cal,bank=calibration(raw,bands,k)
        reader=PersonalB(cal,bank)
        if reader.choice["experts"]!=["spatial","topography"] or reader.choice["fraction"]!=.65:
            raise ValueError("Require the rule frozen on S1 before this sensitivity analysis")
        order=np.random.default_rng(381031+k).permutation(200)
        test = np.ascontiguousarray(raw[order,k])
        test_bands = np.stack([b[order,k] for b in bands])
        baseline=reader.base.scores(test,test_bands)
        extras={n:m.scores(test,test_bands) for n,m in reader.templates.items()}
        scores=combine_scores(baseline,extras,reader.choice)
        for name,data in (("base",baseline),("new",scores)):
            if data.shape!=(200,200) or not np.isfinite(data).all():
                raise ValueError("Malformed scores")
            sorted_scores=data[np.argsort(order)]
            pred[name].append(sorted_scores.argmax(1))
            pred[name+"_five"].append(sorted_scores.reshape(200,40,5)[TARGET,TARGET//5].argmax(1))
    saved={name:np.asarray(rows,dtype=np.uint8) for name,rows in pred.items()}
    if not np.array_equal(saved["base"]//5,saved["new"]//5):
        raise ValueError("Frozen reranker changed region")
    dest=out/"predictions"/f"S{s:02d}.npz"
    with dest.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,**saved,subject=s,train=(np.arange(18)[:,None]+[1,2])%18,
                            test=np.arange(18),channel_rows=ROWS,prefix_samples=160)
    dest.with_suffix(".tmp").replace(dest)
    return s


def write_table(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(out):
    rows=[]
    for s in PEOPLE:
        with np.load(out/"predictions"/f"S{s:02d}.npz",allow_pickle=False) as f:
            if (int(f["subject"])!=s or int(f["prefix_samples"])!=160 or tuple(f["channel_rows"])!=ROWS
                    or not np.array_equal(f["test"],np.arange(18))
                    or not np.array_equal(f["train"],(np.arange(18)[:,None]+[1,2])%18)):
                raise ValueError("Invalid archived metadata")
            for metric in ("joint_200","known_region_five","region"):
                values=[]
                for name in ("base","new"):
                    p=f[name+"_five"] if metric=="known_region_five" else f[name]
                    if p.shape!=(18,200):
                        raise ValueError("Invalid prediction shape")
                    correct=(p==TARGET%5 if metric=="known_region_five" else
                             p//5==TARGET//5 if metric=="region" else p==TARGET)
                    values.append(int(correct.sum()))
                rows.append(dict(subject=s,metric=metric,n=3600,base_correct=values[0],new_correct=values[1],
                                 base_pct=values[0]/36,new_pct=values[1]/36,delta_pp=(values[1]-values[0])/36))
    write_table(out/"subjects.csv",rows)
    groups=[]
    for m in ("joint_200","known_region_five","region"):
        rs=[row for row in rows if row["metric"]==m]
        diff=np.array([r["delta_pp"] for r in rs])
        radius=stats.t.ppf(.975,len(rs)-1)*diff.std(ddof=1)/np.sqrt(len(rs))
        base,new=(sum(r[key] for r in rs) for key in ("base_correct","new_correct"))
        groups.append(dict(metric=m,people=len(rs),n=3600*len(rs),base_correct=base,new_correct=new,
                           base_pct=base/(36*len(rs)),new_pct=new/(36*len(rs)),delta_pp=diff.mean(),
                           ci95_low_pp=diff.mean()-radius,ci95_high_pp=diff.mean()+radius,
                           improved=int((diff>0).sum()),tied=int((diff==0).sum()),worse=int((diff<0).sum())))
    write_table(out/"group.csv",groups)
    print(groups,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,help="Official whole-trial raw cache with verified MAT and array hashes")
    p.add_argument("--prefix-cache",type=Path,help="Verify existing prefix arrays exactly; otherwise rebuild in memory")
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--jobs",type=int,default=5)
    p.add_argument("--recount",action="store_true")
    a=p.parse_args()
    if a.recount:
        return summarize(a.out)
    if a.cache is None or a.jobs<1:
        p.error("--cache and a positive job count required")
    (a.out/"predictions").mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        fs=[pool.submit(subject,(a.cache,a.prefix_cache,a.out,s)) for s in PEOPLE]
        for completed in as_completed(fs):
            print(f"S{completed.result():02d} verified, all 18 folds",flush=True)
    record=dict(subjects=PEOPLE,decision_samples=125,latency_samples=35,prefix_samples=160,
                padded_length=185,channel_rows_one_based=ROWS,personal_trials=400,
                rule_sha256=sha(SOURCE/"personal_b_choice.json"),
                raw_sha256_checked=True,independently_filtered_arrays=len(PEOPLE)*6,
                physical_trials_checked=len(PEOPLE)*3600,future_nan_check_per_person_per_array=True,
                train="Next two cyclic physical blocks only; shuffled queries scored independently")
    (a.out/"verification.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    summarize(a.out)


if __name__=="__main__":
    main()

