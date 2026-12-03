"""Select the within-region rule on S1, then apply it unchanged to the other 14 people."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path

from run import NAMES, OUT, ROWS, SOURCE, WORK, fold_path, sha
from personal_b import combine_scores
import numpy as np

CHOICE=SOURCE/"personal_b_choice.json"
EXPERTS=("field","spatial","topography")
FRACTIONS=(.35,.65,.85,1.)
TARGET=np.arange(200)


def load(work, name, s, k):
    p=fold_path(work,name,s,k)
    mod="migration" if name=="baseline" else NAMES[name][0]
    with np.load(p,allow_pickle=False) as z:
        if (int(z["subject"])!=s or int(z["test"])!=k or tuple(z["train"])!=((k+1)%18,(k+2)%18)
                or tuple(z["channel_rows"])!=ROWS or str(z["source_sha256"])!=sha(SOURCE/(mod+".py"))):
            raise ValueError(f"Unexpected fold or model identity at {p}")
        return (z["scores"],z["fb_tdca"]) if name=="baseline" else z["scores"]


def s1_select(work,out):
    out.mkdir(parents=True,exist_ok=True)
    records=[]
    for k in range(18):
        base,_=load(work,"baseline",1,k)
        scores={name:load(work,name,1,k) for name in EXPERTS}
        records.append((base,scores))
    options=[((),0.)]+[(names,ratio) for size in (1,2,3) for names in combinations(EXPERTS,size)
                        for ratio in FRACTIONS]
    results=[]
    total=3600
    for names,ratio in options:
        rule={"experts":names,"fraction":ratio}
        correct=top5=0
        blocks_won=0
        for base,scores in records:
            z=combine_scores(base,scores,rule)
            pred=z.argmax(1)
            if not np.array_equal(pred//5,base.argmax(1)//5):
                raise ValueError("The within-flicker rule changed the selected flicker")
            n=int((pred==TARGET).sum())
            correct+=n
            blocks_won+=int(n>int((base.argmax(1)==TARGET).sum()))
            top5+=int((z.reshape(200,40,5)[TARGET,TARGET//5].argmax(1)==TARGET%5).sum())
        results.append(dict(experts="+".join(names) or "original",fraction=ratio,trials=total,
                            joint_correct=correct,joint_percent=100*correct/total,
                            known_region_five_correct=top5,blocks_won=blocks_won))
    with (out/"s1_candidates.csv").open("w",encoding="utf8",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=results[0],lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    best=max(r["joint_correct"] for r in results)
    # Prefer fewer new template families and a smaller departure from B within 0.25 pp (9 trials).
    idx=next(i for i,r in enumerate(results) if r["joint_correct"]>=best-9)
    names,alpha=options[idx]
    choice=dict(experts=list(names),fraction=alpha,channels_one_based=ROWS,window_samples=125,
                personal_blocks=2,development_subject=1,development_trials=total,
                correct=results[idx]["joint_correct"],best_s1_correct=best,simpler_within_trials=9)
    CHOICE.write_text(json.dumps(choice,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(choice),flush=True)


def archive(work,out):
    rule=json.loads(CHOICE.read_text(encoding="utf-8"))
    folder=out/"predictions"
    folder.mkdir(parents=True,exist_ok=True)
    for s in range(1,16):
        result={key:[] for key in ("base","new","fb","base_five","new_five","fb_five")}
        for k in range(18):
            base,fb=load(work,"baseline",s,k)
            extras={name:load(work,name,s,k) for name in rule["experts"]}
            new=combine_scores(base,extras,rule)
            for name,scores in (("base",base),("fb",fb),("new",new)):
                result[name].append(scores.argmax(1))
                five=scores.reshape(200,40,5)[TARGET,TARGET//5]
                result[name+"_five"].append(five.argmax(1))
            if not np.array_equal(result["new"][-1]//5,result["base"][-1]//5):
                raise ValueError("Changed flicker prediction")
        path=folder/f"S{s:02d}.npz"
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f,**{n:np.asarray(v,np.uint8) for n,v in result.items()},
                                train=(np.arange(18)[:,None]+[1,2])%18,test=np.arange(18),
                                channel_rows=ROWS,subject=s)
        path.with_suffix(".tmp").replace(path)
    print("Archived S1 plus S2-S15, 18 folds each.",flush=True)


def ablate(work,out):
    """Remove one retained template family at a time with the mixing fraction frozen on S1."""
    rule=json.loads(CHOICE.read_text(encoding="utf-8"))
    if len(rule["experts"])<2:
        return
    configs=[dict(experts=[n],fraction=rule["fraction"]) for n in rule["experts"]]+[rule]
    rows=[]
    for s in range(2,16):
        totals={"+".join(c["experts"]):[0,0] for c in configs}
        for k in range(18):
            base,_=load(work,"baseline",s,k)
            evidence={n:load(work,n,s,k) for n in rule["experts"]}
            for cfg in configs:
                score=combine_scores(base,evidence,cfg)
                hits=totals["+".join(cfg["experts"])]
                hits[0]+=int((score.argmax(1)==TARGET).sum())
                hits[1]+=int((score.reshape(200,40,5)[TARGET,TARGET//5].argmax(1)==TARGET%5).sum())
        rows.extend(dict(subject=s,templates=key,joint_correct=a,known_region_five_correct=b,
                         trials=3600,fraction=rule["fraction"]) for key,(a,b) in totals.items())
    with (out/"template_ablation.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=WORK)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--stage",choices=("select","archive","ablate"),required=True)
    args=p.parse_args()
    {"select":s1_select, "archive":archive, "ablate":ablate}[args.stage](args.work,args.out)

