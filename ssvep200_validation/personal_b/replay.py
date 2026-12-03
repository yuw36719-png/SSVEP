"""Replay the frozen classifier from unlabelled single queries and shuffled labelled calibration."""
import argparse
import json
from pathlib import Path

from run import OUT, ROWS, calibration, load_data
from personal_b import PersonalB
import numpy as np


def run(cache,out):
    reports=[]
    for s,k in ((1,0),(6,7),(15,16)):
        raw,bands=load_data(cache,s)
        cal,cal_b=calibration(raw,bands,k)
        blocks=np.repeat([(k+1)%18,(k+2)%18],200)
        labels=np.tile(np.arange(200),2)
        rng=np.random.default_rng(20261203+s)
        mix=rng.permutation(400)
        m=PersonalB.from_labelled(cal.reshape(400,9,185)[mix],
                                  cal_b.reshape(5,400,9,185)[:,mix],labels[mix],blocks[mix])
        order=rng.permutation(200)
        q=raw[order,k]; qb=np.stack([v[order,k] for v in bands])
        score=m.scores(q,qb)
        expected=np.load(out/"predictions"/f"S{s:02d}.npz",allow_pickle=False)
        prediction=score.argmax(1)
        if (not np.array_equal(prediction,expected["new"][k,order]) or
                not np.array_equal(prediction//5,expected["base"][k,order]//5)):
            raise ValueError("Shuffled-calibration replay disagrees with stored output")
        error=0.
        for idx in (0,31,157):
            single=m.scores(q[idx:idx+1],qb[:,idx:idx+1])
            err=float(np.max(np.abs(single[0]-score[idx])))
            if single.argmax()!=prediction[idx] or not np.allclose(single[0],score[idx],atol=1e-4,rtol=1e-4):
                raise ValueError("One recorded query changed with batch size")
            error=max(error,err)
        reports.append(dict(subject=s,test_block_one_based=k+1,matched_200way=200,singletons=3,
                            max_absolute_score_difference=error))
        expected.close()
    out.joinpath("inference_replay.json").write_text(json.dumps(dict(rows=ROWS,
        per_person_calibration_trials=400,checks=reports),indent=2)+"\n",encoding="utf-8")
    print(reports)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    run(a.cache,a.out)

