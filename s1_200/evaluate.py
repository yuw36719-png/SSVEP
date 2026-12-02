"""Reconstruct all metrics and trial-level exports from held-out 200-way scores."""
import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
import numpy as np
from experiment import CFG, HERE, ROOT, blocks, digest, json_write, manifest
from migration import CFG as PERSONAL

LABEL = np.arange(200)
POS = ["right","down","left","up","center"]


def write_records(path, items):
    with path.open("w",newline="",encoding="utf-8-sig") as stream:
        out = csv.DictWriter(stream,fieldnames=list(items[0]))
        out.writeheader()
        out.writerows(items)


def confusion(true, predicted, n):
    return np.bincount(n*true.ravel()+predicted.ravel(), minlength=n*n).reshape(n,n)


def write_matrix(path, a, labels):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        out = csv.writer(stream)
        out.writerow(["true/predicted"]+list(labels))
        for label,row in zip(labels,a):
            out.writerow([label]+row.tolist())


def itr(p, seconds):
    b = math.log2(200.)
    if p:
        b += p*math.log2(p)
    if p < 1:
        b += (1-p)*math.log2((1-p)/199.)
    return 60*b/seconds


def extract(stage,samples,folder,out):
    keys = ["fb_tdca"] if stage == "anchor" else CFG["limited_methods"]
    fold_rows, trials = [], []
    all_pred = {m:[] for m in keys}
    oracle = {m:[] for m in keys}
    timer = {m:[] for m in keys}
    fit_time = {m:[] for m in keys}
    score_time = {m:[] for m in keys}
    for k in range(18):
        path = folder / ("T%03d_block%02d.npz" % (samples,k+1))
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if digest(path) != meta["scores_sha256"] or meta["test_block_one_based"] != k+1:
            raise ValueError("Fold integrity failed: "+str(path))
        if meta["train_blocks_one_based"] != (blocks(stage,k)+1).tolist():
            raise ValueError("Fold split mismatch")
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != set(keys):
                raise ValueError("Method set mismatch")
            for m in keys:
                s = data[m]
                if s.shape != (200,200) or not np.isfinite(s).all():
                    raise ValueError("Invalid held-out score")
                pred = s.argmax(1)
                diag = s.reshape(200,40,5)[LABEL,LABEL//5].argmax(1)
                row_time = meta["method_seconds"][m]
                elapsed = row_time.get("fit_and_predict",row_time.get("including_shared_fit"))
                train = row_time.get("fit")
                infer = row_time.get("predict",row_time.get("additional_predict_and_readout"))
                if m == "adapted_own_final":
                    train = meta["method_seconds"]["adapted"]["fit"]
                if train is not None: fit_time[m].append(train)
                if infer is not None: score_time[m].append(infer)
                timer[m].append(elapsed)
                all_pred[m].append(pred)
                oracle[m].append(diag)
                fold_rows.append(dict(stage=stage,samples=samples,method=m,block=k+1,
                                      train_blocks=" ".join(map(str,meta["train_blocks_one_based"])),n=200,
                                      correct=int((pred==LABEL).sum()),flicker_correct=int((pred//5==LABEL//5).sum()),
                                      oracle_position_correct=int((diag==LABEL%5).sum()),seconds=elapsed))
                for y in LABEL:
                    trials.append(dict(stage=stage,window_samples=samples,method=m,block=k+1,
                                       true_class=y+1,predicted_class=pred[y]+1,
                                       true_flicker=y//5+1,predicted_flicker=pred[y]//5+1,
                                       true_position=POS[y%5],predicted_position=POS[pred[y]%5],
                                       oracle_position=POS[diag[y]]))
    metrics = []
    gold = np.broadcast_to(LABEL,(18,200))
    pair_rows = []
    for m in keys:
        pred = np.stack(all_pred[m])
        diag = np.stack(oracle[m])
        cm = confusion(gold,pred,200)
        if not np.all(cm.sum(1)==18):
            raise ValueError("Missing or repeated class")
        stem = "%s_%03d_%s" % (stage,samples,m)
        write_matrix(out / "confusion" / (stem+"_200.csv"),cm,range(1,201))
        write_matrix(out / "confusion" / (stem+"_flicker40.csv"),confusion(gold//5,pred//5,40),range(1,41))
        write_matrix(out / "confusion" / (stem+"_position_oracle.csv"),confusion(gold%5,diag,5),POS)
        n = pred.size
        hits = int((pred==gold).sum())
        hitf = int((pred//5==gold//5).sum())
        p = hits/n
        assert hits == cm.trace() and hits <= hitf
        metrics.append(dict(stage=stage,window_s=samples/250,method=m,
                            n=n,correct=hits,acc_pct=100*p,
                            offline_itr_bit_min=itr(p,CFG["cue_seconds"]+samples/250),
                            window_only_bit_min=itr(p,samples/250),flicker_correct=hitf,
                            flicker_acc_pct=100*hitf/n,within_correct_flicker_pos_pct=100*hits/hitf,
                            oracle_pos_pct=100*(diag==gold%5).mean(),wrong_flicker=n-hitf,
                            correct_flicker_wrong_position=hitf-hits,
                            mean_fit_s=float(np.mean(fit_time[m])) if fit_time[m] else "",
                            mean_predict_200_s=float(np.mean(score_time[m])) if score_time[m] else "",
                            mean_fold_s=float(np.mean(timer[m])),sum_fold_s=sum(timer[m])))
    if "adapted" in keys:
        a = np.array(all_pred["adapted"]) == gold
        for m in (x for x in keys if x != "adapted"):
            b = np.array(all_pred[m]) == gold
            d = a.sum(1)-b.sum(1)
            pair_rows.append(dict(window_s=samples/250,method="adapted",versus=m,
                                  a_only=int((a&~b).sum()),b_only=int((b&~a).sum()),
                                  net_correct=int(d.sum()),difference_pp=100*float(d.sum())/3600,
                                  winning_blocks=int((d>0).sum()),tied_blocks=int((d==0).sum()),
                                  losing_blocks=int((d<0).sum()),per_block_net_hits=" ".join(map(str,d))))
    return metrics,fold_rows,trials,pair_rows


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--run",default="s1_v1")
    args = cli.parse_args()
    root = ROOT/args.run
    dest = root/"evaluation"
    dest.mkdir(exist_ok=True)
    (dest/"confusion").mkdir(exist_ok=True)
    containers = [],[],[],[]
    for stage in ("anchor","limited"):
        for t in CFG["windows_samples"]:
            for total,part in zip(containers,extract(stage,t,root/stage,dest)):
                total.extend(part)
    for fname,rows in zip(("metrics.csv","folds.csv","predictions.csv","paired.csv"),containers):
        write_records(dest/fname,rows)
    write_records(dest/"classes.csv",manifest())
    source_hashes = json.loads((HERE / "data" / "reference_sha256.json").read_text(encoding="utf-8"))
    json_write(dest/"method_settings.json",dict(personal=asdict(PERSONAL),
               center_and_support={"own":"zero/every reference from same class",
                 "original":"grand mean; Gaussian across frequencies with all 5 positions",
                 "adapted":"within-position mean; Gaussian among 40 same-position classes",
                 "adapted_own_final":"adapted calibration, center and spatial filters; self-only final coefficient"},
               source_sha256=source_hashes,
               summary_sha256=digest(Path(__file__)),config_sha256=digest(HERE/"config.json")))
    print((dest/"metrics.csv").read_text(encoding="utf-8-sig"))
    print((dest/"paired.csv").read_text(encoding="utf-8-sig"))


if __name__=="__main__":
    main()
