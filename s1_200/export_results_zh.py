"""Export Chinese scores and per-trial factorial decisions from the saved S1 experiment."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STUDY = HERE
METHODS = {
    "fb_tdca": "目标论文 FB-TDCA（本项目复现）",
    "own": "个人谐波回归（仅本类）",
    "original": "直接迁移 A",
    "adapted": "适配迁移 B",
    "adapted_own_final": "固定 B 校准和空间滤波，末次谐波系数限本类",
}
FACTORS = ("按位置校准对齐", "按位置计算公共波形", "末次仅同位置跨频借用")
POS = np.array(["右", "下", "左", "上", "中"])
TRUE = np.arange(200)
KEYS = ["".join(bits) for bits in itertools.product("01", repeat=3)]
WINDOWS = (125, 50)
HEADER = ("实验阶段 方法 方法键 E按位置校准 M按位置公共波 K末次同位置供体 被试 导数 目标数 窗长秒 "
          "每类每折校准数 每折校准试次 测试块数 唯一测试试次 目标正确数 目标准确率_% "
          "方块正确数 方块准确率_% 已知真方块时位置正确数 已知真方块时位置准确率_% "
          "含0.5秒提示的离线ITR_bit每分钟 仅计窗长的理论ITR_bit每分钟 "
          "平均每折耗时_秒 耗时口径 成绩来源").split()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(rows)


def throughput(correct, total, seconds):
    p = correct / total
    b = math.log2(200)
    if p > 0:
        b += p * math.log2(p)
    if p < 1:
        b += (1-p) * math.log2((1-p)/199)
    return 60*b/seconds


def row(stage, description, key, bits, samples, ntrain, target, flicker, oracle,
        sec, sec_note, source):
    n = 3600
    sec_window = samples / 250
    return [stage, description, key, *bits, "S1", 9, 200, sec_window, ntrain,
            ntrain * 200, 18, n, target, round(100*target/n,8),
            flicker, round(100*flicker/n,8), oracle, round(100*oracle/n,8),
            round(throughput(target,n,.5+sec_window),8), round(throughput(target,n,sec_window),8),
            sec,sec_note,source]


def main_rows(main_dir):
    result = []
    items = read_csv(main_dir/"evaluation"/"metrics.csv")
    folds = read_csv(main_dir/"evaluation"/"folds.csv")
    assert len(items) == 12
    for x in items:
        stage, method = x["stage"],x["method"]
        samples = round(float(x["window_s"])*250)
        subset = [r for r in folds if r["stage"]==stage and r["method"]==method and int(r["samples"])==samples]
        assert sorted(int(r["block"]) for r in subset) == list(range(1,19))
        counts = [sum(int(r[k]) for r in subset) for k in ("n","correct","flicker_correct","oracle_position_correct")]
        n,target,flicker,oracle = counts
        assert n == int(x["n"]) == 3600
        assert (target,flicker)==(int(x["correct"]),int(x["flicker_correct"]))
        assert math.isclose(oracle*100/n,float(x["oracle_pos_pct"]))
        assert math.isclose(throughput(target,n,float(x["window_s"])+.5),float(x["offline_itr_bit_min"]))
        assert math.isclose(throughput(target,n,float(x["window_s"])),float(x["window_only_bit_min"]))
        bits = {"original": ("0","0","0"),"adapted": ("1","1","1")}.get(method,("","",""))
        ref = "17块论文协议" if stage=="anchor" else "两块个人校准"
        time_note = "每折训练及200条评分" if method!="adapted_own_final" else "含共享B拟合及匹配读出评分"
        result.append(row(ref,METHODS[method],method,bits,samples,17 if stage=="anchor" else 2,
                          target,flicker,oracle,round(float(x["mean_fold_s"]),8),time_note,
                          "runs/s1_v1/evaluation/metrics.csv、runs/s1_v1/evaluation/folds.csv"))
    return result


def mix(key):
    return "、".join(x for x,y in zip(FACTORS,key) if y=="1") or "保持直接迁移 A"


def save_matrix(path, M, labels, per_row):
    assert np.all(M.sum(axis=1)==per_row)
    write_csv(path,[["真值/预测",*labels],*([lab,*v] for lab,v in zip(labels,M))])


def factor_rows(factor, out):
    orig = {(int(r["samples"]),r["E"]+r["M"]+r["K"]):r for r in read_csv(factor/"evaluation"/"cells.csv")}
    foldref = {(int(r["samples"]),int(r["physical_test_block"]),r["E"]+r["M"]+r["K"]):r
               for r in read_csv(factor/"evaluation"/"folds.csv")}
    assert len(orig) == 16 and len(foldref) == 288
    matrices = out/"三因素混淆矩阵"
    matrices.mkdir(exist_ok=True)
    result = []
    ntrial = 0
    with (out/"三因素逐试次预测.csv").open("w",encoding="utf-8-sig",newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["窗长秒","测试物理块_1基","E按位置校准","M按位置公共波","K末次同位置供体",
                     "真目标_1基","预测目标_1基","真方块_1基","预测方块_1基","真位置","预测位置","已知真方块时预测的位置"])
        for samples in WINDOWS:
            cms = {k:[np.zeros((n,n),dtype=int) for n in (200,40,5)] for k in KEYS}
            for block in range(1,19):
                p = factor/"folds"/f"T{samples:03d}_block{block:02d}.npz"
                meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
                with p.open("rb") as stream:
                    assert hashlib.file_digest(stream,"sha256").hexdigest()==meta["sha256"]
                assert meta["test_block_one_based"]==block and meta["train_blocks_one_based"]==[block%18+1,(block+1)%18+1]
                with np.load(p,allow_pickle=False) as raw:
                    assert set(raw.files)==set(KEYS)
                    for key in KEYS:
                        s = raw[key]
                        assert s.shape==(200,200) and np.isfinite(s).all()
                        pred = s.argmax(1)
                        oracle = s.reshape(200,40,5)[TRUE,TRUE//5].argmax(1)
                        expected = foldref[(samples,block,key)]
                        for cm,t,y,k in zip(cms[key],(TRUE,TRUE//5,TRUE%5),(pred,pred//5,oracle),
                                            ("correct_target","correct_flicker","correct_oracle_position")):
                            np.add.at(cm,(t,y),1)
                            assert int(np.count_nonzero(t==y))==int(expected[k])
                        for y,h,o in zip(TRUE,pred,oracle):
                            wr.writerow([samples/250,block,*map(int,key),y+1,h+1,y//5+1,h//5+1,POS[y%5],POS[h%5],POS[o]])
                        ntrial += len(TRUE)
            for key in KEYS:
                target,flicker,oracle = (int(np.trace(cm)) for cm in cms[key])
                ref = orig[(samples,key)]
                assert (target,flicker,oracle)==tuple(int(ref[k]) for k in ("correct_target","correct_flicker","correct_oracle_position"))
                for M,labels,rowsum,suffix in zip(cms[key],(range(1,201),range(1,41),POS),(18,90,720),
                                                   ("目标200","方块40","已知真方块位置5")):
                    save_matrix(matrices/f"T{samples:03d}_E{key[0]}M{key[1]}K{key[2]}_{suffix}.csv",M,labels,rowsum)
                result.append(row("三因素消融",mix(key),f"E{key[0]}M{key[1]}K{key[2]}",tuple(key),samples,2,
                                  target,flicker,oracle,"","每折8组总耗时见该折JSON；未记录分组用时",
                                  "factorial/folds/*.npz、factorial/evaluation/cells.csv"))
    assert ntrial == 57600
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main",type=Path,default=STUDY/"runs"/"s1_v1")
    ap.add_argument("--factor",type=Path,default=STUDY/"factorial")
    ap.add_argument("--output",type=Path,default=HERE/"runs"/"s1_v1"/"paper")
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    data=main_rows(args.main)+factor_rows(args.factor,args.output)
    assert len(data)==28 and all(len(r)==len(HEADER) for r in data)
    write_csv(args.output/"全部条件成绩.csv",[HEADER,*data])
    print("28 conditions, 57600 factorial trial decisions, 48 factorial confusion matrices checked")


if __name__ == "__main__":
    main()
