"""Fit frozen B on S1's other 17 physical blocks and pair against the archived 17-block FB-TDCA."""
import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

from run_cohort import check_scores, save_csv, save_json, sha
import numpy as np


def run_fold(args, samples, k):
    sys.path.insert(0, str(args.source))
    import experiment
    import migration
    train = experiment.blocks("anchor", k)
    if train.tolist() != [i for i in range(18) if i != k]:
        raise ValueError("Incorrect 17-block split")
    stem = f"T{samples:03d}_block{k+1:02d}"
    reference = args.reference / "anchor" / (stem + ".npz")
    reference_meta = json.loads(reference.with_suffix(".json").read_text(encoding="utf-8"))
    if (sha(reference) != reference_meta["scores_sha256"] or
            reference_meta["train_blocks_one_based"] != (train+1).tolist() or
            reference_meta["test_block_one_based"] != k+1):
        raise ValueError(f"Original FB-TDCA reference mismatch: {stem}")
    with np.load(reference) as archived:
        fb = archived["fb_tdca"]
    target = args.output / (stem + ".npz")
    if target.is_file():
        with np.load(target) as scores:
            check_scores(scores)
            if not np.array_equal(scores["fb_tdca"], fb) or not np.array_equal(scores["train"], train+1) or int(scores["test"]) != k+1 or int(scores["samples"]) != samples:
                raise ValueError(f"Inconsistent stored result: {stem}")
        return
    raw = np.load(args.cache / "raw.npy", mmap_mode="r")
    bands = [np.load(args.cache / f"band{i}.npy", mmap_mode="r") for i in range(1,6)]
    raw_train = np.ascontiguousarray(raw[:,train].transpose(1,0,2,3))
    bank_train = np.stack([b[:,train].transpose(1,0,2,3) for b in bands])
    order = np.random.default_rng(experiment.CFG["seed"] + samples*100 + k).permutation(200)
    model = migration.fit(raw_train, bank_train, "adapted", samples)
    matrix = model.scores(np.ascontiguousarray(raw[order,k]), np.stack([b[order,k] for b in bands]))
    scores = dict(adapted=matrix[np.argsort(order)], fb_tdca=fb)
    check_scores(scores)
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as out:
        np.savez_compressed(out, test=k+1, samples=samples, train=train+1, **scores)
    tmp.replace(target)


def summarize(args):
    labels = np.arange(200)
    trial_rows, fold_rows, summary = [], [], []
    for samples in (125, 50):
        block_results = []
        for k in range(18):
            with np.load(args.output / f"T{samples:03d}_block{k+1:02d}.npz") as score:
                check_scores(score)
                if (score["train"].tolist() != [i for i in range(1,19) if i != k+1] or
                        int(score["test"]) != k+1 or int(score["samples"]) != samples):
                    raise ValueError("Saved split incorrect")
                b, fb = (score[key].argmax(1) for key in ("adapted", "fb_tdca"))
            bh, fh = b == labels, fb == labels
            block_results.append([bh.sum(),fh.sum(),(bh & ~fh).sum(),(fh & ~bh).sum()])
            fold_rows.append(dict(window_s=samples/250, test_block=k+1, n=200, b_correct=bh.sum(), fb_correct=fh.sum()))
            trial_rows.extend(dict(window_s=samples/250, test_block=k+1, target=int(y+1), B=int(b[y]+1),
                                   FB_TDCA=int(fb[y]+1)) for y in labels)
        data = np.array(block_results)
        b,fb,bo,fo = map(int,data.sum(axis=0))
        net = data[:,0]-data[:,1]
        if b-fb != bo-fo or fb != {125:3187, 50:2667}[samples]:
            raise ValueError("Paired counts or S1 reference accuracy mismatch")
        summary.append(dict(subject="S1", window_s=samples/250, n=3600, per_target_calibration=17,
                            b_correct=b, fb_correct=fb, b_acc_pct=b/36, fb_acc_pct=fb/36, diff_pp=(b-fb)/36,
                            b_only=bo, fb_only=fo, net_correct=b-fb, blocks_won=int((net>0).sum()),
                            blocks_tied=int((net==0).sum()), blocks_lost=int((net<0).sum())))
    save_csv(args.output/"summary.csv", summary)
    save_csv(args.output/"folds.csv", fold_rows)
    save_csv(args.output/"predictions.csv", trial_rows)
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "reference", "cache", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source))
    import experiment
    args.output.mkdir(parents=True, exist_ok=True)
    cache_meta = json.loads((args.cache/"cache.json").read_text(encoding="utf-8"))
    if (cache_meta["identity"]["official_mat_sha256"] != experiment.CFG["data_sha256"] or
            cache_meta["files_sha256"]["raw.npy"] != experiment.CFG["input_npy_sha256"] or
            cache_meta["identity"]["channel_indices_one_based"] != experiment.CFG["channels_one_based"]):
        raise ValueError("Incorrect S1 cache identity")
    for name, digest in cache_meta["files_sha256"].items():
        if sha(args.cache/name) != digest:
            raise ValueError("Damaged S1 cache: "+name)
    archived = json.loads((args.reference/"limited"/"provenance.json").read_text(encoding="utf-8"))
    code = {}
    for name in archived["code_sha256"]:
        code[name] = sha(args.source/name)
        if name not in ("config.json","experiment.py") and code[name] != archived["code_sha256"][name]:
            raise ValueError("Frozen algorithm mismatch: "+name)
    deps = {name:version(name) for name in experiment.CFG["dependencies"]}
    if deps != experiment.CFG["dependencies"]:
        raise ValueError("S1 dependencies mismatch")
    protocol = dict(subject="S1", calibration_blocks=17, test_blocks=18, primary_samples=125, secondary_samples=50,
                    source=str(args.source), reference=str(args.reference), cache=str(args.cache),
                    filter_cache=cache_meta["files_sha256"], official_mat_sha256=experiment.CFG["data_sha256"],
                    fits="frozen adapted B", comparison="original archived same-fold 17-block FB-TDCA",
                    versions=deps, code_sha256=code, runner_sha256=sha(Path(__file__)),
                    utility_sha256=sha(Path(__file__).with_name("run_cohort.py")))
    manifest = args.output/"protocol.json"
    if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Output contains a different 17-block run")
    save_json(manifest, protocol)
    for name in ("run_cohort.py", "run_s1_17.py"):
        src, dest = Path(__file__).with_name(name).resolve(), (args.output/name).resolve()
        if src != dest:
            shutil.copyfile(src, dest)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(run_fold,args,samples,k) for samples in (125,50) for k in range(18)]
        for i,future in enumerate(as_completed(jobs),1):
            future.result()
            if i % 6 == 0:
                print(f"{i}/36 S1 folds verified",flush=True)
    summarize(args)


if __name__ == "__main__":
    main()
