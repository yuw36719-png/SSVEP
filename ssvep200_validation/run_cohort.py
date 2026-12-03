"""Re-run frozen S1 B and two-calibration FB-TDCA on the official offline cohort."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True

import numpy as np
from scipy.stats import t


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def save_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_input(path, zip_info):
    checksum = 0
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(2**20):
            checksum = zlib.crc32(chunk, checksum)
            hasher.update(chunk)
    if checksum != zip_info["crc"] or path.stat().st_size != zip_info["size"]:
        raise ValueError(f"Official ZIP member and extracted file differ: {path}")
    return hasher.hexdigest()


def run_fold(raw, bands, samples, k):
    import baseline
    import experiment
    import migration
    train = experiment.blocks("limited", k)
    if train.tolist() != [(k+1) % 18, (k+2) % 18] or k in train:
        raise ValueError("Training/test block overlap or incorrect split")
    fb = baseline.tdca_scores(bands, train, [k], samples)[0]
    raw_train = np.ascontiguousarray(raw[:, train].transpose(1, 0, 2, 3))
    band_train = np.stack([b[:, train].transpose(1, 0, 2, 3) for b in bands])
    order = np.random.default_rng(experiment.CFG["seed"] + samples * 100 + k).permutation(200)
    model = migration.fit(raw_train, band_train, "adapted", samples)
    query = np.ascontiguousarray(raw[order, k])
    query_bands = np.stack([b[order, k] for b in bands])
    adapted = model.scores(query, query_bands)[np.argsort(order)]
    return {"adapted": adapted, "fb_tdca": fb}


def check_scores(scores):
    for method in ("adapted", "fb_tdca"):
        matrix = scores[method]
        if matrix.shape != (200, 200) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid score matrix for {method}")


def run_subject(index, args, member, experiment_id):
    sys.path.insert(0, str(args.source))
    import baseline
    import experiment
    subject = f"S{index}"
    path = args.data / (subject + ".mat")
    digest = verified_input(path, member)
    directory = args.output / subject
    directory.mkdir(exist_ok=True)
    identity = {"subject": subject, "input_sha256": digest, "experiment": experiment_id, "archive_member": member}
    identity_file = directory / "input.json"
    if identity_file.exists() and json.loads(identity_file.read_text(encoding="utf-8")) != identity:
        raise ValueError("Existing run has a different input or protocol")
    save_json(identity_file, identity)
    raw = baseline.load_offline(path, experiment.CFG["channels_one_based"])
    if raw.shape != (200, 18, 9, 185):
        raise ValueError("Incorrect selected data shape")
    bands = baseline.prepare_bands(raw)
    guard = []
    for samples in experiment.CFG["windows_samples"]:
        for k in (range(1) if index == 1 else range(18)):
            target = directory / f"T{samples:03d}_block{k+1:02d}.npz"
            if not target.exists() or index == 1:
                scores = run_fold(raw, bands, samples, k)
                check_scores(scores)
                if index == 1:
                    with np.load(args.reference / "limited" / target.name) as archive:
                        for method, scores_m in scores.items():
                            original = archive[method]
                            delta = float(np.max(np.abs(original - scores_m)))
                            mismatches = int((original.argmax(1) != scores_m.argmax(1)).sum())
                            if mismatches or not np.allclose(original, scores_m, atol=1e-6, rtol=1e-6):
                                raise ValueError(f"S1 guard failed: {method}/{samples}, {mismatches=}, {delta=}")
                            guard.append(dict(method=method, window_samples=samples, decisions=200,
                                              changed_predictions=mismatches, max_abs_score_difference=delta))
                tmp = target.with_suffix(".tmp")
                with tmp.open("wb") as stream:
                    np.savez_compressed(stream, subject=index, samples=samples, test=k+1,
                                        train=experiment.blocks("limited", k)+1, **scores)
                tmp.replace(target)
            else:
                with np.load(target) as old:
                    check_scores(old)
    if index == 1:
        save_json(directory / "guard.json", guard)
    print(subject, "checked" if index == 1 else "completed all 36 folds", flush=True)


def aggregate(output):
    fold_rows, subject_rows, trial_rows = [], [], []
    labels = np.arange(200)
    for index in range(2, 16):
        subject = f"S{index}"
        for samples in (125, 50):
            totals = dict(b_hits=0, fb_hits=0, b_only=0, fb_only=0, b_flicker=0, fb_flicker=0,
                          b_pos_oracle=0, fb_pos_oracle=0)
            better = equal = 0
            for k in range(18):
                path = output / subject / f"T{samples:03d}_block{k+1:02d}.npz"
                with np.load(path) as scores:
                    train = [(k+1) % 18 + 1, (k+2) % 18 + 1]
                    if (int(scores["subject"]), int(scores["samples"]), int(scores["test"])) != (index, samples, k+1) or scores["train"].tolist() != train:
                        raise ValueError(f"Wrong fold identity: {path}")
                    check_scores(scores)
                    b, fb = (scores[key].argmax(1) for key in ("adapted", "fb_tdca"))
                    bp, fp = (scores[key].reshape(200, 40, 5)[labels, labels//5].argmax(1) for key in ("adapted", "fb_tdca"))
                bh, fh = b == labels, fb == labels
                counts = dict(b_hits=int(bh.sum()), fb_hits=int(fh.sum()), b_only=int((bh & ~fh).sum()),
                              fb_only=int((fh & ~bh).sum()), b_flicker=int((b//5 == labels//5).sum()),
                              fb_flicker=int((fb//5 == labels//5).sum()), b_pos_oracle=int((bp == labels%5).sum()),
                              fb_pos_oracle=int((fp == labels%5).sum()))
                for key in totals:
                    totals[key] += counts[key]
                better += int(counts["b_hits"] > counts["fb_hits"])
                equal += int(counts["b_hits"] == counts["fb_hits"])
                fold_rows.append(dict(subject=subject, window_s=samples/250, test_block=k+1,
                                      train_1=train[0], train_2=train[1], n=200, **counts))
                trial_rows.extend(dict(subject=subject, window_s=samples/250, block=k+1, target=int(y+1),
                                       B=int(b[y]+1), FB_TDCA=int(fb[y]+1)) for y in labels)
            net = totals["b_hits"] - totals["fb_hits"]
            if net != totals["b_only"] - totals["fb_only"]:
                raise ValueError("Inconsistent paired counts")
            subject_rows.append(dict(subject=subject, window_s=samples/250, n=3600, **totals,
                                     b_acc_pct=totals["b_hits"]/36, fb_acc_pct=totals["fb_hits"]/36,
                                     diff_pp=net/36, blocks_won=better, blocks_tied=equal, blocks_lost=18-equal-better))
    groups = []
    for window in (0.5, 0.2):
        rows = [r for r in subject_rows if r["window_s"] == window]
        diffs = np.array([r["diff_pp"] for r in rows])
        avg = diffs.mean()
        margin = t.ppf(.975, len(diffs)-1) * diffs.std(ddof=1) / np.sqrt(len(diffs))
        groups.append(dict(window_s=window, subjects=len(rows), physical_trials=3600*len(rows),
                           b_acc_pct=np.mean([r["b_acc_pct"] for r in rows]),
                           fb_acc_pct=np.mean([r["fb_acc_pct"] for r in rows]),
                           diff_pp=avg, ci95_lo=avg-margin, ci95_hi=avg+margin,
                           subjects_won=int((diffs>0).sum()), subjects_tied=int((diffs==0).sum()),
                           subjects_lost=int((diffs<0).sum()), net_correct=sum(r["b_hits"]-r["fb_hits"] for r in rows)))
    save_csv(output / "folds.csv", fold_rows)
    save_csv(output / "subjects.csv", subject_rows)
    save_csv(output / "group.csv", groups)
    save_csv(output / "predictions.csv", trial_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "reference", "data", "archive", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=7)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if args.summarize_only:
        aggregate(args.output)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.source))
    import experiment
    deps = {key: version(key) for key in experiment.CFG["dependencies"]}
    if deps != experiment.CFG["dependencies"]:
        raise ValueError("S1 dependency mismatch")
    files = [args.source / p for p in ("config.json", "baseline.py", "experiment.py", "migration.py")]
    files.extend(sorted((args.source / "source").glob("*.py")))
    hashes = {p.relative_to(args.source).as_posix(): sha(p) for p in files}
    archived = json.loads((args.reference/"limited"/"provenance.json").read_text(encoding="utf-8"))
    for name in ["baseline.py", "migration.py", *[key for key in hashes if key.startswith("source/")]]:
        if hashes[name] != archived["code_sha256"][name]:
            raise ValueError(f"Frozen method hash mismatch: {name}")
    protocol = dict(source=str(args.source), reference=str(args.reference), data=str(args.data),
                    methods=["adapted", "fb_tdca"], repeats_per_target=2, primary_s=.5, secondary_s=.2,
                    group_subjects=list(range(2,16)), channels_one_based=experiment.CFG["channels_one_based"],
                    seed=experiment.CFG["seed"], versions=deps, python=sys.version, hashes=hashes,
                    runner_sha256=sha(Path(__file__)), group_interval="paired subject-level t interval, df=13")
    experiment_id = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    protocol_file = args.output/"protocol.json"
    if protocol_file.is_file() and json.loads(protocol_file.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Output already contains another protocol")
    save_json(protocol_file, protocol)
    if Path(__file__).resolve() != (args.output/"run_cohort.py").resolve():
        shutil.copyfile(__file__, args.output/"run_cohort.py")
    with zipfile.ZipFile(args.archive) as archive:
        members = {}
        for i in range(1,16):
            entry = archive.getinfo(f"code&data/data/offline/S{i}.mat")
            members[i] = dict(member=entry.filename, crc=entry.CRC, size=entry.file_size)
    run_subject(1, args, members[1], experiment_id)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(run_subject, i, args, members[i], experiment_id) for i in range(2,16)]
        for future in as_completed(jobs):
            future.result()
    aggregate(args.output)
    print("Verified all 504 paired evaluation folds; wrote group and subject tables.", flush=True)


if __name__ == "__main__":
    main()
