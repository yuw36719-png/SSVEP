"""Recount paired 200-target decisions and verify original B/FB-TDCA predictions.

The primary population is S2–S15. S1 was used for development. No decoder or
EEG fitting code is imported by this verifier.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t


HERE = Path(__file__).resolve().parent
VALIDATION = HERE.parent
TARGETS = np.arange(200)
TEST = np.arange(18)
TRAIN = (TEST[:, None] + np.array([1, 2])) % 18
ROWS = (22, 28, 29, 30, 32, 33, 34, 60, 64)
METHODS = ("base", "new", "fb")
POSITIONS = ("right", "down", "left", "up", "center")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_table(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def write_record(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def old_predictions():
    """Compare two separate committed representations for the fourteen primary subjects."""
    curve = VALIDATION / "calibration_curve/results/predictions.npz"
    reference_csv = VALIDATION / "two_calibrations/predictions.csv"
    with np.load(curve, allow_pickle=False) as z:
        coords = dict(subject=range(1, 16), calibrations=range(2, 18), window_samples=[125,50],
                      test_block=range(1,19), true_target=range(1,201), method=["B","FB-TDCA"])
        for key, expected in coords.items():
            if not np.array_equal(z[key], expected):
                raise ValueError(f"Unexpected {key} coordinates in {curve}")
        ref = z["predictions"][:,0,0].astype(np.int16) - 1
    if ref.shape != (15,18,200,2) or np.any((ref < 0) | (ref > 199)):
        raise ValueError("Invalid predictions in the published calibration curve")
    seen = np.zeros((14,18,200), dtype=bool)
    with reference_csv.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if float(row["window_s"]) != .5:
                continue
            s = int(row["subject"][1:])
            k, y = int(row["block"])-1, int(row["target"])-1
            if s not in range(2,16) or k not in range(18) or y not in range(200) or seen[s-2,k,y]:
                raise ValueError("Unexpected or duplicate historical trial")
            pair = [int(row["B"])-1, int(row["FB_TDCA"])-1]
            if not np.array_equal(pair, ref[s-1,k,y]):
                raise ValueError(f"Historical archives disagree on S{s} block {k+1} target {y+1}")
            seen[s-2,k,y] = True
    if not seen.all():
        raise ValueError("Incomplete historical prediction CSV")
    return ref, {reference_csv.name: digest(reference_csv), curve.name: digest(curve)}


def read_subject(folder, s, ref):
    path = folder / f"S{s:02d}.npz"
    with np.load(path, allow_pickle=False) as z:
        if (z["subject"].shape != () or int(z["subject"]) != s
                or not np.array_equal(z["channel_rows"], ROWS)
                or not np.array_equal(z["train"], TRAIN) or not np.array_equal(z["test"], TEST)):
            raise ValueError(f"Incorrect subject, channel order, or physical blocks in {path}")
        if not np.array_equal(z["base"]//5, z["new"]//5):
            raise ValueError(f"Within-region decoder changed the original flicker in {path}")
        out = {}
        for method in METHODS:
            joint = z[method]
            local = z[method + "_five"]
            for values, maximum in ((joint,199), (local,4)):
                if values.dtype != np.uint8 or values.shape != (18,200) or values.max() > maximum:
                    raise ValueError(f"Malformed class IDs in {path} for {method}")
            if method in ("base", "fb"):
                i = ("base", "fb").index(method)
                if not np.array_equal(joint, ref[s-1,:,:,i]):
                    raise ValueError(f"{method} changed relative to main: {path}")
            # A group's local winner must equal the joint winner's position for
            # any trial whose joint prediction lands in the correct region.
            right_region = joint//5 == TARGETS//5
            if np.any((joint%5 != local) & right_region):
                raise ValueError(f"Inconsistent joint and local choices for {method} in {path}")
            out[method] = {"joint_200": joint == TARGETS, "region": right_region,
                           "known_region_five": local == TARGETS%5}
    return out


def interval(percents):
    numbers = np.asarray(percents, dtype=float)
    mean = float(numbers.mean())
    if len(numbers) == 1:
        return mean, "", ""
    half = float(t.ppf(.975, len(numbers)-1) * numbers.std(ddof=1) / np.sqrt(len(numbers)))
    return mean, mean-half, mean+half


def counts(values):
    return int(values.sum()), int(values.size), 100*float(values.mean())


def group_row(split, method, metric, masks):
    hits, ns, pct = zip(*(counts(m) for m in masks))
    mean, low, high = interval(pct)
    return dict(cohort=split, method=method, metric=metric, people=len(masks),
                correct=sum(hits), trials=sum(ns), percent=mean, ci95_low=low, ci95_high=high)


def summarize(out, data):
    subjects, groups, paired, positions = [], [], [], []
    for s, metrics in data.items():
        for method in METHODS:
            for metric, mask in metrics[method].items():
                correct, total, pct = counts(mask)
                subjects.append(dict(subject=f"S{s}", method=method, metric=metric, correct=correct,
                                     trials=total, percent=pct))
    for split, subjects_in_split in (("S2-S15",range(2,16)), ("S1-development",(1,))):
        for metric in ("joint_200", "region", "known_region_five"):
            rates = {}
            for method in METHODS:
                masks = [data[s][method][metric] for s in subjects_in_split]
                groups.append(group_row(split, method, metric, masks))
                rates[method] = np.asarray([100*m.mean() for m in masks])
                for i, pos in enumerate(POSITIONS):
                    sliced = [m[:,i::5] for m in masks]
                    positions.append(dict(position=pos, **group_row(split, method, metric, sliced)))
            for ref in ("base","fb"):
                diff = rates["new"] - rates[ref]
                gain, lo, hi = interval(diff)
                paired.append(dict(cohort=split, method="new", comparator=ref, metric=metric,
                                   people=len(diff), mean_delta_pp=gain, ci95_low_pp=lo,
                                   ci95_high_pp=hi, improved=int((diff>0).sum()), tied=int((diff==0).sum()),
                                   worse=int((diff<0).sum())))
    for name, rows in (("subjects",subjects), ("group",groups), ("paired",paired), ("positions",positions)):
        write_table(out/(name+".csv"),rows)


def verify_sources(out, cache=None, mat_dir=None, scores=None):
    sha_list = VALIDATION / "inputs.sha256"
    expected = {Path(n).stem:h for h,n in (line.split("  ",1) for line in sha_list.read_text().splitlines())}
    config = json.loads((VALIDATION.parent/"s1_200/config.json").read_text(encoding="utf-8"))
    if set(expected) != {f"S{i}" for i in range(1,16)} or tuple(config["channels_one_based"]) != ROWS:
        raise ValueError("Source protocol does not match the public original nine electrodes")
    cache_count = mat_count = score_count = 0
    for s in range(1,16):
        tag = f"S{s}"
        if mat_dir is not None:
            if digest(mat_dir/(tag+".mat")) != expected[tag]:
                raise ValueError(f"Official EEG digest mismatch for {tag}")
            mat_count += 1
        if cache is not None:
            folder = cache/tag
            manifest = json.loads((folder/"cache.json").read_text(encoding="utf-8"))
            if manifest["input_sha256"] != expected[tag]:
                raise ValueError(f"Cache source differs for {tag}")
            for key in ("raw","band1","band2","band3","band4","band5"):
                file = folder/(key+".npy")
                arr = np.load(file, allow_pickle=False, mmap_mode="r")
                if arr.shape != (200,18,9,185) or arr.dtype.kind!="f" or digest(file) != manifest["arrays"][key]:
                    raise ValueError(f"Cached EEG differs for {file}")
                if s==1 and key=="raw" and manifest["arrays"][key] != config["input_npy_sha256"]:
                    raise ValueError("Raw S1 cache differs from the published S1 digest")
                cache_count += 1
        if scores is not None:
            with np.load(out/"predictions"/f"S{s:02d}.npz", allow_pickle=False) as archived:
                for k in range(18):
                    file = scores/tag/"n02"/f"T125_block{k+1:02d}.npz"
                    with np.load(file, allow_pickle=False) as fold:
                        if (int(fold["subject"])!=s or int(fold["samples"])!=125
                                or int(fold["test"])!=k+1 or not np.array_equal(fold["train"],TRAIN[k]+1)):
                            raise ValueError(f"Original score archive has unexpected metadata: {file}")
                        for name, stored in (("adapted","base"),("fb_tdca","fb")):
                            matrix = fold[name]
                            if matrix.shape!=(200,200) or not np.isfinite(matrix).all():
                                raise ValueError(f"Invalid original {name} scores: {file}")
                            local = matrix.reshape(200,40,5)[TARGETS,TARGETS//5].argmax(axis=1)
                            if (not np.array_equal(matrix.argmax(1),archived[stored][k])
                                    or not np.array_equal(local,archived[stored+"_five"][k])):
                                raise ValueError(f"Archived {stored} choices disagree with raw scores: {file}")
                    score_count += 1
    return dict(official_mat_digests=mat_count, cache_arrays_verified=cache_count,
                original_score_archives_verified=score_count,
                original_joint_and_known_region_choices_per_method=score_count*200,
                inputs_manifest_sha256=digest(sha_list))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE/"results")
    parser.add_argument("--scores", type=Path, help="Original score tree containing S1/n02/T125_block01.npz")
    parser.add_argument("--cache", type=Path, help="Original whole-epoch nine-channel cache")
    parser.add_argument("--mat-dir", type=Path, help="Official S1.mat to S15.mat")
    args = parser.parse_args()
    ref, historical = old_predictions()
    folder = args.results/"predictions"
    expected = {f"S{s:02d}.npz" for s in range(1,16)}
    if {p.name for p in folder.glob("*.npz")} != expected:
        raise ValueError("Expected exactly 15 complete participant prediction archives")
    data = {s:read_subject(folder,s,ref) for s in range(1,16)}
    external = None
    if any(x is not None for x in (args.cache,args.mat_dir,args.scores)):
        external = verify_sources(args.results,args.cache,args.mat_dir,args.scores)
    summarize(args.results,data)
    write_record(args.results/"verification.json", dict(
        historical_sha256=historical, archives={n:digest(folder/n) for n in sorted(expected)},
        physical_blocks_per_person=18, personal_calibration_trials_per_fold=400,
        development_subject=1, development_trials=3600, evaluation_subjects=list(range(2,16)),
        evaluation_trials=50400, matched_historical_decisions_each_method=54000,
        matched_historical_csv_decisions_each_method=50400, unchanged_original_flicker_decisions=54000,
        channels_one_based=ROWS))
    if external is not None:
        write_record(args.results/"source_audit.json",external)
    print("Verified 15 participants and 54,000 unique trials, including 50,400 evaluation trials.")


if __name__=="__main__":
    main()

