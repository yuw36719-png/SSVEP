"""Recount paired FB-TDCA decisions, with participant-level confidence intervals."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from .run import BLOCKS, LAYOUTS, TARGETS, TRAIN, digest, original_hashes


METRICS = ("target_200", "predicted_region", "within_true_region_five")


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def counts_for(joint, five):
    if joint.shape != (18,200) or five.shape != (18,200) or joint.dtype != np.uint8 or five.dtype != np.uint8:
        raise ValueError("Invalid prediction shape or unsigned label type")
    if joint.max() >= 200 or five.max() >= 5:
        raise ValueError("Invalid candidate label")
    return tuple(int(hit.sum()) for hit in (joint==TARGETS, joint//5==TARGETS//5, five==TARGETS%5))


def recount(predictions, historical):
    participants, crosscheck = [], []
    hashes = original_hashes()
    for subject in range(1,16):
        path = predictions/f"S{subject:02d}.npz"
        with np.load(path, allow_pickle=False) as z:
            if (int(z["subject"]) != subject or not np.array_equal(z["test"], BLOCKS)
                    or not np.array_equal(z["train"], TRAIN) or int(z["input_samples"]) != 185
                    or int(z["response_samples"]) != 125 or int(z["latency_samples"]) != 35
                    or int(z["calibration_trials"]) != 3400
                    or int(z["direct_test_block"]) != (subject-1) % 18
                    or str(z["source_sha256"]) != hashes[f"S{subject}.mat"]):
                raise ValueError(f"Subject or source provenance mismatch in {path}")
            counts = {}
            for layout, rows in LAYOUTS.items():
                if (tuple(z[f"{layout}_rows"]) != rows or not np.isfinite(z[f"{layout}_direct_max_abs"])
                        or float(z[f"{layout}_direct_max_abs"]) > 1e-6):
                    raise ValueError("Electrode order or direct-score check failed")
                counts[layout] = counts_for(z[f"{layout}_joint"], z[f"{layout}_five"])
            for i, metric in enumerate(METRICS):
                left, right = counts["paper21"][i], counts["mixed21"][i]
                participants.append(dict(subject=subject, metric=metric, trials=3600,
                                         paper21_correct=left, mixed21_correct=right,
                                         paper21_percent=100*left/3600, mixed21_percent=100*right/3600,
                                         mixed_minus_paper_pp=100*(right-left)/3600))
            if historical is not None:
                old = historical/f"S{subject:02d}.npz"
                with np.load(old, allow_pickle=False) as prior:
                    if (int(prior["subject"]) != subject or int(prior["input_samples"]) != 185
                            or int(prior["response_samples"]) != 125 or tuple(prior["rows"]) != LAYOUTS["paper21"]
                            or not np.array_equal(prior["test"], BLOCKS) or not np.array_equal(prior["train"], TRAIN)):
                        raise ValueError("Prior author-layout archive uses different rows or splits")
                    for name, previous in (("joint","joint"), ("five","known_region_five")):
                        if not np.array_equal(z[f"paper21_{name}"], prior[previous]):
                            raise ValueError(f"Historic prediction mismatch in {old}, {name}")
                crosscheck.append(dict(subject=subject, author_archive_sha256=digest(old),
                                       top1_matches=3600, within_region_five_matches=3600))
    return participants, crosscheck


def summarize(participants):
    rows = []
    for cohort, ids in (("S1-S15",range(1,16)), ("S6-S15",range(6,16))):
        for metric in METRICS:
            people = [r for r in participants if r["subject"] in ids and r["metric"] == metric]
            delta = np.array([r["mixed_minus_paper_pp"] for r in people])
            mean = float(delta.mean())
            margin = float(t.ppf(.975, len(people)-1)*delta.std(ddof=1)/np.sqrt(len(people)))
            total = sum(row["trials"] for row in people)
            paper = sum(row["paper21_correct"] for row in people)
            mixed = sum(row["mixed21_correct"] for row in people)
            rows.append(dict(cohort=cohort, subjects=len(people), metric=metric, trials=total,
                             paper21_correct=paper, mixed21_correct=mixed, paper21_percent=100*paper/total,
                             mixed21_percent=100*mixed/total, mixed_minus_paper_pp=mean,
                             paired_ci95_low_pp=mean-margin, paired_ci95_high_pp=mean+margin,
                             subjects_improved=int((delta>0).sum()), subjects_tied=int((delta==0).sum()),
                             subjects_worse=int((delta<0).sum())))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", default=Path(__file__).parent/"predictions", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--historical-author", type=Path,
                        help="Optional independent earlier repository-port author-layout archives")
    args = parser.parse_args()
    people, crosscheck = recount(args.predictions, args.historical_author)
    rows = summarize(people)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output/"subject_metrics.csv", people)
    write_csv(args.output/"paired_summary.csv", rows)
    if crosscheck:
        (args.output/"author_archive_check.json").write_text(
            json.dumps(dict(participants=crosscheck, top1_matches=54000, within_region_five_matches=54000),
                       indent=2)+"\n", encoding="utf8", newline="\n")
    print(f"Verified 15 subjects, 270 paired held-out blocks and 540 layout-folds. Wrote {len(rows)} summary rows.")


if __name__ == "__main__":
    main()
