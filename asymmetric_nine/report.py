"""Recount the held participant results for the final asymmetric montage."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import t


RESULTS = Path(__file__).resolve().parent / "results"
TARGETS = np.arange(200)
MONTAGE = (7, 12, 14, 19, 28, 32, 33, 34, 57)
METHODS = ("original_b", "asymmetric_b", "uncorrected", "full")
COMPARISONS = (("full", "uncorrected"), ("asymmetric_b", "original_b"),
               ("full", "asymmetric_b"), ("uncorrected", "asymmetric_b"))


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def recount(folder):
    rows = []
    totals = {}
    per_position = {}
    for s in range(6, 16):
        path = folder / "predictions" / f"S{s:02d}.npz"
        with np.load(path, allow_pickle=False) as z:
            if (int(z["subject"]) != s or int(z["calibration_trials"]) != 400
                    or tuple(z["rows"]) != MONTAGE or tuple(z["template_donors"]) != (2,3,4,5)
                    or not np.array_equal(z["test"], np.arange(18))
                    or not np.array_equal(z["train"], (np.arange(18)[:, None] + [1,2]) % 18)):
                raise ValueError(f"Unexpected provenance in {path}")
            for name in METHODS:
                joint, local = z[name], z[name + "_five"]
                if (joint.shape != (18,200) or local.shape != (18,200)
                        or joint.dtype != np.uint8 or local.dtype != np.uint8
                        or joint.max() >= 200 or local.max() >= 5):
                    raise ValueError(f"Invalid {name} predictions in {path}")
                same = joint//5 == TARGETS//5
                if np.any(same & (joint%5 != local)):
                    raise ValueError(f"Inconsistent joint and conditional output in {path}")
                for metric, correct in (("joint_200", joint == TARGETS),
                                        ("region", same), ("known_region_five", local == TARGETS%5)):
                    hits = int(correct.sum())
                    rows.append(dict(subject=s, method=name, metric=metric, correct=hits,
                                     trials=correct.size, percent=100*hits/correct.size))
                    totals.setdefault((name, metric), []).append(hits)
                    if metric == "known_region_five":
                        for idx, pos in enumerate(("right","down","left","up","center")):
                            k = name, pos
                            per_position[k] = per_position.get(k, 0) + int(correct[:, TARGETS%5 == idx].sum())
    group = [dict(method=name, metric=metric, subjects=10, trials=36000, correct=sum(values),
                  percent=sum(values)/360) for (name,metric),values in totals.items()]
    pairs = []
    for a,b in COMPARISONS:
        for metric in ("joint_200", "region", "known_region_five"):
            delta = (np.asarray(totals[a,metric]) - totals[b,metric]) / 36
            mean = delta.mean()
            radius = t.ppf(.975, 9) * delta.std(ddof=1)/np.sqrt(10)
            pairs.append(dict(method=a, reference=b, metric=metric, delta_pp=mean,
                              ci95_low=mean-radius, ci95_high=mean+radius,
                              improved=int((delta>0).sum()), tied=int((delta==0).sum()),
                              worse=int((delta<0).sum())))
    positions = [dict(method=k[0], fixation=k[1], correct=hits, trials=7200, percent=hits/72)
                 for k,hits in per_position.items()]
    write_csv(folder / "subjects.csv", rows)
    write_csv(folder / "group.csv", group)
    write_csv(folder / "paired.csv", pairs)
    write_csv(folder / "positions.csv", positions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    recount(parser.parse_args().results)
