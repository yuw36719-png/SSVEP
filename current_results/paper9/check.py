"""Recount nine-electrode FB-TDCA predictions from paired physical test trials."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from asymmetric_nine.cache import official_hashes

HERE = Path(__file__).resolve().parent
SUBJECTS = np.arange(1, 16)
BLOCKS = np.arange(18)
TARGETS = np.arange(200)
LAYOUTS = {"selected": (7, 12, 14, 19, 28, 32, 33, 34, 57),
           "original": (22, 28, 29, 30, 32, 33, 34, 60, 64)}


def read_counts():
    counts = {}
    with np.load(HERE / "predictions.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["subject"], SUBJECTS)
        np.testing.assert_array_equal(z["test_blocks"], BLOCKS)
        np.testing.assert_array_equal(z["targets"], TARGETS)
        np.testing.assert_array_equal(z["train_blocks"], [BLOCKS[BLOCKS != k] for k in BLOCKS])
        np.testing.assert_array_equal(z["audit_test_block"], SUBJECTS - 1)
        errors = z["audit_max_abs_error"]
        if errors.shape != SUBJECTS.shape or not np.isfinite(errors).all() or np.max(np.abs(errors)) > 1e-8:
            raise ValueError("Direct-fit score checks failed")
        hashes = official_hashes()
        np.testing.assert_array_equal(z["input_sha256"], [hashes[f"S{s}"] for s in SUBJECTS])
        if (z["full_epoch_samples"].item(), z["window_samples"].item(), z["latency_samples"].item()) != (185, 125, 35):
            raise ValueError("Unexpected single-trial filter or decision window")
        for name, rows in LAYOUTS.items():
            np.testing.assert_array_equal(z[f"{name}_rows"], rows)
            joint, five = z[f"{name}_joint"], z[f"{name}_five"]
            for pred, classes in ((joint, 200), (five, 5)):
                if pred.shape != (15, 18, 200) or pred.dtype != np.uint8 or pred.max() >= classes:
                    raise ValueError(f"Invalid prediction labels for {name}")
            region = joint // 5 == TARGETS // 5
            if np.any(region & (joint % 5 != five)):
                raise ValueError("Top-1 and within-region predictions disagree within the chosen region")
            counts[f"{name}_hits"] = (joint == TARGETS).sum(axis=(1, 2))
            counts[f"{name}_region_hits"] = region.sum(axis=(1, 2))
            counts[f"{name}_known_region_five_hits"] = (five == TARGETS % 5).sum(axis=(1, 2))
    return counts


def check_subjects(counts):
    with (HERE / "subjects.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(SUBJECTS):
        raise ValueError("Incomplete subject table")
    for i, row in enumerate(rows):
        if (row["subject"] != f"S{SUBJECTS[i]}" or int(row["trials"]) != 3600
                or row["used_for_montage_selection"] != str(SUBJECTS[i] <= 5)):
            raise ValueError(f"Incorrect metadata in row {i}")
        for key, vector in counts.items():
            np.testing.assert_equal(int(row[key]), int(vector[i]))
        for name in LAYOUTS:
            np.testing.assert_allclose(float(row[f"{name}_acc_pct"]), counts[f"{name}_hits"][i] / 36)
        diff = (counts["selected_hits"][i] - counts["original_hits"][i]) / 36
        np.testing.assert_allclose(float(row["difference_pp"]), diff)


def check_cohorts(counts):
    summary = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    cohorts = {"all_15": SUBJECTS > 0, "selection_S1_S5": SUBJECTS <= 5,
               "outside_selection_S6_S15": SUBJECTS >= 6}
    if set(summary) != set(cohorts):
        raise ValueError("Incomplete cohort table")
    for cohort, mask in cohorts.items():
        row = summary[cohort]
        participants = int(mask.sum())
        trials = participants * 3600
        np.testing.assert_equal(row["trials"], trials)
        for key, vector in counts.items():
            hits = int(vector[mask].sum())
            np.testing.assert_equal(row[key], hits)
            np.testing.assert_allclose(row[key.removesuffix("_hits") + "_pct"], 100 * hits / trials)
        diff = (counts["selected_hits"][mask] - counts["original_hits"][mask]) / 36
        mean = diff.mean()
        margin = t.ppf(.975, participants - 1) * diff.std(ddof=1) / np.sqrt(participants)
        np.testing.assert_allclose(row["paired_subject_95ci_pp"], [mean-margin, mean+margin])
        np.testing.assert_allclose(row["difference_pp"], mean)
        np.testing.assert_equal(row["subjects_improved"], (diff > 0).sum())
        np.testing.assert_equal(row["subjects_tied"], (diff == 0).sum())
        print(f"{cohort}: {row['original_hits']} -> {row['selected_hits']} / {trials}")


if __name__ == "__main__":
    tallies = read_counts()
    check_subjects(tallies)
    check_cohorts(tallies)
