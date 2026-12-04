"""Compare the two-block asymmetric decoder with FB-TDCA on the same S6–S15 trials.

Both archives contain predictions for each of the 200 targets in each of 18
held-out physical blocks. The asymmetric archive is zero-based. The FB-TDCA
archive labels its targets and test blocks from one. Confidence intervals use
the ten paired subject differences in percentage points.
"""
import argparse
import csv
from io import StringIO
from pathlib import Path

import numpy as np
from scipy.stats import t


HERE = Path(__file__).resolve().parent
ASYMMETRIC = HERE / "results" / "predictions"
CURVE = HERE.parent / "ssvep200_validation" / "calibration_curve" / "results" / "predictions.npz"
OUTPUT = HERE / "results" / "calibration_budget_comparison.csv"
SUBJECTS = np.arange(6, 16)
BLOCKS = np.arange(18)
TARGETS = np.arange(200)
BUDGETS = np.arange(2, 18)
ROWS = (7, 12, 14, 19, 28, 32, 33, 34, 57)


def asymmetric_hits():
    hits = []
    for subject in SUBJECTS:
        path = ASYMMETRIC / f"S{subject:02d}.npz"
        with np.load(path, allow_pickle=False) as z:
            if (int(z["subject"]) != subject or int(z["calibration_trials"]) != 400
                    or not np.array_equal(z["rows"], ROWS)
                    or not np.array_equal(z["template_donors"], (2, 3, 4, 5))
                    or not np.array_equal(z["test"], BLOCKS)
                    or not np.array_equal(z["train"], (BLOCKS[:, None] + [1, 2]) % len(BLOCKS))):
                raise ValueError(f"Unexpected asymmetric calibration or test metadata in {path.name}")
            pred = z["full"]
            if pred.shape != (18, 200) or pred.dtype != np.uint8 or np.any(pred >= 200):
                raise ValueError(f"Invalid 200-class predictions in {path.name}")
            hits.append(pred == TARGETS)
    return np.stack(hits)


def fb_hits():
    with np.load(CURVE, allow_pickle=False) as z:
        axes = [z[key] for key in ("subject", "calibrations", "window_samples", "test_block", "true_target", "method")]
        subjects, budgets, windows, blocks, targets, methods = axes
        if (not np.array_equal(np.sort(subjects), np.arange(1, 16))
                or not np.array_equal(np.sort(budgets), BUDGETS)
                or not np.array_equal(np.sort(windows), (50, 125))
                or not np.array_equal(blocks, BLOCKS + 1)
                or not np.array_equal(targets, TARGETS + 1)
                or set(methods.tolist()) != {"B", "FB-TDCA"} or len(methods) != 2):
            raise ValueError("Unexpected calibration-curve subject, budget, window, block, target or method axis")
        pred = z["predictions"]
        if pred.shape != tuple(len(axis) for axis in axes) or pred.dtype != np.uint8:
            raise ValueError("FB-TDCA predictions differ from the declared archive axes")
        people = [np.flatnonzero(subjects == s).item() for s in SUBJECTS]
        window = np.flatnonzero(windows == 125).item()
        method = np.flatnonzero(methods == "FB-TDCA").item()
        for budget in BUDGETS:
            index = np.flatnonzero(budgets == budget).item()
            trials = pred[people, index, window, :, :, method]
            if trials.shape != (10, 18, 200) or np.any(trials < 1) or np.any(trials > 200):
                raise ValueError(f"Invalid FB-TDCA predictions for {budget} personal blocks")
            yield int(budget), trials == targets


def counts(asym, fb):
    a, b = int(asym.sum()), int(fb.sum())
    n = asym.size
    return dict(trials=n, asymmetric_correct=a, fb_correct=b,
                asymmetric_pct=f"{100*a/n:.6f}", fb_pct=f"{100*b/n:.6f}",
                delta_pp=f"{100*(a-b)/n:.6f}", asymmetric_only=int((asym & ~fb).sum()),
                fb_only=int((fb & ~asym).sum()), both_correct=int((asym & fb).sum()),
                both_wrong=int((~asym & ~fb).sum()))


def comparison():
    asym = asymmetric_hits()
    rows = []
    gaps = {}
    for budget, fb in fb_hits():
        base = dict(asymmetric_blocks=2, fb_blocks=budget, asymmetric_personal_trials=400,
                    fb_personal_trials=200*budget, decision_samples=125)
        total = counts(asym, fb)
        gaps[budget] = abs(total["asymmetric_correct"] - total["fb_correct"])
        # The same 3,600 trials per person enter both sides of each difference.
        per_person = 100 * (asym.sum(axis=(1, 2)) - fb.sum(axis=(1, 2))) / (len(BLOCKS) * len(TARGETS))
        mean = per_person.mean()
        margin = t.ppf(.975, len(SUBJECTS)-1) * per_person.std(ddof=1) / np.sqrt(len(SUBJECTS))
        rows.append(dict(**base, subject="S6-S15", **total, lower95_pp=f"{mean-margin:.6f}",
                         upper95_pp=f"{mean+margin:.6f}", higher_subjects=int((per_person > 0).sum()),
                         tied_subjects=int((per_person == 0).sum()), lower_subjects=int((per_person < 0).sum())))
        for i, s in enumerate(SUBJECTS):
            rows.append(dict(**base, subject=f"S{s}", **counts(asym[i], fb[i]),
                             lower95_pp="", upper95_pp="", higher_subjects="", tied_subjects="", lower_subjects=""))
    minimum = min(gaps.values())
    for row in rows:
        row["is_14_block_reference"] = int(row["fb_blocks"] == 14)
        row["is_closest_group_mean"] = int(gaps[row["fb_blocks"]] == minimum)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the published comparison CSV")
    args = parser.parse_args()
    rows = comparison()
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    computed = stream.getvalue().encode("utf-8")
    if args.write:
        OUTPUT.write_bytes(computed)
    elif OUTPUT.read_bytes() != computed:
        raise ValueError("Stored CSV differs from the matched predictions")
    for r in rows:
        if r["subject"] == "S6-S15" and (r["is_14_block_reference"] or r["is_closest_group_mean"]):
            print(f"FB-TDCA {r['fb_blocks']} blocks: {r['fb_correct']}/{r['trials']} vs asymmetric "
                  f"{r['asymmetric_correct']}/{r['trials']}; asymmetric minus FB-TDCA "
                  f"{r['delta_pp']} pp (paired 95% CI {r['lower95_pp']} to {r['upper95_pp']})")
    print(f"Verified {len(BUDGETS)} budgets on {len(SUBJECTS)} matched subjects.")


if __name__ == "__main__":
    main()
