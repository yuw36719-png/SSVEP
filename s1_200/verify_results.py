"""Verify independent held-out decisions against the frozen S1 reference."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
EXPECTED = HERE / "expected"
WINDOWS = (125, 50)
ALL_BLOCKS = tuple(range(1, 19))
LABELS = np.arange(200)
METHODS = {
    "anchor": ("fb_tdca",),
    "limited": ("fb_tdca", "own", "original", "adapted", "adapted_own_final"),
    "factorial": tuple("".join(bits) for bits in itertools.product("01", repeat=3)),
}


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def bundle_key(stage, samples, method):
    return f"{stage}_T{samples:03}_{method}"


def decisions(score):
    if score.shape != (200, 200) or not np.isfinite(score).all():
        raise ValueError("Expected a finite score matrix of 200 queries by 200 classes")
    chosen = np.argmax(score, axis=1)
    within_flicker = score.reshape(200, 40, 5)[LABELS, LABELS // 5]
    return np.stack((chosen, np.argmax(within_flicker, axis=1)), axis=1).astype(np.uint8)


def verify_scores(main_dir, factor_dir, stages, blocks, report):
    diffs = report["differences"]
    with np.load(EXPECTED / "trial_decisions.npz", allow_pickle=False) as bundle:
        reference = {name: bundle[name] for name in bundle.files}
    for stage in stages:
        folder = factor_dir / "folds" if stage == "factorial" else main_dir / stage
        for samples in WINDOWS:
            for block in blocks:
                stem = f"T{samples:03}_block{block:02}"
                with np.load(folder / (stem + ".npz"), allow_pickle=False) as data:
                    if set(data.files) != set(METHODS[stage]):
                        raise ValueError(f"{stage}/{stem}: unexpected method keys")
                    for method in METHODS[stage]:
                        truth = reference[bundle_key(stage, samples, method)][block - 1]
                        actual = decisions(data[method])
                        mismatch = actual != truth
                        report["score_matrices_checked"] += 1
                        report["trial_method_cases_checked"] += len(actual)
                        if mismatch.any():
                            for i, name in enumerate(("target", "oracle_position")):
                                indices = np.flatnonzero(mismatch[:, i])
                                if indices.size:
                                    diffs.append({
                                        "stage": stage, "samples": samples, "block": block,
                                        "method": method, "decision": name,
                                        "different_trials": int(indices.size),
                                        "examples": [{"true_class": int(j + 1),
                                                      "reference": int(truth[j, i]) + 1,
                                                      "computed": int(actual[j, i]) + 1}
                                                     for j in indices[:5]],
                                    })


def check_table(actual, expected, label, report):
    if set(actual) != set(expected):
        raise ValueError(f"Missing, extra or duplicate conditions in {label}")
    for key, ref in expected.items():
        observed = actual[key]
        if not all(math.isfinite(v) and math.isclose(v, r, abs_tol=1e-7, rel_tol=0)
                   for v, r in zip(observed, ref, strict=True)):
            report["differences"].append({"table": label, "key": list(key),
                                          "computed": list(observed), "expected": list(ref)})
        report["summary_rows_checked"] += 1


def unique_table(pairs):
    table = {}
    for key, values in pairs:
        if key in table:
            raise ValueError(f"Duplicate summary row: {key}")
        table[key] = tuple(map(float, values))
    return table


def verify_tables(main_dir, factor_dir, stages, report):
    rows = csv_rows(EXPECTED / "counts.csv")
    base = ["n", "target_correct", "flicker_correct", "oracle_position_correct"]
    if "anchor" in stages:
        ref = unique_table(((r["stage"], int(r["samples"]), r["method"]),
                            [r[c] for c in base] + [r["offline_itr_bit_min"]])
                           for r in rows if r["stage"] != "factorial")
        observed = csv_rows(main_dir / "evaluation" / "metrics.csv")
        actual = unique_table(((r["stage"], round(250 * float(r["window_s"])), r["method"]),
                               [r["n"], r["correct"], r["flicker_correct"],
                                float(r["oracle_pos_pct"]) * float(r["n"]) / 100,
                                r["offline_itr_bit_min"]]) for r in observed)
        check_table(actual, ref, "main_metrics", report)
    if "factorial" in stages:
        ref = unique_table(((int(r["samples"]), r["method"]), [r[c] for c in base])
                           for r in rows if r["stage"] == "factorial")
        observed = csv_rows(factor_dir / "evaluation" / "cells.csv")
        actual = unique_table(((int(r["samples"]), r["E"] + r["M"] + r["K"]),
                               [r[c] for c in ("n", "correct_target", "correct_flicker",
                                               "correct_oracle_position")]) for r in observed)
        check_table(actual, ref, "factorial_cells", report)
        shapley_key = lambda r: (int(r["samples"]), r["metric"], r["factor"])
        ref = unique_table((shapley_key(r), [r["shapley_pp"]])
                           for r in csv_rows(EXPECTED / "shapley.csv"))
        actual = unique_table((shapley_key(r), [r["shapley_pp"]])
                              for r in csv_rows(factor_dir / "evaluation" / "shapley.csv"))
        check_table(actual, ref, "factorial_shapley", report)


def verify_paper(main_dir, report):
    """Check each Chinese publication row, allowing only measured runtimes to vary."""
    archive_rows = csv_rows(EXPECTED / "全部条件成绩.csv")
    current_rows = csv_rows(main_dir / "paper" / "全部条件成绩.csv")
    def indexed(rows):
        keyed = {(r["实验阶段"], r["方法键"], r["窗长秒"]): r for r in rows}
        if len(keyed) != 28 or len(rows) != 28:
            raise ValueError("Expected exactly 28 unique paper condition/window keys")
        return keyed
    archived, current = indexed(archive_rows), indexed(current_rows)
    if archived.keys() != current.keys():
        raise ValueError("The Chinese summary does not match the frozen 28 conditions")
    for key, old in archived.items():
        row = current[key]
        if old.keys() != row.keys():
            raise ValueError("The Chinese summary has a missing or extra column")
        for field, expected in old.items():
            actual = row[field]
            if field == "平均每折耗时_秒":
                if expected:
                    valid = math.isfinite(float(actual)) and float(actual) > 0
                else:
                    valid = actual == ""
            else:
                valid = actual == expected
            if not valid:
                report["differences"].append({"table": "paper_zh", "key": list(key),
                                              "field": field, "computed": actual,
                                              "expected": expected})
        report["paper_rows_checked"] += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("all", "main", "factorial"), default="all")
    parser.add_argument("--blocks", type=int, choices=ALL_BLOCKS, nargs="+", default=ALL_BLOCKS)
    parser.add_argument("--run-dir", type=Path, default=HERE / "runs" / "s1_v1")
    parser.add_argument("--factor-dir", type=Path, default=HERE / "factorial")
    parser.add_argument("--output", type=Path, help="Optionally save the JSON result to this file")
    args = parser.parse_args()
    blocks = sorted(set(args.blocks))
    stages = {"all": ("anchor", "limited", "factorial"), "main": ("anchor", "limited"),
              "factorial": ("factorial",)}[args.scope]
    report = {"scope": args.scope, "blocks": blocks, "score_matrices_checked": 0,
              "trial_method_cases_checked": 0, "summary_rows_checked": 0, "paper_rows_checked": 0, "differences": []}
    try:
        verify_scores(args.run_dir, args.factor_dir, stages, blocks, report)
        if tuple(blocks) == ALL_BLOCKS:
            verify_tables(args.run_dir, args.factor_dir, stages, report)
            if args.scope == "all":
                verify_paper(args.run_dir, report)
    except (ValueError, KeyError, OSError, EOFError) as exc:
        report["error"] = str(exc)
    report["passed"] = not (report["differences"] or "error" in report)
    result = json.dumps(report, ensure_ascii=True, indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    print(result, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
