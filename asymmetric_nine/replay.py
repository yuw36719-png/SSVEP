"""Rebuild each of the 180 held-out models from the published montage's personal and donor EEG."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import NineChannel400Decoder
from .cache import verify_cache


ROWS = (7, 12, 14, 19, 28, 32, 33, 34, 57)
SUBJECTS = tuple(range(6, 16))
LABELS = np.arange(200)
METHODS = ("uncorrected", "full")
RESULTS = Path(__file__).resolve().parent / "results"


def open_recording(cache, subject):
    folder = cache / f"S{subject}"
    arrays = [np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)
              for name in ("raw", "band1", "band2", "band3", "band4", "band5")]
    if any(array.shape != (200, 18, 9, 185) for array in arrays):
        raise ValueError(f"Unexpected nine-electrode recordings in {folder}")
    return arrays[0], arrays[1:]


def open_reference(path, subject):
    with np.load(path, allow_pickle=False) as z:
        test_blocks = np.arange(18)
        train_blocks = (test_blocks[:, None] + [1, 2]) % 18
        if (int(z["subject"]) != subject or tuple(z["rows"]) != ROWS
                or not np.array_equal(z["test"], test_blocks)
                or not np.array_equal(z["train"], train_blocks)):
            raise ValueError(f"Unexpected person, montage, or block labels in {path}")
        pred = {k: z[k] for name in METHODS for k in (name, f"{name}_five")}
    for key, arr in pred.items():
        limit = 5 if key.endswith("_five") else 200
        if (arr.shape != (18, 200) or arr.dtype.kind not in "ui"
                or arr.min() < 0 or arr.max() >= limit):
            raise ValueError(f"Invalid prediction array {key} in {path}")
    return pred


def check_scores(scores, expected, fold, query_order, method):
    """Scoring has finished before the evaluator uses ground truth for region diagnostics."""
    if scores.shape != (200, 200) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid trial scores from {method}")
    canonical = scores[np.argsort(query_order)]
    joint = canonical.argmax(axis=1)
    five = canonical.reshape(200, 40, 5)[LABELS, LABELS // 5].argmax(axis=1)
    for key, observed in ((method, joint), (method + "_five", five)):
        mismatches = np.flatnonzero(observed != expected[key][fold])
        if len(mismatches):
            raise ValueError(
                f"{key}: fold {fold + 1}, {len(mismatches)} decisions differ; "
                f"first target {int(mismatches[0]) + 1}"
            )
    return int((joint == LABELS).sum()), int((five == LABELS % 5).sum())


def replay_subject(cache, predictions, subject):
    reference_file = predictions / f"S{subject:02d}.npz"
    expected = open_reference(reference_file, subject)
    raw, bands = open_recording(cache, subject)
    totals = {name: np.zeros(2, dtype=int) for name in METHODS}
    maximum_error = 0.
    for fold in range(18):
        train = [(fold + 1) % 18, (fold + 2) % 18]
        rng = np.random.default_rng(73091 + 100 * subject + fold)
        # The same permutation is applied to EEG, both labels and all subbands.
        ids = rng.permutation(400)
        classes = np.tile(LABELS, 2)[ids]
        blocks = np.repeat(train, 200)[ids]
        calibration = raw[classes, blocks]
        filtered = np.stack([band[classes, blocks] for band in bands])
        model = NineChannel400Decoder(calibration, filtered, classes,
                                      calibration_blocks=blocks, rows=ROWS, donor_cache=cache)
        order = rng.permutation(200)
        query = raw[order, fold]
        bank = np.stack([band[order, fold] for band in bands])
        scores = model.scores_both(query, bank)
        for name, score in zip(METHODS, scores, strict=True):
            totals[name] += check_scores(score, expected, fold, order, name)
        # Verify the result when a query arrives alone and nothing past sample 159 is available.
        single = query[:1].copy()
        single_bank = bank[:, :1].copy()
        single[..., 160:] = np.nan
        single_bank[..., 160:] = np.nan
        for name, one, batch in zip(METHODS, model.scores_both(single, single_bank), scores, strict=True):
            maximum_error = max(maximum_error, float(np.abs(one - batch[:1]).max()))
            if (not np.allclose(one, batch[:1], atol=.0015, rtol=.0002)
                    or one.argmax() != batch[0].argmax()):
                raise ValueError(f"{name}: singleton replay mismatch for S{subject}, fold {fold + 1}")
    return dict(subject=subject, folds=18, queries=3600, singleton_checks_per_method=18,
                reference_sha256=sha256(reference_file.read_bytes()).hexdigest(),
                max_abs_singleton_score_difference=maximum_error,
                correct={name: dict(joint=int(h[0]), known_region_five=int(h[1]))
                         for name, h in totals.items()})


def run_subject(cache, predictions, subject):
    with threadpool_limits(limits=1):
        return replay_subject(cache, predictions, subject)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, default=RESULTS / "predictions")
    parser.add_argument("--report", type=Path, default=RESULTS / "replay.json")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    cache = args.cache.resolve()
    verify_cache(cache, SUBJECTS)
    reports = []
    with ProcessPoolExecutor(max_workers=min(args.jobs, len(SUBJECTS))) as workers:
        pending = [workers.submit(run_subject, cache, args.predictions, s) for s in SUBJECTS]
        for future in as_completed(pending):
            report = future.result()
            reports.append(report)
            print(f"S{report['subject']:02d}: verified all 18 folds", flush=True)
    reports.sort(key=lambda row: row["subject"])
    record = dict(test_subjects=list(SUBJECTS), donor_subjects=[2, 3, 4, 5],
                  folds=180, queries=36000, personal_calibration_trials=400,
                  channel_rows_one_based=list(ROWS), cutoff_samples=160, decision_samples=125,
                  correct={name: {key:sum(r["correct"][name][key] for r in reports)
                                  for key in ("joint", "known_region_five")} for name in METHODS},
                  all_joint_and_within_region_predictions_matched=True, subjects=reports)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temp = args.report.with_suffix(".tmp")
    temp.write_bytes((json.dumps(record, indent=2) + "\n").encode("utf-8"))
    temp.replace(args.report)


if __name__ == "__main__":
    main()
