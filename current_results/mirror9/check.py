"""Pair the two montages on the same S6–S15 test trials in official target order."""
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
SUBJECTS = tuple(range(6, 16))
METHODS = ("full", "uncorrected", "asymmetric_b")
LEFT = (7, 12, 14, 19, 28, 32, 33, 34, 57)
RIGHT = (1, 2, 25, 30, 32, 33, 34, 47, 58)
LABELS = np.arange(200)
EVENT = LABELS // 5
FIXATION = LABELS % 5
POSITIONS = ("right", "down", "left", "up", "center")


def check_csv(path, items):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=items[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(items)
    if path.read_bytes() != stream.getvalue().encode("utf-8"):
        raise ValueError(f"Computed rows differ from {path.name}")


def read_scores(path, subject, rows):
    with np.load(path, allow_pickle=False) as z:
        folds = np.arange(18)
        assert tuple(z["rows"]) == rows and int(z["subject"]) == subject, path
        assert tuple(z["template_donors"]) == (2, 3, 4, 5), path
        assert int(z["calibration_trials"]) == 400, path
        assert np.array_equal(z["test"], folds), path
        assert np.array_equal(z["train"], (folds[:, None] + [1, 2]) % 18), path
        result = {}
        for method in METHODS:
            joint, five = z[method], z[method + "_five"]
            assert joint.shape == five.shape == (18, 200), path
            assert joint.dtype.kind in "ui" and joint.min() >= 0 and joint.max() < 200
            assert five.dtype.kind in "ui" and five.min() >= 0 and five.max() < 5
            region = joint // 5 == EVENT
            assert np.all((joint % 5 == five) | ~region)
            result[method] = dict(joint_200=joint == LABELS, region=region,
                                  known_region_five=five == FIXATION)
    return result


def record(subject, method, metric, left, right):
    n = left.size
    lhit, rhit = int(left.sum()), int(right.sum())
    return dict(subject=subject, method=method, metric=metric, n=n, left_correct=lhit,
                right_correct=rhit, left_pct=100*lhit/n, right_pct=100*rhit/n,
                delta_right_minus_left_pp=100*(rhit-lhit)/n,
                right_only=int((~left & right).sum()), left_only=int((left & ~right).sum()))


def summarize(items, method, metric):
    rs = [r for r in items if r["method"] == method and r["metric"] == metric]
    assert [r["subject"] for r in rs] == list(SUBJECTS)
    delta = np.array([r["delta_right_minus_left_pp"] for r in rs])
    n = sum(r["n"] for r in rs)
    left = sum(r["left_correct"] for r in rs)
    right = sum(r["right_correct"] for r in rs)
    mean = delta.mean()
    half = t.ppf(.975, len(delta)-1) * delta.std(ddof=1) / np.sqrt(len(delta))
    assert np.isclose(mean, (right-left)*100/n)
    return dict(method=method, metric=metric, trials=n, left_correct=left, right_correct=right,
                left_pct=100*left/n, right_pct=100*right/n, delta_right_minus_left_pp=mean,
                paired_ci95_low=mean-half, paired_ci95_high=mean+half, right_wins=int((delta>0).sum()),
                ties=int((delta==0).sum()), left_wins=int((delta<0).sum()),
                right_only=sum(r["right_only"] for r in rs), left_only=sum(r["left_only"] for r in rs))


def main():
    left_results = ROOT.parents[1] / "asymmetric_nine" / "results"
    left_dir = left_results / "predictions"
    left_replay = left_results / "replay.json"
    right_dir = ROOT / "predictions"
    with ZipFile(ROOT / "weights.zip") as pack:
        fusion = hashlib.sha256(pack.read("fusion.json")).hexdigest()
        single = hashlib.sha256(pack.read("single_repeat.json")).hexdigest()
    items, by_position, hashes = [], [], {}
    source = json.loads(left_replay.read_text(encoding="utf-8"))
    reference_hashes = {r["subject"]: r["reference_sha256"] for r in source["subjects"]}
    for subject in SUBJECTS:
        filename = f"S{subject:02d}.npz"
        lhs, rhs = left_dir / filename, right_dir / filename
        left = read_scores(lhs, subject, LEFT)
        right = read_scores(rhs, subject, RIGHT)
        with np.load(rhs, allow_pickle=False) as reference:
            if reference["weights_sha256"].item() != fusion or reference["single_sha256"].item() != single:
                raise ValueError(f"Right-layout weight identity differs in {filename}")
        hashes[filename] = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (lhs, rhs)]
        assert hashes[filename][0] == reference_hashes[subject]
        for method in METHODS:
            for metric in left[method]:
                x, y = left[method][metric], right[method][metric]
                items.append(record(subject, method, metric, x, y))
                if method == "full" and metric in ("joint_200", "known_region_five"):
                    for i, position in enumerate(POSITIONS):
                        mask = FIXATION == i
                        by_position.append(record(subject, method, metric+"_"+position,
                                                  x[:, mask], y[:, mask]))
    summary = [summarize(items, method, metric) for method in METHODS
               for metric in ("joint_200","region","known_region_five")]
    assert [r["left_correct"] for r in summary] == [24844,34735,25482,24743,34743,25373,20321,34433,21027]
    pos_summary = [summarize(by_position, "full", metric+"_"+p)
                   for metric in ("joint_200","known_region_five") for p in POSITIONS]
    check_csv(ROOT / "paired.csv", summary)
    check_csv(ROOT / "subjects.csv", items)
    check_csv(ROOT / "positions.csv", pos_summary)
    if json.loads((ROOT / "prediction_hashes.json").read_text(encoding="utf-8")) != hashes:
        raise ValueError("Prediction archives differ from the paired study")
    for row in summary:
        print(row["method"],row["metric"],row["right_correct"],"/",row["trials"],"delta (pp)",round(row["delta_right_minus_left_pp"],3))


if __name__ == "__main__":
    main()
