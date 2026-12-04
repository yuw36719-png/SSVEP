"""Recount the public 17-block predictions and check the four stored result tables."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path

import numpy as np


RESULTS = Path(__file__).resolve().parent / "results"
LEFT = (7, 12, 14, 19, 28, 32, 33, 34, 57)
MIXED = (4, 6, 12, 14, 16, 17, 20, 21, 23, 28, 30, 32, 33, 34, 39, 44, 47, 50, 51, 57, 58)
PROTOCOL = {
    "left9_05": (LEFT, 125, 27541),
    "left9_02": (LEFT, 50, 18362),
    "mixed21_05": (MIXED, 125, 29884),
}
METHODS = ("full", "uncorrected")
METRICS = ("joint_200", "region", "known_region_five")
POSITIONS = ("right", "down", "left", "up", "center")
PEOPLE = tuple(range(6, 16))
TARGET = np.arange(200)
BLOCK = np.arange(18)
TRAIN = np.array([BLOCK[BLOCK != b] for b in BLOCK])
# Quantile t(0.975, df=9) for the equal-subject paired mean, with ten recorded people.
T_975_DF9 = 2.2621571628540993


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def predictions(folder, config):
    rows, length, _ = PROTOCOL[config]
    files = [f"S{s:02d}.npz" for s in PEOPLE]
    ensure(sorted(p.name for p in (folder / config).glob("*.npz")) == files,
           f"Unexpected participant archives for {config}")
    arrays = {method: [] for method in METHODS}
    for person, filename in zip(PEOPLE, files):
        path = folder / config / filename
        with np.load(path, allow_pickle=False) as z:
            ensure(int(z["subject"]) == person and np.array_equal(z["label"], TARGET)
                   and np.array_equal(z["test"], BLOCK) and np.array_equal(z["train"], TRAIN)
                   and np.array_equal(z["rows"], rows) and np.array_equal(z["template_donors"], (2, 3, 4, 5))
                   and int(z["decision_samples"]) == length and int(z["prefix_samples"]) == length + 35
                   and int(z["calibration_trials"]) == 3400, f"Invalid protocol fields in {path}")
            for method in METHODS:
                joint = z[method]
                pos = z[method + "_five"]
                ensure(joint.shape == pos.shape == (18, 200) and joint.dtype == pos.dtype == np.uint8
                       and joint.max() < 200 and pos.max() < 5, f"Invalid predictions in {path}")
                region = joint // 5 == TARGET // 5
                ensure(np.all(~region | (joint % 5 == pos)), f"Inconsistent regional decision in {path}")
                arrays[method].append((joint == TARGET, region, pos == TARGET % 5))
    return {method: np.asarray(data) for method, data in arrays.items()}  # subject,metric,block,target


def number(value):
    return f"{value:.6f}"


def count_record(config, method, metric, values, **fields):
    hits = int(values.sum())
    return dict(config=config, method=method, metric=metric, **fields, correct=hits, trials=values.size,
                percent=number(100 * hits / values.size))


def summary_tables(folder):
    group, subjects, positions, paired = [], [], [], []
    hits = {}
    for config, (_, _, expected) in PROTOCOL.items():
        data = predictions(folder, config)
        ensure(data["full"][:, 0].sum() == expected, f"Reference 200-class count differs for {config}")
        for method in METHODS:
            for i, metric in enumerate(METRICS):
                x = data[method][:, i]
                hits[config, method, metric] = x
                group.append(count_record(config, method, metric, x))
                for s, y in zip(PEOPLE, x):
                    subjects.append(count_record(config, method, metric, y, subject=f"S{s}"))
                for j, label in enumerate(POSITIONS):
                    positions.append(count_record(config, method, metric, x[..., TARGET % 5 == j], position=label))

    contrasts = [(("mixed21_05", "full"), ("left9_05", "full")),
                 (("left9_05", "full"), ("left9_02", "full"))]
    contrasts.extend(((config, "full"), (config, "uncorrected")) for config in PROTOCOL)
    for (a, ma), (b, mb) in contrasts:
        for metric in METRICS:
            x, y = hits[a, ma, metric], hits[b, mb, metric]
            delta = 100 * (x.mean(axis=(1, 2)) - y.mean(axis=(1, 2)))
            mean = delta.mean()
            half = T_975_DF9 * delta.std(ddof=1) / np.sqrt(len(PEOPLE))
            paired.append(dict(config=a, method=ma, reference_config=b, reference_method=mb, metric=metric,
                               subjects=len(delta), matched_trials=x.size, config_only=int((x & ~y).sum()),
                               reference_only=int((y & ~x).sum()), delta_pp=number(mean),
                               lower95_pp=number(mean-half), upper95_pp=number(mean+half),
                               higher=int((delta > 0).sum()), tied=int((delta == 0).sum()), lower=int((delta < 0).sum())))
    return {"group.csv": group, "subjects.csv": subjects, "positions.csv": positions, "paired.csv": paired}


def csv_text(rows):
    out = StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=tuple(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def verify_manifest(folder):
    expected = {f"{name}/S{s:02d}.npz" for name in PROTOCOL for s in PEOPLE}
    expected.update(("group.csv", "subjects.csv", "positions.csv", "paired.csv", "replay_audit.json"))
    seen = set()
    for entry in (folder / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = entry.split("  ", 1)
        ensure(name in expected and name not in seen, f"Invalid checksum manifest entry {name}")
        path = folder / name
        ensure(sha256(path.read_bytes()).hexdigest() == digest, f"Checksum mismatch for {name}")
        seen.add(name)
    ensure(seen == expected, "Missing entries in checksums.sha256")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS, help="Reference result directory")
    parser.add_argument("--write-tables", type=Path, metavar="DIRECTORY",
                        help="Write a fresh copy of the four tables to this directory")
    args = parser.parse_args()
    tables = summary_tables(args.results)
    if args.write_tables:
        args.write_tables.mkdir(parents=True, exist_ok=True)
        for name, rows in tables.items():
            (args.write_tables / name).write_bytes(csv_text(rows).encode("utf-8"))
    else:
        verify_manifest(args.results)
        for name, rows in tables.items():
            ensure((args.results / name).read_text(encoding="utf-8") == csv_text(rows),
                   f"Stored table {name} differs from the predictions")
    for row in tables["group.csv"]:
        if row["method"] == "full" and row["metric"] == "joint_200":
            print(f"{row['config']}: {row['correct']}/{row['trials']} ({float(row['percent']):.2f}%)")
    print(f"{len(PROTOCOL) * len(PEOPLE)} subject archives, {len(PROTOCOL)*18*len(PEOPLE)} folds")


if __name__ == "__main__":
    main()
