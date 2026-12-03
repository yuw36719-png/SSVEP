"""Verify the release archive and compare its 200-way scores with the published decisions."""
import argparse
import csv
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def predictions(folder, subjects):
    groups = {}
    with (HERE / folder / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            subject = row.get("subject", "S1")
            samples = {"0.5": 125, "0.2": 50}[row["window_s"]]
            block = int(row.get("block") or row["test_block"])
            target = int(row["target"])
            if subject not in subjects or not 1 <= block <= 18 or not 1 <= target <= 200:
                raise ValueError("Unexpected trial identity")
            key = (subject, samples, block)
            if key not in groups:
                groups[key] = np.zeros((200, 2), dtype=int)
            values = [int(row["B"]), int(row["FB_TDCA"])]
            if groups[key][target-1, 0] or not all(1 <= v <= 200 for v in values):
                raise ValueError("Duplicate trial or invalid prediction")
            groups[key][target-1] = values
    if len(groups) != 36*len(subjects):
        raise ValueError("Missing test folds")
    return groups


def verify(path):
    expected_hash = (HERE / "release.sha256").read_text(encoding="ascii").split()[0]
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
            raise ValueError("Release ZIP does not match release.sha256")
    used = set()
    guard_files = {f"s1_guard/T{samples:03d}_block01.npz" for samples in (50, 125)}
    total = 0
    with zipfile.ZipFile(path) as archive:
        for folder, subjects in (("two_calibrations", {f"S{i}" for i in range(2,16)}),
                                 ("s1_17_calibrations", {"S1"})):
            for (subject, samples, block), expected in predictions(folder, subjects).items():
                member = f"{folder}/{subject}/T{samples:03d}_block{block:02d}.npz"
                train = ([block % 18 + 1, (block+1) % 18 + 1] if folder == "two_calibrations"
                         else [k for k in range(1, 19) if k != block])
                with np.load(io.BytesIO(archive.read(member)), allow_pickle=False) as scores:
                    if (int(scores["test"]) != block or int(scores["samples"]) != samples or
                            scores["train"].tolist() != train or
                            ("subject" in scores and int(scores["subject"]) != int(subject[1:]))):
                        raise ValueError(f"Incorrect fold identity in {member}")
                    for col, method in enumerate(("adapted", "fb_tdca")):
                        matrix = scores[method]
                        if matrix.shape != (200, 200) or not np.isfinite(matrix).all():
                            raise ValueError(f"Invalid {method} matrix in {member}")
                        if not np.array_equal(matrix.argmax(axis=1)+1, expected[:, col]):
                            raise ValueError(f"{method} predictions disagree in {member}")
                total += len(expected)
                used.add(member)
        if sorted(archive.namelist()) != sorted(used | guard_files):
            raise ValueError("Unexpected or missing release members")
    print(f"Verified ZIP SHA-256, {len(used)} evaluation folds, {total:,} paired predictions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_file", type=Path)
    verify(parser.parse_args().zip_file)
