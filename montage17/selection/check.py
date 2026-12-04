"""Replay the mixed layout search and the recorded five-person development decision."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FIXED = (32, 33, 34)
SEEDS = (FIXED, tuple(sorted((*FIXED, 19, 25, 28, 30))))


def read(name):
    return json.loads((HERE / name).read_bytes())


def score_table():
    with (HERE / "proxy_scores.csv").open(encoding="utf-8", newline="") as stream:
        table = {}
        for row in csv.DictReader(stream):
            subset = tuple(map(int, row["rows_one_based"].split()))
            counts = int(row["full_correct_of_6000"]), int(row["sparse_correct_of_6000"])
            if subset in table or sum(counts) != int(row["sum_of_12000"]):
                raise ValueError(f"Invalid screening record for {subset}")
            table[subset] = counts
    return table


def search(table, sides, n_left, seed):
    chosen = seed
    # O1 and O2 already contribute one each. Oz occupies the remaining midline seat.
    limits = (n_left - 1, 19 - n_left)

    def rank(rows):
        return -sum(table[rows]), rows

    while len(chosen) < 21:
        eligible = set().union(*(side.difference(chosen) for side, limit in zip(sides, limits)
                                 if len(side.intersection(chosen)) < limit))
        chosen = min((tuple(sorted((*chosen, new))) for new in eligible), key=rank)

    while True:
        pool = set(chosen)
        options = (tuple(sorted((pool - {old}) | {new})) for side in sides
                   for old in side & pool for new in side - pool)
        best = min(options, key=rank)
        if sum(table[best]) <= sum(table[chosen]):
            return chosen
        chosen = best


def verify():
    table = score_table()
    finalists = read("finalists.json")
    decision = read("native_decision.json")
    sides = tuple({p[i] for p in finalists["paired_candidate_labels"]} for i in (0,1))
    assert len(table) == finalists["unique_proxy_layouts"] == 4665
    assert table[tuple(finalists["originally_screened_left9"])] == (3275, 2378)
    rankings = {}
    for n in (13,14):
        name = f"r{n}"
        choices = [search(table, sides, n, seed) for seed in SEEDS]
        rows = min(choices, key=lambda c: (-sum(table[c]), c))
        expected = finalists["candidates"][name]
        assert rows == tuple(expected["rows"]) == tuple(decision["candidates"][name]["rows"])
        assert table[rows] == (expected["full_correct"], expected["sparse_correct"])
        with np.load(HERE / f"development_{name}.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["rows"], rows)
            np.testing.assert_array_equal(z["subject"], np.arange(1,6))
            np.testing.assert_array_equal(z["targets"], np.arange(200))
            np.testing.assert_array_equal(z["test"], [0,3,6,9,12,15])
            correct = (z["joint"] == z["targets"]).sum(axis=(1,2))
            five = (z["five"] == z["targets"]%5).sum(axis=(1,2))
        stats = [s for s in decision["per_subject"] if s["candidate"] == name]
        np.testing.assert_array_equal(correct, [s["correct"] for s in stats])
        np.testing.assert_array_equal(five, [s["known_region_five"] for s in stats])
        rankings[name] = (int(correct.sum()), int(five.sum()), sum(table[rows]), -n)
        print(f"{name}: {correct.sum()}/6000, within-region {five.sum()}/6000")
    winner = max(rankings, key=rankings.get)
    frozen = read("selection.json")
    assert decision["winner"] == frozen["winner"] == winner
    assert frozen["rows"] == finalists["candidates"][winner]["rows"]
    for filename, key in (("native_decision.json", "native_decision_sha256"),
                          ("finalists.json", "candidate_proxy_record_sha256")):
        assert hashlib.sha256((HERE/filename).read_bytes()).hexdigest() == frozen[key]
    print(f"Selected {winner}: {frozen['rows']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, help="Recalculate all proxy scores from official S1.mat to S5.mat")
    args = parser.parse_args()
    verify()
    if args.official:
        from .proxy import check_eeg
        check_eeg(args.official, score_table(), read("finalists.json"))
