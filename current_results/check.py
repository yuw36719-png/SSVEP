"""Recount supplementary SSVEP results from released trial decisions."""
import csv
from pathlib import Path
from runpy import run_module

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PEOPLE = list(range(6, 16))
TARGET = np.arange(200)
REGION, POSITION = np.divmod(TARGET, 5)
NAMES = ("right", "down", "left", "up", "center")
BLOCK = np.arange(18)
LEFT9 = [7, 12, 14, 19, 28, 32, 33, 34, 57]
LEFT21 = sorted([*LEFT9, 21, 20, 50, 17, 6, 49, 51, 39, 18, 43, 45, 35])


def records(study, name):
    with (HERE / study / f"{name}.csv").open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_values(row, **expected):
    for key, value in expected.items():
        if not np.isclose(float(row[key]), value, rtol=0, atol=1e-8):
            raise ValueError(f"{key}: expected {value}, stored {row[key]} in {row}")


def layout_trials(study, people, rows, train):
    with np.load(HERE / study / "predictions.npz", allow_pickle=False) as archive:
        for key, values in (("subject", people), ("rows", rows), ("test", BLOCK), ("train", train)):
            np.testing.assert_array_equal(archive[key], values, err_msg=study)
        return {key: archive[key] for key in archive.files}


def mask(position):
    return np.ones(200, bool) if position == "all" else POSITION == NAMES.index(position)


def correct(joint, five):
    return {"joint_200": joint == TARGET, "region": joint // 5 == REGION,
            "known_region_five": five == POSITION}


def paired(winner, reference):
    delta = (winner.astype(float) - reference).reshape((len(PEOPLE), -1)).mean(axis=1) * 100
    half = t.ppf(.975, len(PEOPLE) - 1) * delta.std(ddof=1) / np.sqrt(len(PEOPLE))
    return delta.mean(), delta.mean() - half, delta.mean() + half


def check_low_budget():
    study = "low_budget"
    people = [1, *PEOPLE]
    data = layout_trials(study, people, LEFT9, (BLOCK + 1) % 18)
    groups = {}
    for budget, count in (("full", 200), ("sparse", 40)):
        ids = data[budget + "_calibration_ids"]
        if len(np.unique(ids)) != count or not np.isin(ids, TARGET).all():
            raise ValueError("Invalid calibration targets")
        joint = data[budget + "_joint"]
        five = data[budget + "_five"] == POSITION
        routed = data[budget + "_routed"]
        route_ok = routed // 5 == REGION
        all_trials = np.ones_like(joint, bool)
        metrics = {"three_region": (route_ok, all_trials), "oracle_five": (five, all_trials),
                   "nine_joint_200": (joint == TARGET, all_trials),
                   "nine_joint_region": (joint // 5 == REGION, all_trials),
                   "nine_marginal_region": (data[budget + "_marginal_region"] == REGION, all_trials),
                   "anchored_200": (routed == TARGET, all_trials),
                   "five_if_three_region_correct": (five, route_ok)}
        groups[budget] = (ids, metrics)
    for table in ("subjects", "group", "positions"):
        for row in records(study, table):
            ids, metrics = groups[row["budget"]]
            hits, eligible = metrics[row["metric"]]
            selected = mask(row["position"])
            if row["subset"] != "all":
                selected &= np.isin(TARGET, ids) == (row["subset"] == "seen40")
            participant = people.index(int(row["subject"][1:])) if table == "subjects" else slice(1, None)
            eligible = eligible[participant] & selected
            check_values(row, n_correct=(hits[participant] & eligible).sum(), n_eligible=eligible.sum())


def check_ablations():
    study = "ablations400"
    data = layout_trials(study, PEOPLE, LEFT9, (BLOCK[:, None] + [1, 2]) % 18)
    metrics = {"fixed_three": {"region": data["three_region"] == REGION}}
    for name in ("fb_tdca", "repeat_b", "previous_logits", "readout", "fusion", "optimized"):
        joint, five, routed = np.moveaxis(data[name], 2, 0)
        metrics[name] = {"joint_200": joint == TARGET, "region_of_joint": joint // 5 == REGION,
                         "known_region_five": five == POSITION, "fixed_three_then_five": routed == TARGET}
    for name in ("subjects", "positions", "group"):
        for row in records(study, name):
            hits = metrics[row["method"]][row["metric"]]
            if name != "group":
                hits = hits[PEOPLE.index(int(row["subject"]))][..., mask(row.get("position", "all"))]
                check_values(row, hits=hits.sum(), n=hits.size)
            else:
                check_values(row, trials=hits.size)
            check_values(row, percent=100 * hits.mean())
    for row in records(study, "paired"):
        delta, low, high = paired(metrics[row["method"]][row["metric"]],
                                  metrics[row["comparator"]][row["metric"]])
        check_values(row, delta_pp=delta, ci95_low_pp=low, ci95_high_pp=high)


def released(directory, method):
    all_hits = {}
    for subject in PEOPLE:
        with np.load(REPO / directory / f"S{subject:02d}.npz", allow_pickle=False) as z:
            if int(z["subject"]) != subject:
                raise ValueError("Misordered participant")
            for key, a in correct(z[method], z[method + "_five"]).items():
                all_hits.setdefault(key, []).append(a)
    return {key: np.stack(values) for key, values in all_hits.items()}


def check_weights_and_layout_controls():
    train = np.stack([BLOCK[BLOCK != test] for test in BLOCK])
    weights = layout_trials("weights17", PEOPLE, LEFT9, train)
    previous = layout_trials("mixed21_control", PEOPLE, LEFT21, train)
    study = "weights17"
    two = {k: released("asymmetric_nine/results/predictions", k) for k in ("full", "uncorrected")}
    seventeen = {k: released("montage17/results/left9_05", k) for k in two}
    two["frozen_2"] = two["full"]
    seventeen["frozen_2"] = correct(weights["joint"], weights["five"])
    for name in ("subjects", "paired", "positions"):
        for row in records(study, name):
            method, metric = row["method"], row["metric"]
            area = mask("all")
            if name == "positions":
                metric, fixation = metric.rsplit("_", 1)
                area = mask(fixation)
            old, new = two[method][metric][..., area], seventeen[method][metric][..., area]
            if name == "subjects":
                i = PEOPLE.index(int(row["subject"]))
                old, new = old[i], new[i]
            else:
                delta, low, high = paired(new, old)
                check_values(row, delta_pp=delta, paired_ci95_low=low, paired_ci95_high=high)
            check_values(row, correct_2=old.sum(), correct_17=new.sum(), trials=new.size,
                         only_2=(old & ~new).sum(), only_17=(~old & new).sum())
    study = "mixed21_control"
    mixtures = {"previous_left": correct(previous["joint"], previous["five"]),
                "mixed": released("montage17/results/mixed21_05", "full"),
                "mixed_without_correction": released("montage17/results/mixed21_05", "uncorrected")}
    for name in ("subjects", "group"):
        for row in records(study, name):
            hits = mixtures[row["setting"]][row["metric"]][..., mask(row["position"])]
            if name == "subjects":
                hits = hits[PEOPLE.index(int(row["subject"]))]
            check_values(row, correct=hits.sum(), trials=hits.size, percent=100 * hits.mean())
    for row in records(study, "paired"):
        new, old = (mixtures[row[k]][row["metric"]] for k in ("setting", "reference"))
        delta, low, high = paired(new, old)
        check_values(row, mixed_only=(new & ~old).sum(), reference_only=(old & ~new).sum(),
                     delta_pp=delta, lower95=low, upper95=high)


def main():
    check_low_budget()
    check_ablations()
    check_weights_and_layout_controls()
    for study in ("paper9", "mirror9"):
        run_module(f"current_results.{study}.check", run_name="__main__")
    print("Verified six supplementary experiment groups.")


if __name__ == "__main__":
    main()
