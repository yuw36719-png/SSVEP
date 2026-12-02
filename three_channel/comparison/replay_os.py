"""Pair B_noG and OS_selected predictions, optionally verifying archived OS branches."""
import argparse
import hashlib
import io
import json
from contextlib import nullcontext
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np


OS_ROOT = "原始结果/review_followup_20261130/os"
PRED_ROOT = "原始结果/compact_ablation_20261201/predictions"
DEVELOPMENT = [1, 7, 12, 18, 23, 29, 34]
MONTAGES = list(combinations("POZ PZ PO3 PO5 PO4 PO6 O1 OZ O2".split(), 3))
TRUE_KEYS = np.arange(40)
SEED = 20261201
BOOTSTRAP_SAMPLES = 100_000


def npz(data):
    return np.load(io.BytesIO(data), allow_pickle=False)


def check(condition, description):
    if not condition:
        raise ValueError(description)


def equal(left, right, description):
    check(np.array_equal(left, right), description)


def validate_labels(labels, shape, name):
    check(labels.shape == shape and labels.dtype.kind in "iu" and
          labels.min() >= 0 and labels.max() < 40, f"Unexpected class keys: {name}")


def verify_selection(archive):
    """Derive the layout from the original seven-person development keys."""
    lock_data = archive.read(f"{OS_ROOT}/selection.json")
    lock = json.loads(lock_data)
    equal(lock["development"], DEVELOPMENT, "Development subjects changed")
    digest = hashlib.sha256()
    ranking = []
    for layout, channels in enumerate(MONTAGES):
        with npz(archive.read(f"{OS_ROOT}/grid/L{layout:02d}.npz")) as grid:
            keys = grid["pred"]
            validate_labels(keys, (7, 6, 5, 40), f"grid layout {layout}")
            equal(grid["development"], DEVELOPMENT, "Grid development subjects changed")
            equal(grid["channels"], channels, "Grid electrodes changed")
            check(int(grid["layout_id"]) == layout, "Grid layout ID changed")
            hits = (keys == TRUE_KEYS).sum(axis=(1, 2, 3))
            equal(hits, grid["correct"], "Grid hits changed")
            digest.update(np.ascontiguousarray(keys, dtype="u1").tobytes())
            ranking.append(dict(layout_id=layout, channels=list(channels),
                                hits=int(hits.sum()), individual_hits=hits.tolist()))
    ranking.sort(key=lambda row: (-row["hits"], row["layout_id"]))
    check(ranking == lock["ranking"], "Locked ranking does not match development decisions")
    check(digest.hexdigest() == lock["selection_key_sha256"], "Development hash mismatch")
    winner = ranking[0]
    check(winner["layout_id"] == lock["layout_id"] == 23 and
          winner["channels"] == lock["channels"], "Unexpected confirmation layout")
    return winner, hashlib.sha256(lock_data).hexdigest()


def unit(scores):
    return scores / np.maximum(np.linalg.norm(scores, axis=-1, keepdims=True), 1e-12)


def replay_os(archive, dataset, subject, heldout, donors, shape, winner, lock_sha):
    name = f"S{subject:02d}.npz"
    layout = winner["layout_id"]
    stem = f"{dataset}/L{layout:02d}/{name}"
    neural_data = archive.read(f"{OS_ROOT}/neural_final/{stem}")
    classic_data = archive.read(f"{OS_ROOT}/classic/{stem}")
    final_data = archive.read(f"{OS_ROOT}/final/{dataset}/{name}")
    with npz(neural_data) as neural, npz(classic_data) as classic, npz(final_data) as final:
        for part in (neural, classic, final):
            equal(part["channels"], winner["channels"], f"{stem}: electrodes")
            check(int(part["subject"]) == subject and int(part["raw_samples"]) == 125,
                  f"{stem}: subject or window")
        check(str(classic["dataset"]) == str(final["dataset"]) == dataset, f"{stem}: cohort")
        check(int(classic["layout"]) == int(neural["layout_id"]) == int(final["layout_id"]) == layout,
              f"{stem}: layout")
        equal(neural["donors"], donors, f"{stem}: neural donors")
        equal(classic["source"], donors, f"{stem}: classic donors")
        for part in (neural, classic):
            equal(part["heldout"], heldout, f"{stem}: held-out subjects")
        check(str(final["selection_sha256"]) == lock_sha, f"{stem}: layout lock hash")
        for data, field in ((neural_data, "neural_sha256"), (classic_data, "classic_sha256")):
            check(hashlib.sha256(data).hexdigest() == str(final[field]), f"{stem}: {field}")
        dnn, trca, tdca, stcca = neural["scores"], classic["trca"], classic["tdca"], classic["stcca"]
        for score in (dnn, trca, tdca, stcca):
            check(score.shape == (*shape, 40) and np.isfinite(score).all(), f"{stem}: scores")
        fixed = .5 * (unit(trca) + unit(tdca)) + unit(stcca)
        equal(fixed, classic["classic"], f"{stem}: three-classical-branch sum")
        keys = (unit(dnn) + fixed).argmax(axis=-1)
        equal(keys, final["pred"], f"{stem}: recomputed OS keys")
    return keys


def query_blocks(blocks):
    return [[q for q in range(blocks) if q != calibration] for calibration in range(blocks)]


def read_decoded(folder, dataset, subject, blocks, model):
    path = folder / dataset / f"S{subject:02d}.npz"
    with np.load(path, allow_pickle=False) as decoded:
        check(str(decoded["dataset"]) == dataset and int(decoded["subject"]) == subject and
              str(decoded["model_variant"]) == model, f"{path}: decoder identity")
        equal(decoded["query_blocks"], query_blocks(blocks), f"{path}: query order")
        equal(decoded["calibration_blocks"], np.arange(blocks), f"{path}: calibration order")
        equal(decoded["true_keys"], TRUE_KEYS, f"{path}: target order")
        keys = decoded["predicted_keys"]
        validate_labels(keys, (blocks, blocks - 1, 40), str(path))
    return keys


def read_archived(archive, dataset, subject, blocks, heldout, donors, winner, lock_sha):
    shape = (blocks, blocks - 1, 40)
    os_keys = replay_os(archive, dataset, subject, heldout, donors, shape, winner, lock_sha)
    path = f"{PRED_ROOT}/{dataset}/S{subject:02d}.npz"
    with npz(archive.read(path)) as record:
        check(str(record["dataset"]) == dataset and int(record["subject"]) == subject,
              f"{path}: archived identity")
        equal(record["query_blocks"], query_blocks(blocks), f"{path}: archive block order")
        equal(record["OS_selected"], os_keys, f"{path}: OS key mismatch across archives")
        nog = record["B_noG"]
        validate_labels(nog, shape, path)
    return nog, os_keys


def compare_subject(archive, nog_dir, os_dir, dataset, subject, blocks, heldout, donors, winner, lock_sha):
    stored_nog = stored_os = None
    if archive is not None:
        stored_nog, stored_os = read_archived(archive, dataset, subject, blocks, heldout, donors,
                                              winner, lock_sha)
    nog = read_decoded(nog_dir, dataset, subject, blocks, "B_noG") if nog_dir else stored_nog
    os_keys = read_decoded(os_dir, dataset, subject, blocks, "OS_selected") if os_dir else stored_os
    nog_diff = int(np.count_nonzero(nog != stored_nog)) if nog_dir and archive else 0
    os_diff = int(np.count_nonzero(os_keys != stored_os)) if os_dir and archive else 0
    return int((nog == TRUE_KEYS).sum()), int((os_keys == TRUE_KEYS).sum()), nog_diff, os_diff


def summarize(cohort, results, trials_per_person, has_archive, fresh_nog, fresh_os):
    counts = np.asarray(results, dtype=np.int64)
    n = len(counts)
    left, right = (100 * counts[:, :2] / trials_per_person).T
    delta = 100 * (counts[:, 0] - counts[:, 1]) / trials_per_person
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), BOOTSTRAP_SAMPLES) / n
    def ci(values):
        return np.quantile(values, [.025, .975]).tolist()
    left_resampled = weights @ left
    right_resampled = weights @ right
    return dict(dataset=cohort, participants=n, decisions=n * trials_per_person,
                B_noG_hits=int(counts[:, 0].sum()), OS_selected_hits=int(counts[:, 1].sum()),
                B_noG_pct=float(left.mean()), B_noG_ci95_pct=ci(left_resampled),
                OS_selected_pct=float(right.mean()), OS_selected_ci95_pct=ci(right_resampled),
                paired_gain_pp=float(delta.mean()), paired_ci95_pp=ci(weights @ delta),
                relative_gain_pct=float(100 * (left.mean()/right.mean()-1)),
                relative_ci95_pct=ci(100 * (left_resampled/right_resampled-1)),
                wins=int((delta > 0).sum()), ties=int((delta == 0).sum()), losses=int((delta < 0).sum()),
                replay_OS_keys_different_from_archived=0 if has_archive else None,
                fresh_B_noG_keys_different_from_archived=int(counts[:, 2].sum()) if has_archive and fresh_nog else None,
                fresh_OS_keys_different_from_archived=int(counts[:, 3].sum()) if has_archive and fresh_os else None)


def run(scores_zip=None, nog_dir=None, os_dir=None):
    check(scores_zip or (nog_dir and os_dir), "Supply both decoder directories or a scores ZIP")
    results = []
    winner = {"layout_id": 23, "channels": list(MONTAGES[23])}
    lock_sha = None
    with (ZipFile(scores_zip) if scores_zip else nullcontext()) as archive:
        if archive and "os_confirmation_manifest.json" in archive.namelist():
            manifest = json.loads(archive.read("os_confirmation_manifest.json"))
            check(manifest["format"] == "os-confirmation-v1", "Unknown inputs format")
            hashes = manifest["members_sha256"]
            check(set(archive.namelist()) == set(hashes) | {"os_confirmation_manifest.json"},
                  "Manifest and ZIP member list differ")
            for member, digest in hashes.items():
                check(hashlib.sha256(archive.read(member)).hexdigest() == digest,
                      f"Wrong SHA-256 in slim archive: {member}")
        if archive is not None:
            winner, lock_sha = verify_selection(archive)
        for dataset, people, blocks in (("wang", 35, 6), ("beta", 70, 4)):
            all_people = list(range(1, people + 1))
            if dataset == "wang":
                confirmed = [s for s in all_people if s not in DEVELOPMENT]
                folds = [confirmed[j::4] for j in range(4)]
            else:
                confirmed = all_people
                folds = [all_people[j::5] for j in range(5)]
            rows = []
            for subject in confirmed:
                heldout = next(group for group in folds if subject in group)
                donors = [s for s in all_people if s not in heldout]
                rows.append(compare_subject(archive, nog_dir, os_dir, dataset, subject, blocks, heldout,
                                            donors, winner, lock_sha))
            results.append(summarize(dataset, rows, blocks*(blocks-1)*40, bool(scores_zip),
                                     bool(nog_dir), bool(os_dir)))
    return dict(layout=winner["layout_id"], channels=winner["channels"],
                development_layouts_checked=len(MONTAGES) if scores_zip else 0, development_people=len(DEVELOPMENT),
                winning_development_hits=winner.get("hits"), development_decisions_per_layout=8400 if scores_zip else None,
                B_noG_source="decoder_output" if nog_dir else "archived_predictions",
                OS_source="decoder_output" if os_dir else "archived_neural_and_three_classical_scores",
                confidence_interval="pointwise 95% percentile bootstrap over paired subjects",
                bootstrap_seed=SEED, bootstrap_resamples=BOOTSTRAP_SAMPLES,
                cohorts=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-zip", type=Path, help="Three-channel paper results ZIP or local slim ZIP")
    parser.add_argument("--os-dir", type=Path, help="OS_selected decoder output root containing wang/ and beta/")
    parser.add_argument("--nog-dir", type=Path, help="B_noG decoder output root containing wang/ and beta/")
    parser.add_argument("--out", type=Path, help="Optional new aggregate JSON file; defaults to stdout")
    args = parser.parse_args()
    report = json.dumps(run(args.scores_zip, args.nog_dir, args.os_dir), ensure_ascii=False, indent=2)
    if args.out:
        with args.out.open("x", encoding="utf8") as target:
            target.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
