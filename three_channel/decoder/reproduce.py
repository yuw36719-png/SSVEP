"""Register the frozen B_noG decoder on public EEG and reproduce its 40-class predictions and accuracy."""
import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SIZES = {"wang": 35, "beta": 70}
BLOCKS = {"wang": 6, "beta": 4}
LAYOUT_DEV = {1, 7, 12, 18, 23, 29, 34}


def worker_init(data):
    os.environ["SSVEP_DATA"] = str(data)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(ROOT / "method"))
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def evaluate(job):
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    from common import inputs
    from decoder_nog import enroll, fold_for, initialize

    ds, subject, selected_block, destination, weights, mssame = job
    raw, _, freq, phase, screen = inputs(ds, subject, 3)
    trials = np.ascontiguousarray(raw[..., -125:, :])
    block_count = BLOCKS[ds]
    assert trials.shape == (block_count, 40, 125, 3)
    calibration = list(range(block_count)) if selected_block is None else [selected_block]
    held = [[b for b in range(block_count) if b != c] for c in calibration]
    predictions = np.empty((len(calibration), block_count - 1, 40), dtype=np.uint8)
    fold = fold_for(ds, subject)
    with torch.inference_mode(), threadpool_limits(limits=1):
        shared = initialize(ds, fold, freq, phase, screen, weights, mssame)
        for i, (c, tests) in enumerate(zip(calibration, held)):
            reader = enroll(ds, subject, c, trials[c], freq, phase, screen, shared)
            for q, b in enumerate(tests):
                predictions[i, q] = [reader.classify(window) for window in trials[b]]
    out = destination / ds
    out.mkdir(parents=True, exist_ok=True)
    filename = out / f"S{subject:02d}.npz"
    tmp = out / f".S{subject:02d}.{os.getpid()}.tmp"
    with tmp.open("wb") as f:
        np.savez_compressed(f, dataset=ds, subject=subject, fold=fold, model_variant="B_noG",
                            calibration_blocks=calibration, query_blocks=held,
                            true_keys=np.arange(40, dtype=np.uint8), predicted_keys=predictions)
    os.replace(tmp, filename)
    hashes = [hashlib.sha256(block.tobytes(order="C")).hexdigest() for block in predictions]
    correct = int(np.count_nonzero(predictions == np.arange(40)))
    return dict(dataset=ds, subject=subject, fold=fold, correct=correct, decisions=predictions.size,
                accuracy_pct=100*correct/predictions.size, calibration_blocks=calibration, block_sha256=hashes)


def save_csv(path, rows):
    fields = list(rows[0].keys())
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True, help="EEG directory containing wang/ or beta/")
    cli.add_argument("--dataset", choices=["all", "wang", "beta"], default="all")
    cli.add_argument("--subjects", default="all", help="all or comma-separated one-based subject IDs")
    cli.add_argument("--block", type=int, help="one calibration block, zero-based (default: all rotations)")
    cli.add_argument("--workers", type=int, default=1, help="participants in parallel, 1 CPU thread each")
    cli.add_argument("--out", type=Path, default=Path("results"), help="fresh or empty output directory")
    cli.add_argument("--weights", required=True, type=Path, help="Root of the 40 verified source weight files")
    cli.add_argument("--mssame", required=True, type=Path, help="Directory with the pinned authors' three files")
    args = cli.parse_args()
    from prepare_assets import verify_assets
    weights, mssame = args.weights.resolve(), args.mssame.resolve()
    verify_assets("weights", weights)
    verify_assets("mssame", mssame)
    if args.workers < 1:
        cli.error("--workers must be positive")
    data = args.data.resolve()
    out = args.out.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        cli.error("--out must name a new or empty directory (choose a new output name for a rerun)")
    jobs = []
    for ds in (SIZES if args.dataset == "all" else [args.dataset]):
        if not (data / ds).is_dir():
            cli.error(f"Missing {data / ds}. See README.md for data acquisition.")
        try:
            ids = list(range(1, SIZES[ds]+1)) if args.subjects == "all" else sorted(set(map(int, args.subjects.split(","))))
        except ValueError:
            cli.error("--subjects must be all or comma-separated integers")
        if not ids or min(ids) < 1 or max(ids) > SIZES[ds]:
            cli.error(f"subject outside {ds} range 1..{SIZES[ds]}")
        if args.block is not None and args.block not in range(BLOCKS[ds]):
            cli.error(f"block outside {ds} range 0..{BLOCKS[ds]-1}")
        jobs.extend((ds, s, args.block, out, weights, mssame) for s in ids)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    if args.workers == 1:
        worker_init(data)
        for job in jobs:
            row = evaluate(job)
            results.append(row)
            print(f"{row['dataset']} S{row['subject']:02d}  {row['correct']}/{row['decisions']}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init, initargs=(data,)) as pool:
            for row in pool.map(evaluate, jobs):
                results.append(row)
                print(f"{row['dataset']} S{row['subject']:02d}  {row['correct']}/{row['decisions']}", flush=True)
    # Verification happens after all decisions. The decoder never reads these digests.
    reference = json.loads((ROOT / "expected_nog.json").read_text(encoding="utf8"))
    mismatches = []
    for r in results:
        target = reference[r["dataset"]][str(r["subject"])]
        for block, value in zip(r["calibration_blocks"], r["block_sha256"]):
            if target["block_sha256"][block] != value:
                mismatches.append(dict(dataset=r["dataset"], subject=r["subject"], calibration_block=block))
    save_csv(out/"subjects.csv", [{k:v for k,v in r.items() if k not in {"calibration_blocks","block_sha256"}} for r in results])
    groups = []
    for ds in SIZES:
        rows = [r for r in results if r["dataset"] == ds]
        if not rows:
            continue
        subsets = [("all_selected_subjects", rows)]
        if ds == "wang":
            subsets.append(("layout_confirmation", [r for r in rows if r["subject"] not in LAYOUT_DEV]))
        for name, subset in subsets:
            if subset:
                n = sum(r["decisions"] for r in subset)
                h = sum(r["correct"] for r in subset)
                groups.append(dict(dataset=ds, cohort=name, subjects=len(subset), correct=h,
                                   decisions=n, accuracy_pct=100*h/n))
    save_csv(out/"accuracy.csv", groups)
    summary = dict(model_variant="B_noG", subjects=len(results), decisions=sum(r["decisions"] for r in results),
                   rotations=sum(len(r["calibration_blocks"]) for r in results),
                   mismatched_blocks=mismatches, all_predictions_match_reference=not mismatches)
    (out/"verification.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    for r in groups:
        print(f"{r['dataset']} {r['cohort']}  {r['correct']}/{r['decisions']}  {r['accuracy_pct']:.4f}%")
    if mismatches:
        raise SystemExit(f"{len(mismatches)} rotation digest(s) differ from the archived B_noG predictions; see verification.json")
    print(f"All {summary['decisions']} class decisions matched the archived digests.")


if __name__ == "__main__":
    main()
