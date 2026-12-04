"""Reproduce the two 21-channel layouts with the authors' full-epoch FB-TDCA protocol."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import os
from pathlib import Path
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy import linalg
from s1_200 import baseline

PAPER = tuple(range(18, 37)) + (60, 64)
MIXED = (4, 6, 12, 14, 16, 17, 20, 21, 23, 28, 30, 32, 33, 34, 39, 44, 47, 50, 51, 57, 58)
LAYOUTS = {"paper21": PAPER, "mixed21": MIXED}
BLOCKS = np.arange(18)
TRAIN = np.stack([BLOCKS[BLOCKS != k] for k in BLOCKS])
TARGETS = np.arange(200)
SAMPLES = 125
INPUT_HASHES = Path(__file__).resolve().parents[2] / "ssvep200_validation" / "inputs.sha256"


def digest(path):
    with path.open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    checksum = sha256()
    while data := stream.read(1 << 20):
        checksum.update(data)
    return checksum.hexdigest()


def original_hashes():
    return {Path(name).name: value for value, name in
            (line.split("  ", 1) for line in INPUT_HASHES.read_text(encoding="utf8").splitlines())}


def augment(embedded, bases):
    """Apply the per-flicker temporal projector and center each training trial."""
    projected = np.empty_like(embedded)
    for group, q in enumerate(bases):
        ids = slice(5 * group, 5 * group + 5)
        projected[ids] = (embedded[ids] @ q) @ q.T
    joined = np.concatenate((embedded, projected), axis=-1)
    return joined - joined.mean(axis=-1, keepdims=True)


def scatter(x):
    rows = np.ascontiguousarray(x.transpose(1, 0, 2)).reshape(x.shape[1], -1)
    return rows @ rows.T


def all_folds(band, bases):
    """Use only the retained block moments to fit each of the 18 TDCA models."""
    channels = band.shape[2]
    moments = np.stack([scatter(augment(baseline._embedded(band[:,k], SAMPLES, True), bases)) for k in BLOCKS])
    scores = np.empty((18, 200, 200))
    for k, train in enumerate(TRAIN):
        mean = band[:,train[0]].copy()
        for j in train[1:]:
            mean += band[:,j]
        mean /= len(train)
        means = baseline._embedded(mean, SAMPLES, True)
        joined = augment(means, bases)
        mean_scatter = scatter(joined) / len(TARGETS)
        sw = moments[train].sum(axis=0) / (len(train)*len(TARGETS)) - mean_scatter
        grand = joined.mean(axis=0)
        sb = mean_scatter - grand @ grand.T
        values, vectors = linalg.eig(linalg.solve(sw, sb))
        chosen = vectors[:, np.argsort(values.real)[::-1][:channels]]
        if np.max(abs(chosen.imag)) > 1e-8:
            raise ArithmeticError("Nonreal TDCA spatial filters")
        spatial = np.ascontiguousarray(chosen.real)
        templates = spatial.T @ means
        projected = np.empty_like(templates)
        norm = np.empty(200)
        for group, q in enumerate(bases):
            ids = slice(5*group, 5*group+5)
            wave = templates[ids]
            with_q = wave @ q
            projected[ids] = wave + with_q @ q.T
            norm[ids] = (wave*wave).sum(axis=(1,2)) + (with_q*with_q).sum(axis=(1,2))
        model = (spatial, projected.reshape(200,-1), norm)
        scores[k] = baseline._query_band(band[:,k], SAMPLES, bases, model)
    return scores


def decisions(scores):
    matrix = scores.reshape(-1, 200, 40, 5)
    return scores.argmax(axis=-1).astype(np.uint8), matrix[:,TARGETS,TARGETS//5].argmax(axis=-1).astype(np.uint8)


def run_subject(task):
    offline, out, subject = task
    start = perf_counter()
    source = offline / f"S{subject}.mat"
    file_hash = digest(source)
    if original_hashes().get(source.name) != file_hash:
        raise ValueError(f"Unexpected MAT SHA-256 for {source.name}")
    union = tuple(sorted(set(PAPER) | set(MIXED)))
    raw = baseline.load_offline(source, union)
    # Each epoch and physical electrode is filtered independently. Preparing the
    # union once gives both layouts exactly the same filtered samples at shared sites.
    filtered = baseline.prepare_bands(raw)
    del raw
    reference_block = (subject-1) % 18
    record = dict(subject=subject, test=BLOCKS, train=TRAIN, source_sha256=file_hash,
                  input_samples=185, response_samples=SAMPLES, latency_samples=35,
                  calibration_trials=3400, direct_test_block=reference_block)
    bases = baseline._bases(SAMPLES)
    for name, rows in LAYOUTS.items():
        indices = [union.index(row) for row in rows]
        bands = [np.take(band, indices, axis=2) for band in filtered]
        scores = np.zeros((18,200,200))
        for j, band in enumerate(bands):
            value = all_folds(band, bases)
            scores += ((j+1.)**-1.25 + .25)*value*np.abs(value)
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite FB-TDCA scores in S{subject}, {name}")
        # Direct reference: the same repository port, independently fitting all
        # five bands for one held-out block without sharing across-fold scatter.
        reference = baseline.tdca_scores(bands, TRAIN[reference_block], [reference_block], SAMPLES)
        paired = scores[[reference_block]]
        absolute = float(np.max(np.abs(reference-paired)))
        if (not np.allclose(reference, paired, rtol=2e-5, atol=1e-8) or
                any(not np.array_equal(a,b) for a,b in zip(decisions(reference), decisions(paired), strict=True))):
            raise ArithmeticError(f"Direct-fit disagreement, S{subject}/{name}: {absolute}")
        joint, five = decisions(scores)
        record.update({f"{name}_joint": joint, f"{name}_five": five, f"{name}_rows": rows,
                       f"{name}_direct_max_abs": absolute})
        del bands, scores
    out.mkdir(parents=True, exist_ok=True)
    final = out/f"S{subject:02d}.npz"
    tmp = final.with_suffix(f".{os.getpid()}.pending")
    with tmp.open("wb") as h:
        np.savez_compressed(h, **record)
    tmp.replace(final)
    return subject, round(perf_counter()-start, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-dir", required=True, type=Path, help="Official offline directory containing S1.mat to S15.mat")
    parser.add_argument("--output", required=True, type=Path, help="Directory for one paired prediction archive per subject")
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1,16)))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.subjects)) != len(args.subjects) or not set(args.subjects) <= set(range(1,16)):
        parser.error("Use unique subject IDs in 1..15 and at least one worker")
    work = [(args.offline_dir.resolve(), args.output.resolve(), s) for s in args.subjects]
    with ProcessPoolExecutor(max_workers=min(args.workers, len(work))) as pool:
        jobs = [pool.submit(run_subject, task) for task in work]
        for job in as_completed(jobs):
            subject, wall = job.result()
            print(f"S{subject:02d}: 36 layout-folds, {wall:.1f} s", flush=True)


if __name__ == "__main__":
    main()
