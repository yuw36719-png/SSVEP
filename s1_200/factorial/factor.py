"""Factorial intervention on calibration, common waveform and final ridge donor set.

The existing reader and spatial training are from the locked S1 implementation.
Fit accepts only training records. A query is never supplied to a fitting step.
"""
import argparse
import itertools
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
sys.path.insert(0, str(SOURCE))

import numpy as np
import experiment as exp
import migration as m

SETTINGS = json.loads((HERE/"config.json").read_text(encoding="utf-8"))
OLD = SOURCE/"runs"/"s1_v1"/"limited"
ARCHIVES = HERE/"folds"


def factorial_field(mean, base, position_common, position_kernel):
    """Use the chosen donor's center on the RHS, and restore the recipient's center."""
    _, times, features = mean.shape
    eeg = mean.reshape(40, 5, times, features)
    centre_axes = 0 if position_common else (0, 1)
    centre = eeg.mean(axis=centre_axes, keepdims=True)
    rhs = base.design.transpose(0, 2, 1)[:, None] @ (eeg-centre)
    if position_kernel:
        pooled = (base.kernel @ rhs.reshape(40, -1)).reshape(rhs.shape)
    else:
        pooled = (base.kernel @ rhs.sum(axis=1).reshape(40, -1)).reshape(40, 1, rhs.shape[2], features)
    coefficients_rhs = pooled / base.divisor[:, None, None, None]
    field = centre + base.reconstruct[:, None] @ coefficients_rhs
    return np.broadcast_to(field, eeg.shape).reshape(mean.shape)


def spatial_groups():
    groups = []
    for freq in np.array_split(np.sort(m.BLOCK_FREQ), 2):
        ids = np.flatnonzero(np.isin(m.FREQ, freq))
        near = np.exp(-.5*((m.FREQ-m.FREQ[ids].mean())/m.CFG.metric_width)**2)
        groups.append((ids, m.CFG.global_share + (1-m.CFG.global_share)*near))
    return groups


def fit_reader(observed, aligned, center, ref_cov, scan, samples, position_common,
               position_kernel, groups):
    kernel_mode = "adapted" if position_kernel else "original"
    base = m.operator(samples, scan, kernel_mode)
    phase = np.repeat(m.effective_phase(scan), 5)
    bands = []
    for obs, train in zip(observed, aligned):
        field = factorial_field(train.mean(0), base, position_common, position_kernel)
        regions = []
        for ids, metric in groups:
            model = m.DelayBand().fit(obs, train, np.ones(200), m.FREQ, phase, m.CFG, field, metric)
            patterns = model.pattern[ids, m.CFG.jitter].reshape(len(ids), -1).T
            pattern = np.ascontiguousarray(patterns, dtype=np.float32)
            regions.append((ids, model.w.astype(np.float32), pattern, None))
        bands.append(regions)
    return m.PersonalReader(bands, center, ref_cov, samples, scan, kernel_mode)


def readers(raw_train, filtered_train, samples):
    expected = (2, 200, 9, 185)
    if raw_train.shape != expected or filtered_train.shape != (5, *expected):
        raise ValueError((raw_train.shape, filtered_train.shape))
    ref = m.covariance(m.covariance_input(raw_train.reshape(-1, 9, 185), samples),
                       m.BANDS["wide"], False).mean(0)
    observed = [m.patch_filtered(x, samples) for x in filtered_train]
    groups = spatial_groups()
    for early, mode in enumerate(("original", "adapted")):
        scan = m.estimate_scan(observed, mode, samples)
        aligned, lags = m.align(observed, mode, samples, scan)
        center = m.lag_prior(lags)
        for common, kernel in itertools.product((0, 1), repeat=2):
            model = fit_reader(observed, aligned, center, ref, scan, samples, common, kernel, groups)
            yield f"{early}{common}{kernel}", model


def run_fold(task):
    samples, k = task
    stem = f"T{samples:03d}_block{k+1:02d}"
    destination = ARCHIVES/(stem+".npz")
    metadata = destination.with_suffix(".json")
    if destination.exists() and metadata.exists():
        old = json.loads(metadata.read_text(encoding="utf-8"))
        if old["sha256"] != exp.digest(destination):
            raise ValueError(f"Modified archive: {destination}")
        return stem+" cached"
    tr = exp.blocks("limited", k)
    old_path = OLD/destination.name
    reference_meta = json.loads(old_path.with_suffix(".json").read_text(encoding="utf-8"))
    if (exp.digest(old_path) != reference_meta["scores_sha256"] or
            reference_meta["train_blocks_one_based"] != (tr+1).tolist() or
            reference_meta["test_block_one_based"] != k+1):
        raise ValueError("Archived reference does not match locked split")
    raw = np.load(exp.CACHE/"raw.npy", mmap_mode="r")
    banks = [np.load(exp.CACHE/f"band{i}.npy", mmap_mode="r") for i in range(1, 6)]
    raw_train = np.ascontiguousarray(raw[:,tr].transpose(1,0,2,3))
    train_banks = np.stack([x[:,tr].transpose(1,0,2,3) for x in banks])
    order = np.random.default_rng(exp.CFG["seed"]+samples*100+k).permutation(200)
    inverse = np.argsort(order)
    query = np.ascontiguousarray(raw[order,k])
    query_bank = np.stack([x[order,k] for x in banks])
    scores, endpoints = {}, {}
    start = time.perf_counter()
    scans = {}
    stamps = {"start_utc":exp.now()}
    for switches, reader in readers(raw_train, train_banks, samples):
        mat = reader.scores(query, query_bank)[inverse]
        if mat.shape != (200, 200) or not np.isfinite(mat).all():
            raise ValueError("Incomplete candidate scores")
        if switches in ("000", "111"):
            name = {"000":"original", "111":"adapted"}[switches]
            with np.load(old_path, allow_pickle=False) as cache:
                previous = cache[name]
            error = float(np.max(np.abs(mat-previous)))
            pred_equal = bool(np.array_equal(mat.argmax(1), previous.argmax(1)))
            if error > SETTINGS["endpoint_max_abs_tolerance"] or not pred_equal:
                raise ArithmeticError((stem, switches, error, pred_equal))
            endpoints[switches] = {"max_abs":error, "predictions_equal":pred_equal,
                                   "score_array_exact":bool(np.array_equal(mat, previous))}
        scores[switches] = mat
        scans[switches[0]] = reader.scan_ms
    tmp = destination.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **scores)
    os.replace(tmp, destination)
    elapsed = time.perf_counter()-start
    stamps.update(end_utc=exp.now(), elapsed_seconds=elapsed, endpoints=endpoints, scan_ms=scans,
                  sha256=exp.digest(destination), reference_sha256=reference_meta["scores_sha256"],
                  train_blocks_one_based=(tr+1).tolist(), test_block_one_based=k+1,
                  window_samples=samples)
    exp.json_write(metadata, stamps)
    return f"{stem} {elapsed:.2f}s"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1,5), default=4)
    args = parser.parse_args()
    ARCHIVES.mkdir(exist_ok=True)
    reference = json.loads((OLD/"provenance.json").read_text(encoding="utf-8"))
    for package, pinned in exp.CFG["dependencies"].items():
        if version(package) != pinned:
            raise ValueError(f"{package} does not match lock")
    for filename, expected in reference["code_sha256"].items():
        if exp.digest(SOURCE/filename) != expected:
            raise ValueError(f"Source has changed: {filename}")
    for name, expected in reference["filter_cache_sha256"].items():
        if exp.digest(exp.CACHE/name) != expected:
            raise ValueError(f"EEG cache has changed: {name}")
    fingerprint = {"factor.py":exp.digest(Path(__file__)),
                   "config.json":exp.digest(HERE/"config.json"),
                   "locked_provenance":exp.digest(OLD/"provenance.json")}
    prov = HERE/"provenance.json"
    if prov.exists():
        if json.loads(prov.read_text(encoding="utf-8"))["hashes"] != fingerprint:
            raise ValueError("New source requires a fresh result directory")
    else:
        exp.json_write(prov, dict(hashes=fingerprint, input=reference["source_sha256"], python=sys.version,
                                  system=platform.platform(), threads=exp.portable_blas_info(), seed=exp.CFG["seed"],
                                  created_utc=exp.now(), original_split=reference["split"], settings=SETTINGS))
    def log(message):
        print(message, flush=True)
        with (HERE/"run.log").open("a", encoding="utf-8") as out:
            out.write(exp.now()+" "+message+"\n")
    tasks = [(samples, k) for samples in SETTINGS["windows_samples"] for k in range(18)]
    start = time.perf_counter()
    log(f"Starting {len(tasks)} folds, jobs={args.jobs}")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_fold, task) for task in tasks]
        try:
            for future in as_completed(futures):
                log(future.result())
        except BaseException as err:
            log("Failure: "+repr(err))
            for future in futures:
                future.cancel()
            raise
    log(f"Finished in {time.perf_counter()-start:.3f}s")


if __name__ == "__main__":
    main()
