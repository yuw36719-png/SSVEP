"""Run the S1 experiment. Blocks and classes in saved filenames/CSVs are one-based."""
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True

import numpy as np
from threadpoolctl import threadpool_info
import baseline

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config.json"
CFG = json.loads(CONFIG.read_text(encoding="utf-8"))
MAT_OVERRIDE = os.environ.get("SSVEP_S1_MAT")
SOURCE = Path(MAT_OVERRIDE).expanduser().resolve() if MAT_OVERRIDE else HERE / CFG["optional_local_npy"]
CACHE = HERE / "data_cache"
ROOT = HERE / "runs"
THREADS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
LABEL = np.arange(200)
ALLBLOCK = np.arange(18)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_write(path, obj):
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def portable_blas_info():
    return [{key: value for key, value in library.items() if key != "filepath"}
            for library in threadpool_info()]


def now():
    return datetime.now(timezone.utc).isoformat()


def prepare():
    CACHE.mkdir(exist_ok=True)
    if not SOURCE.is_file():
        raise FileNotFoundError(
            "Provide the official offline S1.mat via reproduce.py --source-mat or SSVEP_S1_MAT. "
            f"The optional locally prepared nine-channel NPY is absent at {SOURCE}."
        )
    input_hash = digest(SOURCE)
    expected = CFG["data_sha256"] if MAT_OVERRIDE else CFG["input_npy_sha256"]
    if input_hash != expected:
        raise ValueError(f"Unexpected input SHA-256 for {SOURCE}: {input_hash}")
    supplied = {"type": "official_mat" if MAT_OVERRIDE else "selected_npy", "sha256": input_hash}
    identity = {"official_mat_sha256": CFG["data_sha256"],
                "selected_npy_sha256": CFG["input_npy_sha256"],
                "baseline_sha256": digest(HERE / "baseline.py"),
                "channel_indices_one_based": CFG["channels_one_based"], "versions": CFG["dependencies"]}
    files = ["raw.npy"] + ["band%d.npy" % i for i in range(1, 6)]
    meta = CACHE / "cache.json"
    if meta.exists():
        known = json.loads(meta.read_text(encoding="utf-8"))
        if known["identity"] != identity:
            raise ValueError("Source changed; use a fresh cache before running")
        for name in files:
            if digest(CACHE / name) != known["files_sha256"][name]:
                raise ValueError("Corrupt cached epoch file: " + name)
        if known["files_sha256"]["raw.npy"] != CFG["input_npy_sha256"]:
            raise ValueError("Cached channel extraction differs from the official nine-channel array")
        return dict(known, supplied_input=supplied)
    start = time.perf_counter()
    if MAT_OVERRIDE:
        x = baseline.load_offline(SOURCE, CFG["channels_one_based"])
    else:
        x = np.load(SOURCE, allow_pickle=False)
    after_io = time.perf_counter()
    if x.shape != (200, 18, 9, 185) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Expected 200 x 18 x 9 x 185 finite float32 EEG samples")
    banks = baseline.prepare_bands(x)
    after_filter = time.perf_counter()
    for name, arr in zip(files, [x] + banks):
        tmp = CACHE / (name + ".partial")
        with tmp.open("wb") as out:
            np.save(out, arr, allow_pickle=False)
        if name == "raw.npy" and digest(tmp) != CFG["input_npy_sha256"]:
            raise ValueError("Official channel extraction differs from the expected nine-channel array")
        os.replace(tmp, CACHE / name)
    meta_data = dict(identity=identity, files_sha256={name: digest(CACHE / name) for name in files},
                     shape=x.shape, recorded_range=[float(x.min()),float(x.max())],
                     all_finite=bool(np.isfinite(x).all()), fs=250, delay_points=35,
                     loader_seconds=after_io-start, filter_seconds=after_filter-after_io,
                     verification_storage_seconds=time.perf_counter()-after_filter)
    json_write(meta, meta_data)
    return dict(meta_data, supplied_input=supplied)


def manifest():
    names = ["right", "down", "left", "up", "center"]
    records = []
    for y in range(200):
        g, p = divmod(y, 5)
        r, c = divmod(g, 8)
        records.append({"target":y+1, "flicker":g+1, "row":r+1, "column":c+1, "position":names[p],
                        "hz":8 + c + .2*r, "phase_pi_mod2":round(((5*c+r)*.35)%2, 8)})
    return records


def blocks(stage, k):
    tr = np.delete(ALLBLOCK, k) if stage == "anchor" else np.array([(k+1)%18, (k+2)%18])
    assert len(np.unique(tr)) == len(tr) and k not in tr
    return tr


def run_fold(task):
    stage, folder_name, samples, k = task
    folder = Path(folder_name)
    target = folder / ("T%03d_block%02d.npz" % (samples, k + 1))
    log = target.with_suffix(".json")
    if target.exists() and log.exists():
        known = json.loads(log.read_text(encoding="utf-8"))
        if digest(target) != known["scores_sha256"]:
            raise ValueError("Damaged fold archive")
        return target.name + " verified and reused"
    raw = np.load(CACHE / "raw.npy", mmap_mode="r")
    bands = [np.load(CACHE / ("band%d.npy" % i), mmap_mode="r") for i in range(1, 6)]
    training = blocks(stage, k)
    secs = {}
    start = time.perf_counter()
    times = {"start_utc": now(), "fold": k+1, "window_samples": samples,
             "train_blocks_one_based": (training+1).tolist(), "test_block_one_based": k+1}
    ta = time.perf_counter()
    scores = {"fb_tdca": baseline.tdca_scores(bands, training, [k], samples)[0]}
    secs["fb_tdca"] = {"fit_and_predict":time.perf_counter()-ta}
    if stage == "limited":
        import migration
        # Only pass selected, independent physical blocks to the fit interface.
        raw_train = np.ascontiguousarray(raw[:,training].transpose(1,0,2,3))
        band_train = np.stack([b[:,training].transpose(1,0,2,3) for b in bands])
        rng = np.random.default_rng(CFG["seed"] + samples * 100 + k)
        order = rng.permutation(200)
        inverse = np.argsort(order)
        raw_query = np.ascontiguousarray(raw[order,k])
        band_query = np.stack([b[order,k] for b in bands])
        for mode in ("own", "original", "adapted"):
            ta = time.perf_counter()
            model = migration.fit(raw_train, band_train, mode, samples)
            tb = time.perf_counter()
            pred = model.scores(raw_query,band_query)
            tc = time.perf_counter()
            scores[mode] = np.asarray(pred)[inverse]
            secs[mode] = {"fit":tb-ta,"predict":tc-tb,"fit_and_predict":tc-ta}
            if mode == "adapted":
                td = time.perf_counter()
                matched = model.scores(raw_query,band_query,matched_own=True)
                te = time.perf_counter()
                scores["adapted_own_final"] = np.asarray(matched)[inverse]
                secs["adapted_own_final"] = {"additional_predict_and_readout":te-td,
                                              "including_shared_fit":tb-ta+te-td}
            del model
    if not all(mat.shape == (200,200) and np.isfinite(mat).all() for mat in scores.values()):
        raise ValueError("Unexpected score dimensions or numerical failure")
    tmp = target.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **scores)
    os.replace(tmp,target)
    times.update(end_utc=now(), method_seconds=secs, total_seconds=time.perf_counter()-start,
                 scores_sha256=digest(target))
    json_write(log,times)
    return target.name + " " + str(round(times["total_seconds"], 2)) + " s"


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("stage",choices=["prepare","anchor","limited"])
    cli.add_argument("--run",default="s1_v1")
    cli.add_argument("--jobs",type=int,default=4)
    cli.add_argument("--blocks",type=int,nargs="+",default=list(range(1,19)),choices=range(1,19))
    args = cli.parse_args()
    if args.jobs < 1 or not args.run.replace("_","").isalnum():
        cli.error("Invalid run identifier or worker count")
    random.seed(CFG["seed"])
    np.random.seed(CFG["seed"])
    for pkg, pinned in CFG["dependencies"].items():
        if version(pkg) != pinned:
            raise RuntimeError("%s expected %s; found %s" % (pkg,pinned,version(pkg)))
    prepared = prepare()
    if args.stage == "prepare":
        print(json.dumps(prepared, ensure_ascii=True))
        return
    directory = ROOT / args.run / args.stage
    directory.mkdir(parents=True,exist_ok=True)
    sources = [HERE / name for name in ("baseline.py","experiment.py","config.json")]
    if args.stage == "limited":
        sources.append(HERE / "migration.py")
        source_root = HERE / "source"
        sources.extend(sorted(source_root.glob("*.py")))
    fingerprint = {path.relative_to(HERE).as_posix():digest(path) for path in sources}
    provenance_path = directory / "provenance.json"
    if provenance_path.exists():
        known = json.loads(provenance_path.read_text(encoding="utf-8"))
        if known["code_sha256"] != fingerprint:
            raise ValueError("Changed code; select a new --run for traceability")
    else:
        json_write(provenance_path, dict(stage=args.stage, code_sha256=fingerprint, config=CFG,
                   source_sha256=CFG["data_sha256"], supplied_input=prepared["supplied_input"],
                   selected_npy_sha256=CFG["input_npy_sha256"], python=sys.version, system=platform.platform(),
                   blas=portable_blas_info(), thread_env={name:os.environ[name] for name in THREADS},
                   seed=CFG["seed"], created_utc=now(), classes=manifest(),
                   split=[{"test_block":k+1,"train_blocks":(blocks(args.stage,k)+1).tolist()} for k in ALLBLOCK.tolist()],
                   filter_cache_sha256=prepared["files_sha256"]))
    events = directory / "run.log"
    def write(line):
        with events.open("a", encoding="utf-8") as out:
            out.write(now() + " " + line + "\n")
        print(line,flush=True)
    tasks = [(args.stage,str(directory),samples,idx-1) for samples in CFG["windows_samples"] for idx in args.blocks]
    write("START jobs=%d tasks=%d" % (args.jobs,len(tasks)))
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        pending = {pool.submit(run_fold,task):task for task in tasks}
        for future in as_completed(pending):
            try:
                write(future.result())
            except BaseException as err:
                write("FAIL " + str(pending[future]) + " " + repr(err))
                for other in pending:
                    other.cancel()
                raise
    write("END elapsed=%.3f" % (time.perf_counter()-start))


if __name__ == "__main__":
    main()
