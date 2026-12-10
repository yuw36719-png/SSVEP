"""Prepare original EEG data, retrain all windows, and verify all held-out decisions."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from fetch_data import ROOT, exclusive, prepare, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--workers", type=int, default=2, help="Parallel calibration workers")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "work")
    parser.add_argument("--data-dir", type=Path, help="Existing or empty directory for S1.mat ... S15.mat")
    parser.add_argument("--archive", type=Path, help="Previously downloaded original code&data.zip")
    parser.add_argument("--fetch-only", action="store_true")
    args = parser.parse_args()
    if sys.version_info < (3, 11) or not __debug__:
        parser.error("Use Python 3.11+ without -O (the original code uses verification assertions).")
    if args.workers < 1:
        parser.error("--workers must be positive")
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    work = args.work_dir.resolve()
    data = (args.data_dir or work / "data").resolve()
    start = time.monotonic()
    with exclusive(work / "run.lock"):
        prepare(data, work / "download", args.archive)
        if args.fetch_only:
            return 0
        import multiprocessing
        import h5py
        import numpy
        import pandas
        import scipy
        from raw_eeg import rebuild
        from reproduce import run
        versions = dict(python=sys.version.split()[0], numpy=numpy.__version__, scipy=scipy.__version__,
                        pandas=pandas.__version__, h5py=h5py.__version__, device=args.device)
        if args.device == "cuda":
            import torch
            if not torch.cuda.is_available():
                parser.error("CUDA is unavailable in this Python environment. Install CUDA PyTorch or use --device cpu.")
            versions.update(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0))
        multiprocessing.set_start_method("spawn", force=True)
        experiment = work / args.device
        experiment.mkdir(exist_ok=True)
        sources = ["raw_eeg.py","cpu_fit.py","cuda_fit.py","operators.py","model.py","reproduce.py",
                   "protocol.json","reference/mat_sha256.json"]
        stamp = dict(versions=versions, source_sha256={name:sha(ROOT / name) for name in sources})
        stamp_path = experiment / "environment.json"
        scores = experiment / "scores"
        if stamp_path.exists():
            if json.loads(stamp_path.read_text(encoding="utf-8")) != stamp:
                raise RuntimeError("Runtime or sources changed. Choose a new --work-dir to retrain.")
        elif scores.exists():
            raise RuntimeError("Found scores without environment.json. Choose a new --work-dir.")
        else:
            temp = stamp_path.with_suffix(".partial")
            temp.write_text(json.dumps(stamp,indent=2), encoding="utf-8")
            temp.replace(stamp_path)
        for sid in range(1, 16):
            rebuild(sid, data, scores, args.device)
            if args.device == "cuda":
                torch.cuda.empty_cache()
        output = experiment / "results"
        result = run(scores, output, args.workers, exact=False)
        ok = (result["subjects"] == 15 and result["folds"] == 270 and result["trials"] == 21420
              and result["hits"] == 20761 and abs(result["itr_delta"]) < 1e-7
              and all(result[k] == 0 for k in ["menu_differences","unmatched_trial_keys",
                                               "prediction_or_time_differences"]))
        print(f"{'PASS' if ok else 'DIFFERENCES'} | {output / 'verification.json'} | elapsed {time.monotonic()-start:.1f}s", flush=True)
        return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())

