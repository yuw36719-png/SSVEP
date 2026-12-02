"""Run both frozen three-channel decoders on EEG and write their paired paper table."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from os_eeg.prepare_author import check_files

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Parent of wang/ and beta/ EEG files")
    parser.add_argument("--weights", type=Path, required=True,
                        help="Folder containing nog_weights/ and os_weights/ from the companion archive")
    parser.add_argument("--mssame", type=Path, required=True, help="Verified upstream msSAME files")
    parser.add_argument("--os-author", type=Path, required=True, help="Verified upstream OS-SSVEP files")
    parser.add_argument("--out", type=Path, required=True, help="New or empty output folder")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent no-G participants")
    parser.add_argument("--os-device", choices=("cpu","cuda"), default="cpu")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be new or empty")
    for path in (args.data, args.weights/"nog_weights", args.weights/"os_weights", args.mssame, args.os_author):
        if not path.is_dir():
            parser.error(f"Required input directory is missing: {path}")
    manifest = json.loads((HERE / "os_eeg" / "manifest.json").read_text(encoding="utf-8"))
    try:
        check_files(args.os_author, manifest["author_files"])
        check_files(args.weights / "os_weights", manifest["weights"])
    except ValueError as error:
        parser.error(str(error))
    if args.os_device == "cuda":
        import torch
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable; use --os-device cpu or a matching PyTorch build.")
    args.out.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    common = [sys.executable, "-B", "-u"]
    def run(script, *options):
        subprocess.run([*common, str(HERE/script), *map(str,options)],env=env,check=True)

    run("decoder/reproduce.py", "--data", args.data, "--weights", args.weights/"nog_weights",
        "--mssame", args.mssame, "--workers", args.workers, "--out", args.out/"nog")
    run("os_eeg/from_eeg.py", "--data", args.data, "--weights", args.weights/"os_weights",
        "--author", args.os_author, "--device", args.os_device, "--out", args.out/"os")
    run("comparison/replay_os.py", "--nog-dir", args.out/"nog", "--os-dir", args.out/"os",
        "--out", args.out/"main_results.json")
    print(f"Paired paper results: {args.out/'main_results.json'}")


if __name__ == "__main__":
    main()
