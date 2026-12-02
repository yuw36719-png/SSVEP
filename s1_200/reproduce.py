"""Recompute the S1 study and verify predictions against sealed reference decisions."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=4,
                        help="number of physical folds to process concurrently (default: 4)")
    parser.add_argument("--source-mat", type=Path, metavar="S1.mat",
                        help="use the original offline S1.mat from the authors")
    parser.add_argument("--smoke", action="store_true",
                        help="fit both windows on physical test block 1 and verify main-method decisions")
    args = parser.parse_args()
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    mat = args.source_mat or env.get("SSVEP_S1_MAT")
    if mat:
        mat = Path(mat).expanduser().resolve()
        if not mat.is_file():
            parser.error("Official EEG file not found: " + str(mat))
        env["SSVEP_S1_MAT"] = str(mat)
    elif not (HERE / config["optional_local_npy"]).is_file():
        parser.error("This code-only package needs --source-mat pointing to the author's offline S1.mat. See README.md.")

    def run(script, *arguments):
        command = [sys.executable, "-B", "-u", str(HERE / script), *arguments]
        print("Running", script, *arguments, flush=True)
        subprocess.run(command, cwd=HERE, env=env, check=True)

    block_args = ["--blocks", "1"] if args.smoke else []
    for stage in ("anchor", "limited"):
        run("experiment.py", stage, "--jobs", str(args.jobs), *block_args)
    if args.smoke:
        run("verify_results.py", "--scope", "main", "--blocks", "1", "--output", "smoke_check.json")
    else:
        run("evaluate.py")
        run("factorial/factor.py", "--jobs", str(args.jobs))
        run("factorial/factor_metrics.py")
        run("export_results_zh.py")
        run("verify_results.py", "--output", "reproduction_check.json")


if __name__ == "__main__":
    main()
