"""Fetch and verify the upstream source files used by the OS confirmation decoder."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
COMMIT = "8b37f900c4218e7de98c8ee0049cf76544174927"
BASE = "https://raw.githubusercontent.com/Sungden/One-shot-SSVEP-classification/" + COMMIT + "/"


def check_files(root, fingerprints):
    for name, expected in fingerprints.items():
        path = root / name
        if not path.is_file():
            raise ValueError(f"Missing required file: {path}")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Unexpected file contents: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--download", action="store_true")
    source.add_argument("--from-dir", type=Path, help="Existing upstream checkout with the original file bytes")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    files = json.loads((HERE/"manifest.json").read_text(encoding="utf-8"))["author_files"]
    args.out.mkdir(parents=True, exist_ok=True)
    for name, expected in files.items():
        output = args.out/name
        if output.exists():
            if hashlib.sha256(output.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Existing file differs from pinned source: {output}")
            continue
        with tempfile.NamedTemporaryFile(dir=args.out, delete=False) as handle:
            temp = Path(handle.name)
        try:
            source_file = urlopen(BASE+name, timeout=45) if args.download else (args.from_dir/name).open("rb")
            with source_file as stream, temp.open("wb") as target:
                shutil.copyfileobj(stream,target)
            if hashlib.sha256(temp.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Wrong upstream revision or modified line endings: {name}")
            os.replace(temp,output)
        finally:
            temp.unlink(missing_ok=True)
    print(f"Verified {len(files)} files at upstream commit {COMMIT}")


if __name__=="__main__":
    main()
