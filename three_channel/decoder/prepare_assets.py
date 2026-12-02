"""Install or verify external, pinned assets used by the three-channel decoder."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "assets.json").read_text("utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_assets(group, directory):
    for name, expected in MANIFEST[group].items():
        path = directory / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Missing or changed {group} asset {path}. See prepare_assets.py.")


def install(group, directory, open_member):
    for name, expected in MANIFEST[group].items():
        output = directory / name
        if output.exists():
            if digest(output) != expected:
                raise ValueError(f"Existing file has a different SHA-256: {output}")
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as temp:
            pending = Path(temp.name)
        try:
            with open_member(name) as source, pending.open("wb") as target:
                shutil.copyfileobj(source, target)
            if digest(pending) != expected:
                raise ValueError(f"Received an unexpected SHA-256 for {name}")
            os.replace(pending, output)
        finally:
            pending.unlink(missing_ok=True)
    verify_assets(group, directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("weights", "mssame"))
    parser.add_argument("--out", type=Path, required=True, help="Asset group root, outside the repository")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--from-dir", type=Path, help="Local asset group root")
    source.add_argument("--from-zip", type=Path, help="Original three-channel B_minimal ZIP")
    source.add_argument("--download", action="store_true", help="Fetch the fixed upstream msSAME revision")
    args = parser.parse_args()
    if args.download and args.group != "mssame":
        parser.error("There is no public weight URL in this package. Supply the approved weights locally.")
    if args.from_dir:
        install(args.group, args.out, lambda name: (args.from_dir / name).open("rb"))
    elif args.from_zip:
        prefix = "B_minimal/weights/" if args.group == "weights" else "B_minimal/vendor/msSAME/"
        with zipfile.ZipFile(args.from_zip) as archive:
            install(args.group, args.out, lambda name: archive.open(prefix + name))
    else:
        url = "https://raw.githubusercontent.com/RuixinLuo/Multi-Stimulus-SAME-DataAugmentation-SSVEP/"
        base = url + MANIFEST["mssame_commit"] + "/"
        install("mssame", args.out, lambda name: urlopen(base + name, timeout=45))
    print(f"Verified {len(MANIFEST[args.group])} {args.group} files in {args.out}")


if __name__ == "__main__":
    main()
