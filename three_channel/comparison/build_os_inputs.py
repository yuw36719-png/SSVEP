"""Select the external inputs used by replay_os.py from the historical results ZIP."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from replay_os import DEVELOPMENT, OS_ROOT, PRED_ROOT, npz, run


def members():
    yield f"{OS_ROOT}/selection.json", False
    for layout in range(84):
        yield f"{OS_ROOT}/grid/L{layout:02d}.npz", False
    for dataset, people in (("wang", 35), ("beta", 70)):
        for subject in range(1, people + 1):
            if dataset == "wang" and subject in DEVELOPMENT:
                continue
            name = f"S{subject:02d}.npz"
            for branch in ("neural_final", "classic"):
                yield f"{OS_ROOT}/{branch}/{dataset}/L23/{name}", False
            yield f"{OS_ROOT}/final/{dataset}/{name}", False
            yield f"{PRED_ROOT}/{dataset}/{name}", True


def slice_predictions(data):
    keep = ("dataset", "subject", "query_blocks", "B_noG", "OS_selected")
    buf = io.BytesIO()
    with npz(data) as original:
        np.savez_compressed(buf, **{field: original[field] for field in keep})
    return buf.getvalue()


def build(source, target):
    if target.exists():
        raise FileExistsError(target)
    with NamedTemporaryFile(dir=target.parent, suffix=".zip.part", delete=False) as temp:
        staged = Path(temp.name)
    try:
        manifest = {"format": "os-confirmation-v1", "members_sha256": {}}
        with ZipFile(source) as full, ZipFile(staged, "w", compression=ZIP_DEFLATED) as small:
            for name, reduce in members():
                blob = full.read(name)
                if reduce:
                    blob = slice_predictions(blob)
                manifest["members_sha256"][name] = hashlib.sha256(blob).hexdigest()
                small.writestr(name, blob)
            small.writestr("os_confirmation_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        report = run(staged, None)
        # Reserve a new name without replacing a pre-existing or concurrently created archive.
        target.touch(exist_ok=False)
        try:
            staged.replace(target)
        except OSError:
            target.unlink(missing_ok=True)
            raise
        return report
    finally:
        staged.unlink(missing_ok=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scores-zip", required=True, type=Path, help="Original three-channel results ZIP")
    cli.add_argument("--out", required=True, type=Path, help="New local ZIP")
    args = cli.parse_args()
    report = build(args.scores_zip, args.out)
    print(json.dumps({"archive_bytes": args.out.stat().st_size,
                      "verified_decisions": sum(c["decisions"] for c in report["cohorts"])}, indent=2))


if __name__ == "__main__":
    main()
