"""Download or verify public Wang Benchmark and standard BETA EEG files."""
import argparse
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import tarfile
import tempfile
from urllib.error import URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
INPUTS = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
ZENODO = "https://zenodo.org"
WANG_AUTHOR = "https://bci.med.tsinghua.edu.cn/upload/yijun/"
BETA_AUTHOR = "https://bci.med.tsinghua.edu.cn/upload/liubingchuan/"
SUBJECT_COUNTS = {"wang": 35, "beta": 70}
METADATA_SHA256 = {
    "64-channels.loc": "da8c1d84451930234392b9283fccffb7994d69ed97bb452c6927613bb33c3ab0",
    "Freq_Phase.mat": "6059f712688ec9e5df0beace9244dc0a4b03c418dacdef86bac50cf2b95f71b5",
}
BUFFER_SIZE = 1024 * 1024


class ChecksumMismatch(ValueError):
    """The transferred or existing file differs from the archived recording."""


def verify_digest(path, actual, expected):
    if actual != expected:
        raise ChecksumMismatch(f"{path}: expected {expected}, found {actual}")


def verified_existing(path, algorithm, expected):
    if not path.exists():
        return False
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, algorithm).hexdigest()
    verify_digest(path, actual, expected)
    print(f"Verified {path.name}", flush=True)
    return True


def store(stream, path, algorithm=None, expected=None):
    """Move a complete, checksum-verified temporary file into its final location."""
    hasher = hashlib.new(algorithm) if algorithm else None
    file_descriptor, temporary_name = tempfile.mkstemp(dir=path.parent)
    temp_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "wb") as destination:
            while chunk := stream.read(BUFFER_SIZE):
                destination.write(chunk)
                if hasher is not None:
                    hasher.update(chunk)
        if hasher is not None:
            verify_digest(path, hasher.hexdigest(), expected)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def download(urls, path, algorithm=None, expected=None):
    """Try sources in order. Never replace an existing file with a different hash."""
    if algorithm is not None and verified_existing(path, algorithm, expected):
        return
    errors = []
    for url in urls:
        request = Request(url, headers={"User-Agent": "SSVEP-reproduction/1.0"})
        print(f"Downloading {url}", flush=True)
        try:
            with urlopen(request, timeout=120) as stream:
                store(stream, path, algorithm, expected)
            return
        except (URLError, TimeoutError, ConnectionError, HTTPException, ChecksumMismatch) as exc:
            errors.append(f"{url} ({exc})")
    raise RuntimeError(f"Could not obtain {path.name}. Tried " + ", ".join(errors))


def zenodo_urls(filename):
    return (f"{ZENODO}/records/14865172/files/{filename}?download=1",
            f"{ZENODO}/api/records/14865172/files/{filename}/content")


def fetch_wang(people, destination):
    channels = "64-channels.loc"
    mirror, api = zenodo_urls(channels)
    download((mirror, WANG_AUTHOR + channels, api), destination / channels,
             "sha256", METADATA_SHA256[channels])
    stimulus = "Freq_Phase.mat"
    download((WANG_AUTHOR + stimulus,), destination / stimulus, "sha256", METADATA_SHA256[stimulus])
    for subject in people:
        filename = f"S{subject}.mat"
        expected = INPUTS[f"wang_S{subject:02d}"]["source_digest"]
        download(zenodo_urls(filename), destination / filename, "md5", expected)


def extract_beta(archive, destination, requested):
    """Extract only requested regular MAT members, preserving verified source bytes."""
    remaining = set(requested)
    with tarfile.open(archive, mode="r|gz") as group:
        for member in group:
            match = re.fullmatch(r"S(\d+)\.mat", Path(member.name).name)
            if not member.isfile() or not match:
                continue
            subject = int(match.group(1))
            if subject not in remaining:
                continue
            expected = INPUTS[f"beta_S{subject:02d}"]["source_digest"]
            with group.extractfile(member) as stream:
                store(stream, destination / f"S{subject}.mat", "sha256", expected)
            remaining.remove(subject)
            if not remaining:
                break
    if remaining:
        raise ValueError(f"{archive.name} is missing participants {sorted(remaining)}")


def fetch_beta(people, destination, archive_dir):
    missing_by_group = {}
    for subject in people:
        path = destination / f"S{subject}.mat"
        expected = INPUTS[f"beta_S{subject:02d}"]["source_digest"]
        if not verified_existing(path, "sha256", expected):
            first = 10 * ((subject - 1) // 10) + 1
            missing_by_group.setdefault(first, []).append(subject)
    for first, requested in sorted(missing_by_group.items()):
        filename = f"S{first}-S{first + 9}.tar.gz"
        cached = archive_dir / filename if archive_dir is not None else None
        if cached is not None and cached.is_file():
            extract_beta(cached, destination, requested)
            continue
        with tempfile.TemporaryDirectory(dir=destination) as temporary:
            archive = Path(temporary) / filename
            download((BETA_AUTHOR + filename,), archive)
            extract_beta(archive, destination, requested)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SUBJECT_COUNTS)
    parser.add_argument("--people", default="1", help="Comma-separated one-based IDs or all")
    parser.add_argument("--data", type=Path, default=Path("data"), help="Parent of wang/ and beta/")
    parser.add_argument("--archive-dir", type=Path, help="Directory with existing BETA group tar.gz files")
    args = parser.parse_args()
    count = SUBJECT_COUNTS[args.dataset]
    try:
        people = range(1, count + 1) if args.people == "all" else sorted(set(map(int, args.people.split(","))))
    except ValueError:
        parser.error("--people requires comma-separated integer IDs or all")
    if not people or min(people) < 1 or max(people) > count:
        parser.error(f"Participant IDs for {args.dataset} must be between 1 and {count}")
    destination = args.data / args.dataset
    destination.mkdir(parents=True, exist_ok=True)
    if args.dataset == "wang":
        fetch_wang(people, destination)
    else:
        fetch_beta(people, destination, args.archive_dir)


if __name__ == "__main__":
    main()
