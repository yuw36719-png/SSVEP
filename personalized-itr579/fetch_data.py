"""Fetch the authors' Figshare archive and extract only the 15 offline MAT files."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPException
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
ARCHIVE_BYTES = 2923111515
ARCHIVE_SHA256 = "5dc76dd3ce9c6518ad50959377c55d907ea363923f6dbb75ecd21fc236685ad1"
URL = "https://ndownloader.figshare.com/files/59909351?private_link=c962d29d7752e27176be"
BLOCK = 32 * 1024**2


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if not handle.tell():
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another process is using {path.parent}") from error
        yield


def fetch_chunk(folder, start):
    last = min(start + BLOCK, ARCHIVE_BYTES) - 1
    dst = folder / f"{start:010d}.chunk"
    if dst.exists() and dst.stat().st_size == last - start + 1:
        return dst
    tmp = dst.with_suffix(".partial")
    for attempt in range(4):
        try:
            url = f"{URL}&ssvep_offset={start}&ssvep_end={last}&retry={attempt}"
            request = Request(url, headers={"Range": f"bytes={start}-{last}",
                                            "User-Agent": "SSVEP-reproduction/1.0"})
            with urlopen(request, timeout=90) as response:
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{last}/{ARCHIVE_BYTES}":
                    raise OSError("Figshare did not return the requested ZIP byte range")
                with tmp.open("wb") as out:
                    shutil.copyfileobj(response, out, 1024**2)
            if tmp.stat().st_size != last - start + 1:
                raise OSError("Incomplete Figshare response")
            tmp.replace(dst)
            return dst
        except (OSError, EOFError, HTTPException):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def download(cache):
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / "code-and-data.zip"
    if archive.is_file() and sha(archive) == ARCHIVE_SHA256:
        return archive
    parts = cache / "figshare-59909351"
    parts.mkdir(exist_ok=True)
    starts = range(0, ARCHIVE_BYTES, BLOCK)
    with ThreadPoolExecutor(4) as pool:
        paths = list(pool.map(lambda start: fetch_chunk(parts, start), starts))
    temp = archive.with_suffix(".assembling")
    with temp.open("wb") as target:
        for part in paths:
            with part.open("rb") as source:
                shutil.copyfileobj(source, target, 1024**2)
    if sha(temp) != ARCHIVE_SHA256:
        temp.unlink()
        for part in paths:
            part.unlink()
        raise ValueError("Figshare archive SHA-256 mismatch. Rerun to fetch clean chunks.")
    temp.replace(archive)
    for part in paths:
        part.unlink()
    return archive


def prepare(folder, cache, archive=None):
    expected = json.loads((ROOT / "reference/mat_sha256.json").read_text(encoding="utf-8"))
    folder.mkdir(exist_ok=True, parents=True)
    missing = []
    for name, digest in expected.items():
        path = folder / name
        if not path.exists():
            missing.append(name)
        elif sha(path) != digest:
            raise ValueError(f"Unexpected contents in {path}. Use an empty data directory or the original offline MAT.")
    if not missing:
        print("Verified all 15 offline MAT files.", flush=True)
        return
    if archive is None:
        print("Downloading the original 2.92 GB Figshare archive (resumable).", flush=True)
        with exclusive(cache / "download.lock"):
            archive = download(cache)
    elif sha(archive) != ARCHIVE_SHA256:
        raise ValueError("The supplied ZIP does not match the original Figshare archive.")
    with ZipFile(archive) as source:
        for name in missing:
            target = folder / name
            tmp = target.with_suffix(".mat.partial")
            with source.open(f"code&data/data/offline/{name}") as reader, tmp.open("wb") as writer:
                shutil.copyfileobj(reader, writer, 1024**2)
            if sha(tmp) != expected[name]:
                tmp.unlink()
                raise ValueError(f"Original MAT SHA-256 mismatch: {name}")
            tmp.replace(target)
    print("Verified all 15 offline MAT files.", flush=True)

