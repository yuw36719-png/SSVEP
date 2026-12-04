"""Build and verify the selected nine-channel Ming EEG cache directly from official MAT files."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile

import numpy as np
from scipy import signal
from s1_200.baseline import BAND_LOW, FS, LATENCY, load_offline

ROWS = (7, 12, 14, 19, 28, 32, 33, 34, 57)
CUTOFF = LATENCY + 125
STORED = 185
SHAPE = (200, 18, 9, STORED)
KEYS = ("raw", "band1", "band2", "band3", "band4", "band5")
MONTAGE = {"montage": "selected", "channel_rows_one_based": list(ROWS)}
OFFICIAL = Path(__file__).resolve().parents[1] / "ssvep200_validation" / "inputs.sha256"

# For each participant: hash of the raw nine-channel NPY and a fingerprint
# of the six NPY hashes from the original verified analysis.
REFERENCE = {
    1: ("1cd71cefd5c135b4ac7c221e8fd518e22beb48225364c735be24304464a54cdf",
         "dc32bab49970a058853b244f90050ea28db21e21e08074be3dd33c9dcb21ebf7"),
    2: ("ecc74a63b54854939b6ca843e17821f13981adf60e3c0abbfd1a6995bb1e99c0",
         "7a9902bb5ea93b5e31b8ba321e123931cdf4dc6c3702fd9c373e7089d4f5d1fd"),
    3: ("eb9cbcc1c799adbe4572a7052163f7eb488d3f449bdf3b728ff6b31c364f9aae",
         "927095b1bd3748d9c07541b28f05685f4349b228323bc35f52d8fe505144de69"),
    4: ("ae520fcf9819dc3476ee332d8d8bebd25faefe9122cb62c3f5e219c2f2a1ac60",
         "2ca92d38710b0b15d6a04714ad1d52e3cd987d8d68c06f758f0dd6fcb0640666"),
    5: ("d6c816d2d1cc70c8aea80708391a0c72e1f25b76c9da5670a6d860671bd90d2a",
         "3e24edd3af337b335dab9c37765b7909b7212c5880d96e95eb646489fca4581e"),
    6: ("c06f217f414d2cdab650b85239a81dd015394d9b320c538f36a06f8bb81a8573",
         "dc020579de7baa3483f207b793c3b5a556ddba76169b7529cef4d8f427a7c947"),
    7: ("636f8e2cfdb72480317872b84f9dc389e8763e1db599a89f49c5f056617d2c04",
         "3a73affdb4bfc3e69e9bce753210c07a9ce88d869d9613a2057898fc0d22c5e2"),
    8: ("3f35a639bc231e38ae150e4214f6598791762a89e831deaf0140062fef8a02d4",
         "8f51c748b126719627af852abf692714f4d308e79dbb2cf1f54f5a9a113079c1"),
    9: ("3d1e2b823af9b7c62b7665f4159ef37469c2938e8b24ba40651ce297fe86e19a",
         "58a8f2f44b28e34ed60869d1b8a64551c90782589c32ba7be2f86f9737a6e91b"),
    10: ("3a2ef23d7fe3972c210e66665a46f04be028a0e878d2607cb4d5d97d54976fe9",
         "4a2721b257d995a05e9d55c90ac6b8313872f250d482abef51813e643edb1453"),
    11: ("dfb03898b17ed3790a72f431d5b9e6003b0520d817ec91f33f91daffe0c7294b",
         "d88771ef0bb891954f9c59d9060d16f64e1d9a4743fdef7797a4f2b205e13841"),
    12: ("721721001bb7830f697447e8b996e6ab35196e980bd3b7a2057338b5b5d807f4",
         "61811a4277d8464ab069885cb7ab969057eca4110bc5f9bedc58c33ca114d517"),
    13: ("243e84c555f5a6cb818d2e1a5e5d62f7335ff947c8666bc01187e8a3fe029157",
         "9974111d12ad36cc1a393d458ea590d925fa855dedc1583ed20e44f12bf9cfdd"),
    14: ("48c708b35dbb0a6420abfc6cae674c620bc138a6d5185175f9ea7bd8e97cda05",
         "aa152a8d5c6519cdc5ac50d1156ec2b123405c898f6362da68cbdbd54ff22dc8"),
    15: ("196babbc76db0b0a1388f616e55b915fe026f884d8625bb2097ac52dc0ac43a9",
         "e85bd1b3129a3108a6e935ce5c9f52fe2f824fa259a92463741431efeb0de9ae"),
}


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=1)
def official_hashes():
    entries = (line.split("  ", 1) for line in OFFICIAL.read_text(encoding="utf-8").splitlines())
    return {Path(name).stem: digest for digest, name in entries}


@lru_cache(maxsize=1)
def coefficients():
    filters = []
    for low in BAND_LOW:
        wp = np.array([low, 90]) / (FS / 2.)
        ws = np.array([low - 2, 100]) / (FS / 2.)
        order, wn = signal.cheb1ord(wp, ws, 3, 40)
        b, a = signal.cheby1(order, .5, wn, btype="bandpass")
        filters.append((b, a, 3 * (max(len(a), len(b)) - 1)))
    return tuple(filters)


def padded_prefix(epochs, filter_spec=None):
    """Take the first 160 samples and pad their last observed value to 185."""
    observed = np.asarray(epochs)[..., :CUTOFF]
    if observed.shape[-1] != CUTOFF or not np.isfinite(observed).all():
        raise ValueError("Expected the first 160 finite samples of each epoch")
    if filter_spec is not None:
        b, a, edge = filter_spec
        observed = signal.filtfilt(b, a, observed.astype(np.float64, copy=False),
                                   axis=-1, padtype="odd", padlen=edge)
    return np.pad(observed, [(0, 0)] * (observed.ndim - 1) + [(0, STORED - CUTOFF)], mode="edge")


def preprocess(raw):
    """Return padded raw [N,9,185] and five bands from independent nine-channel trials."""
    raw = np.asarray(raw)
    if raw.ndim != 3 or raw.shape[1] != len(ROWS) or raw.shape[-1] not in (CUTOFF, STORED):
        raise ValueError("Expected [N,9,160] or [N,9,185] in the released electrode order")
    return padded_prefix(raw), np.stack([padded_prefix(raw, spec) for spec in coefficients()])


def fingerprint(digests):
    return hashlib.sha256("".join(digests[key] for key in KEYS).encode("ascii")).hexdigest()


def verify_subject(cache, subject):
    if subject not in REFERENCE:
        raise ValueError("Expected a Ming participant numbered 1 through 15")
    name = f"S{subject}"
    folder = cache / name
    record = json.loads((folder / "prefix_identity.json").read_text(encoding="utf-8"))
    ident = record["identity"]
    if (ident["official_sha256"] != official_hashes()[name] or not ident["checked_against_original_mat"]
            or ident["montage"] != "selected" or tuple(ident["channel_rows_one_based"]) != ROWS
            or ident["prefix_length"] != CUTOFF or ident["held_last_sample_points"] != STORED - CUTOFF
            or not record["tail_nan_invariance"] or not record["single_trial_invariance"]):
        raise ValueError(f"Source or channel metadata differs for {folder}")
    arrays = {}
    for key in KEYS:
        path = folder / f"{key}.npy"
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        dtype = np.float32 if key == "raw" else np.float64
        if arr.shape != SHAPE or arr.dtype != dtype or file_digest(path) != record["arrays"][key]:
            raise ValueError(f"Incorrect EEG array or checksum: {path}")
        arrays[key] = arr
    raw_sha, expected = REFERENCE[subject]
    if record["arrays"]["raw"] != raw_sha:
        raise ValueError(f"Raw rows differ from the released official selection: {folder}")
    if fingerprint(record["arrays"]) != expected:
        # Other numerical builds may produce different least-significant filter
        # bits. Recompute from the independently pinned raw array in that case.
        for key, spec in zip(KEYS[1:], coefficients()):
            for start in range(0, SHAPE[0], 8):
                part = slice(start, start + 8)
                rebuilt = padded_prefix(arrays["raw"][part], spec)
                if not np.allclose(arrays[key][part], rebuilt, rtol=1e-8, atol=1e-10):
                    raise ValueError(f"Filtered signal differs from official calibration: {folder}/{key}")


def verify_cache(cache, subjects):
    """Verify row order, official source identities and participant arrays in a cache root."""
    cache = Path(cache).resolve()
    if json.loads((cache / "montage.json").read_text(encoding="utf-8")) != MONTAGE:
        raise ValueError(f"Expected the selected asymmetric nine-electrode cache: {cache}")
    for subject in subjects:
        verify_subject(cache, subject)


def build(task):
    official, cache, subject = task
    name = f"S{subject}"
    mat = official / f"{name}.mat"
    expected = official_hashes()[name]
    if file_digest(mat) != expected:
        raise ValueError(f"Official MAT checksum mismatch: {mat}")
    folder = cache / name
    if folder.exists():
        verify_subject(cache, subject)
        return name
    raw = load_offline(mat, ROWS)
    probe = raw[:2, 0].copy()
    no_tail = probe.copy()
    no_tail[..., CUTOFF:] = np.nan
    with TemporaryDirectory(prefix=f".{name}-", dir=cache) as temp:
        staging = Path(temp) / name
        staging.mkdir()
        hashes = {}
        for key, spec in zip(KEYS, (None, *coefficients())):
            processed = padded_prefix(probe, spec)
            if (not np.array_equal(processed, padded_prefix(no_tail, spec))
                    or not np.array_equal(processed[0], padded_prefix(probe[0], spec))):
                raise ValueError(f"Prefix or single-query isolation failed for {key}")
            path = staging / f"{key}.npy"
            dtype = np.float32 if spec is None else np.float64
            dest = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=SHAPE)
            for start in range(0, SHAPE[0], 8):
                part = slice(start, start + 8)
                dest[part] = padded_prefix(raw[part], spec)
            dest.flush()
            del dest
            hashes[key] = file_digest(path)
        identity = dict(**MONTAGE, prefix_length=CUTOFF, held_last_sample_points=STORED-CUTOFF,
                        official_sha256=expected, checked_against_original_mat=True)
        record = dict(identity=identity, arrays=hashes, tail_nan_invariance=True,
                      single_trial_invariance=True)
        (staging / "prefix_identity.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        verify_subject(Path(temp), subject)
        try:
            staging.rename(folder)
        except OSError:
            if not folder.is_dir():
                raise
            verify_subject(cache, subject)
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, required=True, help="Folder containing official S1.mat through S15.mat")
    parser.add_argument("--output", type=Path, required=True, help="Selected nine-electrode cache root")
    parser.add_argument("--subjects", type=int, nargs="+", choices=range(1,16), default=range(1,16))
    parser.add_argument("--jobs", type=int, choices=range(1,5), default=2)
    args = parser.parse_args()
    official, cache = args.official.resolve(), args.output.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    metadata = cache / "montage.json"
    if metadata.exists():
        verify_cache(cache, ())
    else:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache, delete=False) as stream:
            json.dump(MONTAGE, stream, indent=2)
        os.replace(stream.name, metadata)
    tasks = [(official, cache, subject) for subject in dict.fromkeys(args.subjects)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for subject in pool.map(build, tasks):
            print(f"{subject} cache verified", flush=True)


if __name__ == "__main__":
    main()
