"""Three-channel frozen B_noG decoder. A target calibration block contains one trial per key.

Subject IDs are one-based; folds and block IDs are zero-based. The EEG arrays
contain the selected 125 physical samples at 250 Hz in POz, PO6, Oz order.
The order of the 40 calibration trials must match the stimulus table.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import sys
from threading import Lock

import numpy as np
from scipy.signal import butter, sosfiltfilt
import torch

ROOT = Path(__file__).resolve().parent
METHOD = str(ROOT / "method")
if METHOD not in sys.path:
    sys.path.insert(0, METHOD)

from adaptive_model import CalibratedPopulation
from bootstrap_deploy import Grouped
from common import NAMES
from compiled_filters import ResponseBank
from covariance_readout import BANDS, covariance
from deploy import Portable
from fast_readout import EnrolledReadout
import fit_transport_person
from population_model import group_ids, prepare
from reference import author_function
from reference_deploy import ReferencePredictor
from response import ResponseDecoder
from strict_predict import StrictPredictor
import transport_reference

SEEDS = (73591, 73603, 73617, 73629)
COHORT_SIZE = {"wang": 35, "beta": 70}
BLOCK_COUNT = {"wang": 6, "beta": 4}

# The legacy augmentation uses NumPy's process-wide random generator.
_augmentation_lock = Lock()
_cached_author = lru_cache(maxsize=2)(author_function)
fit_transport_person.author_function = _cached_author
transport_reference.author_function = _cached_author


def standard(scores):
    """Standardize across the 40 candidate keys for each observation."""
    return (scores - scores.mean(-1, keepdims=True)) / np.maximum(scores.std(-1, keepdims=True), 1e-7)


def fusion(personal, sources, tdca):
    joint = 0.425 * personal[..., None, :] + 0.5 * sources + 0.075 * tdca[..., None, :]
    return 0.85 * standard(standard(joint).mean(axis=-2))


def fold_for(dataset, subject):
    if dataset not in COHORT_SIZE or subject not in range(1, COHORT_SIZE[dataset] + 1):
        raise ValueError(f"Unknown dataset or participant: {dataset}, {subject}")
    return next(fold for fold in range(5) if subject in group_ids(dataset, fold))


def _stimuli(dataset, freq, phase, screen):
    if dataset == "wang":
        if screen is not None:
            raise ValueError("Wang uses the fixed Wang screen layout; pass screen=None")
        row = (np.arange(40) // 8 - 2) / 4
    else:
        if screen is None:
            raise ValueError("The BETA screen layout is required")
        row = np.asarray(screen.row) / 2
    table = tuple(np.asarray(values) for values in (freq, phase, row))
    if any(values.shape != (40,) or not np.isfinite(values).all() for values in table):
        raise ValueError("Expected 40 finite frequencies, phases and screen rows")
    return table


class Uncorrected(CalibratedPopulation):
    """The four B source encoders use the frozen adaptation-off readout."""

    def adapted(self, cal, population, smooth):
        return population[None].expand(cal.shape[0], -1, -1, -1)


@dataclass
class Setup:
    dataset: str
    fold: int
    heldout: tuple
    stimuli: tuple
    nets: list
    group: Grouped
    mssame: Path
    eye: np.ndarray
    cov_filter: np.ndarray
    bank: ResponseBank


def _load_checked(path, dataset, heldout, seed):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    donors = set(range(1, COHORT_SIZE[dataset] + 1)) - set(heldout)
    captured_heldout = sorted(map(int, packet["heldout"]))
    captured_donors = sorted(map(int, packet["donors"]))
    if (captured_heldout != sorted(heldout) or captured_donors != sorted(donors)
            or int(packet["seed"]) != seed or packet.get("dataset", dataset) != dataset):
        raise ValueError(f"{path}: checkpoint metadata disagree with the requested cohort, fold or seed")
    return packet["model"]


def initialize(dataset, fold, freq, phase, screen, weights_dir, mssame):
    """Load and audit the four source encoders for a target fold."""
    if dataset not in COHORT_SIZE or fold not in range(5):
        raise ValueError(f"Unknown dataset or fold: {dataset}, {fold}")
    stimuli = _stimuli(dataset, freq, phase, screen)
    heldout = tuple(group_ids(dataset, fold))
    directory = Path(weights_dir) / dataset / f"fold{fold}"
    nets = []
    for seed in SEEDS:
        model = Uncorrected(3, *stimuli).eval()
        model.load_state_dict(_load_checked(directory / f"{seed}.pt", dataset, heldout, seed), strict=True)
        nets.append(model)
    _cached_author(mssame, "Benchmark" if dataset == "wang" else "BETA")
    pad = np.pad(np.eye(125), ((35, 0), (0, 0)), mode="edge")
    coeff = butter(3, (4, 80), fs=250, btype="bandpass", output="sos")
    return Setup(dataset, fold, heldout, tuple(a.copy() for a in stimuli), nets,
                 Grouped([net.encode for net in nets]).eval(), mssame,
                 np.eye(3), sosfiltfilt(coeff, pad, axis=0), ResponseBank())


class BReader(StrictPredictor):
    """One calibrated participant/block. scores() returns 40 scores in dataset key order."""

    def __init__(self, setup, ref_cov, personal, tdca, source_matrix):
        self.channels = 3
        self.meta = {"padded_reference_samples": 160 if setup.dataset == "wang" else 157}
        values, vectors = np.linalg.eigh(ref_cov)
        self.inv = (vectors * values ** -0.5) @ vectors.T
        self.root = (vectors * values ** 0.5) @ vectors.T
        self.eye, self.cov_filter = setup.eye, setup.cov_filter
        self.personal, self.tdca = personal, tdca
        self.group, self.bank, self.matrix = setup.group, setup.bank, source_matrix

    @torch.inference_mode()
    def scores(self, raw):
        raw = np.asarray(raw, dtype=np.float64)
        native, fixed = self.personal_branch(raw)
        latent = self.group(self.bank.single(raw))
        source = standard(torch.bmm(self.matrix, latent[:, :, None])[:, :, 0].numpy())
        tdca = standard(self.tdca.scores(native)[0])
        return fusion(fixed, source, tdca)

    def classify(self, raw):
        """Return the zero-based key index for a single 125-by-3 query."""
        return int(self.scores(raw).argmax())


@torch.inference_mode()
def enroll(dataset, subject, block, raw, freq, phase, screen, setup):
    """Fit personal branches using 40 labeled calibration trials. No query EEG is needed."""
    if (dataset != setup.dataset or fold_for(dataset, subject) != setup.fold
            or subject not in setup.heldout):
        raise ValueError(f"Target {dataset} S{subject:02d} is outside the checkpoint's held-out fold")
    if block not in range(BLOCK_COUNT[dataset]):
        raise ValueError(f"Block index is out of range for {dataset}: {block}")
    stimuli = _stimuli(dataset, freq, phase, screen)
    if not all(np.array_equal(a, b) for a, b in zip(stimuli, setup.stimuli)):
        raise ValueError("Target stimulus order or layout differs from initialization")
    freq, phase, _ = stimuli
    raw = np.asarray(raw, dtype=np.float64)
    if raw.shape != (40, 125, 3) or not np.isfinite(raw).all():
        raise ValueError("Expected a finite calibration array of shape (40, 125, 3)")
    x = np.pad(raw[None], ((0, 0), (0, 0), (35, 0), (0, 0)), mode="edge")
    config = fit_transport_person.Config(screen=screen, device="cpu")
    fixed = ResponseDecoder(replace(config, neighbor=0.0, extra_harm=0.0)).fit(x, freq, phase)
    personal = Portable.compile(fixed, channels=NAMES)
    cov = covariance(x[0], BANDS["wide"], False).mean(0)
    native = x[0] if dataset == "wang" else x[0, :, 3:]
    seed = 20261127 + int(subject) + int(block)
    with _augmentation_lock:
        previous_state = np.random.get_state()
        try:
            reference = fit_transport_person.train_reference(
                native, x[0], freq, phase, dataset, config, setup.mssame, seed, (5, 14, 8))
        finally:
            np.random.set_state(previous_state)
    tdca = ReferencePredictor(reference)
    registration = torch.from_numpy(prepare(x))
    matrix = torch.stack([EnrolledReadout(net, registration).templates for net in setup.nets])
    return BReader(setup, cov, personal, tdca, matrix)
