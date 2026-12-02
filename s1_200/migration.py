"""Personal harmonic decoder for the Ming 200-target offline data.

Training takes labelled calibration blocks in the public MAT class order. Scoring
accepts independent unlabelled queries in any order. Source D's decoder.py,
delay.py, deploy.py and covariance_readout.py are imported read-only. Target
filtering is supplied by the caller so all comparison methods see the same bank.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy import linalg
from scipy.ndimage import gaussian_filter1d
from scipy.special import softmax

SOURCE = Path(__file__).resolve().parent / "source"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
from covariance_readout import BANDS, covariance, transforms
from decoder import Config as OscillatorConfig, oscillators
from delay import DelayBand, DelayConfig, shift_wave
from deploy import shifted_queries
from subspace import ccov


@dataclass(frozen=True)
class PersonalSettings(DelayConfig):
    # D_no_surround values in the frozen personal branch, except five
    # externally supplied Ming filter bands and arbitrary decision length.
    bands: int = 5
    envelope: int = 4
    rank: int = 5
    scan_ms: float = 8.
    adaptive_scan: bool = True
    metric_width: float = 2.
    global_share: float = .25
    time_weight: float = .2
    layout_weight: float = .45
    same_target: float = .12
    use_projection_norm: bool = False


CFG = PersonalSettings()
BLOCK_ROW, BLOCK_COL = np.divmod(np.arange(40), 8)
BLOCK_FREQ = 8. + BLOCK_COL + .2 * BLOCK_ROW
NOMINAL_PHASE = np.remainder((5 * BLOCK_COL + BLOCK_ROW) * .35 * np.pi, 2*np.pi)
FREQ = np.repeat(BLOCK_FREQ, 5)
SCAN_GRID = np.array([-16., -10., -5., 0., 5., 10., 16.])
OFFSETS = np.arange(-CFG.train_jitter, CFG.train_jitter+1)


def effective_phase(scan_ms):
    return NOMINAL_PHASE - 2*np.pi * BLOCK_FREQ * ((BLOCK_ROW-2)/4.) * scan_ms/1000.


class FieldOperator:
    """Equivalent sufficient statistics with one distinct design per flicker."""
    def __init__(self, n_samples, scan_ms, mode, leave_self=False):
        if mode not in ("original", "adapted", "own", "matched_own"):
            raise ValueError("Invalid field mode")
        if mode in ("own", "matched_own") and leave_self:
            raise ValueError("An own-class operator has no other target donors")
        self.mode = mode
        self.leave_self = leave_self
        config = OscillatorConfig(harmonics=CFG.harmonics, latency=CFG.latency,
                                  envelope=CFG.envelope)
        self.design = oscillators(BLOCK_FREQ, effective_phase(scan_ms), config, n_samples)
        self.gram = self.design.transpose(0, 2, 1) @ self.design
        self.kernel = np.exp(-.5*((BLOCK_FREQ[:,None]-BLOCK_FREQ)/CFG.width)**2)
        if mode == "adapted" and leave_self:
            np.fill_diagonal(self.kernel, 0.)
        if mode in ("own", "matched_own"):
            gram = self.gram
        else:
            # For A, each flicker has five donors and excluding k removes one
            # donor at the same flicker. B has one donor per flicker/position.
            mult = 5 if mode == "original" else 1
            summed = mult * (self.kernel @ self.gram.reshape(40, -1)).reshape(self.gram.shape)
            self.divisor = mult * self.kernel.sum(1)
            if mode == "original" and leave_self:
                summed -= self.gram
                self.divisor -= 1.
            gram = summed / self.divisor[:,None,None]
        dims = gram.shape[-1]
        penalty = .025 * gram.trace(axis1=1, axis2=2) / dims
        regularized = gram + penalty[:,None,None]*np.eye(dims)
        # H (G+lambda I)^(-1) reused for all five positions and subbands.
        self.reconstruct = np.linalg.solve(regularized, self.design.transpose(0,2,1)).transpose(0,2,1)

    def __call__(self, mean_trials):
        """[target,time,feature] -> same shape."""
        if mean_trials.ndim != 3 or len(mean_trials) != 200:
            raise ValueError("A field requires 40 flickers times five ordered positions")
        t,d = mean_trials.shape[1:]
        y = mean_trials.reshape(40,5,t,d)
        if self.mode == "original":
            common = y.mean(axis=(0,1), keepdims=True)
        elif self.mode in ("adapted", "matched_own"):
            common = y.mean(axis=0, keepdims=True)
        else:
            common = 0.
        raw = self.design.transpose(0,2,1)[:,None] @ (y-common)
        if self.mode == "original":
            sums = self.kernel @ raw.sum(axis=1).reshape(40,-1)
            pooled = sums.reshape(40,1,raw.shape[2],d)
            if self.leave_self:
                pooled = pooled - raw
            cross = pooled / self.divisor[:,None,None,None]
        elif self.mode == "adapted":
            sums = self.kernel @ raw.reshape(40,-1)
            cross = sums.reshape(raw.shape) / self.divisor[:,None,None,None]
        else:
            cross = raw
        field = common + self.reconstruct[:,None] @ cross
        if field.shape[1] == 1:  # A final fit is identical within a flicker.
            field = np.broadcast_to(field,y.shape)
        return field.reshape(mean_trials.shape)


@lru_cache(maxsize=42)
def operator(n_samples, scan_ms, mode, leave_self=False):
    return FieldOperator(n_samples, scan_ms, mode, leave_self)


def patch_filtered(filtered, n_samples):
    """Ming epoch filter; personal method takes the original six backward lags."""
    end = 35+n_samples
    return np.concatenate([filtered[...,35-j:end-j].swapaxes(-1,-2)
                           for j in range(CFG.lag+1)], axis=-1)


def covariance_input(raw, n_samples):
    response = raw[...,35:35+n_samples].swapaxes(-1,-2)
    return np.pad(response, ((0,0),(35,0),(0,0)), mode="edge")


def estimate_scan(observed, mode, n_samples):
    if mode == "own":
        # Scalar phase rotation cannot affect a single-class ridge fit; a
        # between-class leave-out scan objective is unavailable in this arm.
        return 0.
    loss = np.zeros(len(SCAN_GRID))
    for idx in (0,2):
        center = observed[idx].mean(0)
        for j,scan in enumerate(SCAN_GRID):
            prediction = operator(n_samples,float(scan),mode,True)(center)
            cov = ccov(center-prediction)
            cov += max(.003*np.trace(cov)/len(cov),1e-8)*np.eye(len(cov))
            loss[j] += np.linalg.slogdet(cov)[1]
    weights = softmax(-2*(loss-loss.min())-.5*((SCAN_GRID-CFG.scan_ms)/12.)**2)
    return float(weights @ SCAN_GRID)


def align(observed, mode, n_samples, scan):
    blocks,classes,t,d = observed[0].shape
    shifts = np.zeros((blocks,classes))
    if mode == "own" and blocks == 1:
        return observed,shifts
    field = operator(n_samples,scan,mode,mode != "own")
    aligned = observed
    for _ in range(CFG.train_steps):
        scores = np.zeros((blocks,classes,len(OFFSETS)))
        for b,(bank,current) in enumerate(zip(observed,aligned)):
            if mode == "own":
                # Leave the *physical trial* out of its own class reference.
                total = current.sum(0)
                expected = np.stack([field((total-x)/(blocks-1)) for x in current])
                signal_scatter = ccov(expected)/(blocks*classes*t)
            else:
                expected = field(current.mean(0))
                signal_scatter = ccov(expected)/(classes*t)
            noise = ccov(bank-expected)/(blocks*classes*t)
            noise += max(.002*np.trace(noise)/d,1e-8)*np.eye(d)
            _,w = linalg.eigh(signal_scatter,noise)
            test,ref = bank @ w[:,-4:], expected @ w[:,-4:]
            scale = np.maximum(np.sqrt((test**2).sum(axis=(-2,-1))*
                                       (ref**2).sum(axis=(-2,-1))),1e-8)
            for j,lag in enumerate(OFFSETS):
                scores[:,:,j] += (shift_wave(test,lag)*ref).sum(axis=(-2,-1))/scale/(b+1)**.5
        normalizer = sum((i+1)**-.5 for i in range(len(observed)))
        weights = softmax(CFG.align_temp*scores/normalizer-.5*(OFFSETS/CFG.align_prior)**2,axis=-1)
        shifts = weights @ OFFSETS.astype(float)
        aligned = []
        for bank in observed:
            combined = np.zeros_like(bank,dtype=np.float64)
            for j,lag in enumerate(OFFSETS):
                combined += shift_wave(bank,lag)*weights[:,:,j,None,None]
            aligned.append(combined)
    return aligned,shifts


def lag_prior(train_lags):
    row,col = np.repeat((BLOCK_ROW-2)/2.,5),np.repeat((BLOCK_COL-3.5)/3.5,5)
    layout = np.column_stack((np.ones(200),row,col,row*col,row**2-.5,col**2-.43))
    observation = train_lags.mean(0)
    coef = np.linalg.solve(layout.T @ layout+2*np.eye(6),layout.T @ observation)
    return np.clip(-(CFG.layout_weight*(layout@coef)+CFG.same_target*observation),
                   -CFG.jitter,CFG.jitter)


def matched_pattern(spatial, aligned, field, q):
    # Original same-space intervention in template_ablation_20261128/run.py.
    mu = (1-CFG.local)*field+CFG.local*aligned.mean(0)
    m = mu @ spatial
    proj = q @ (q.transpose(0,2,1) @ m)
    norm = np.sqrt((m*m).sum((1,2))+CFG.projected*(proj*proj).sum((1,2)))
    pattern = (m+CFG.projected*proj)/np.maximum(norm,1e-12)[:,None,None]
    sig = gaussian_filter1d(((field@spatial)**2).mean(axis=(0,2)),9)
    resid = (aligned-field)@spatial
    noise = gaussian_filter1d((resid**2).mean(axis=(0,1,3)),9)
    gain = (sig/np.maximum(noise,1e-12))**CFG.time_weight
    return pattern*np.clip(gain/max(gain.mean(),1e-12),.35,2.)[None,:,None]


class PersonalReader:
    def __init__(self, filters, center, ref_cov, n_samples, scan_ms, mode):
        self.filters = filters
        self.center = center
        self.ref_cov = ref_cov
        self.n_samples = n_samples
        self.scan_ms = scan_ms
        self.mode = mode

    def scores(self, raw_queries, filtered_queries, matched_own=False):
        raw,bank = np.asarray(raw_queries),np.asarray(filtered_queries)
        if raw.ndim != 3 or raw.shape[2] != 185 or bank.shape != (CFG.bands,)+raw.shape:
            raise ValueError("Expected query [N,channel,185], bank [5,N,channel,185]")
        if matched_own and self.mode != "adapted":
            raise ValueError("Matched own-final is defined on the adapted reader")
        if not np.isfinite(raw).all() or not np.isfinite(bank).all():
            raise ValueError("Nonfinite query")
        score = np.zeros((len(raw),200,2*CFG.jitter+1), dtype=np.float32)
        observed = covariance_input(raw,self.n_samples)
        _,mapping = next(transforms(self.ref_cov,observed,"wide",[.85]))
        for b,regions in enumerate(self.filters):
            # Linear subject/trial sensor maps commute with temporal filtering.
            x = (bank[b].swapaxes(-1,-2) @ mapping).swapaxes(-1,-2)
            patches = patch_filtered(x,self.n_samples).astype(np.float32)
            for ids,w,pattern,own_pattern in regions:
                u = patches @ w
                norm = np.maximum(np.sqrt((u*u).sum(axis=(1,2))),1e-10)
                corr = shifted_queries(u,CFG.jitter) @ (own_pattern if matched_own else pattern)
                corr = corr.reshape(len(raw),2*CFG.jitter+1,len(ids)).transpose(0,2,1)
                corr /= norm[:,None,None]
                score[:,ids] += ((b+1)**(-CFG.weight_power)+.25)*corr*abs(corr)
        offset = np.arange(-CFG.jitter,CFG.jitter+1)-self.center[:,None]
        around = np.maximum(1-abs(offset),0)
        anchor = (score*around).sum(-1)
        best = (score-CFG.test_prior*(offset/CFG.jitter)**2).max(-1)
        out = (1-CFG.pooling)*anchor+CFG.pooling*best
        if not np.isfinite(out).all():
            raise ArithmeticError("Nonfinite personal scores")
        return out


def fit(raw_train, filtered_train, mode, n_samples):
    """Fit one isolated fold. Train [block,200,channel,185], bank [5,...]."""
    raw,banks = np.asarray(raw_train),np.asarray(filtered_train)
    if mode not in ("own","original","adapted") or n_samples not in (50,125):
        raise ValueError("Expected registered mode and 50 or 125 decision samples")
    if raw.ndim != 4 or raw.shape[1] != 200 or raw.shape[-1] != 185 or banks.shape != (5,)+raw.shape:
        raise ValueError("Expected calibration [block,200,channel,185], bank [5,...]")
    if not len(raw) or not np.isfinite(raw).all() or not np.isfinite(banks).all():
        raise ValueError("Empty or nonfinite calibration data")
    ref = covariance(covariance_input(raw.reshape(-1,*raw.shape[2:]),n_samples),
                     BANDS["wide"],False).mean(0)
    observed = [patch_filtered(x,n_samples) for x in banks]
    scan = estimate_scan(observed,mode,n_samples)
    aligned,lags = align(observed,mode,n_samples,scan)
    phase = np.repeat(effective_phase(scan),5)
    q = np.linalg.qr(oscillators(FREQ,phase,OscillatorConfig(harmonics=CFG.harmonics),
                                 n_samples))[0]
    projector = operator(n_samples,scan,mode)
    groups = [np.flatnonzero(np.isin(FREQ,hz)) for hz in np.array_split(np.sort(BLOCK_FREQ),2)]
    filters = []
    for bank,train in zip(observed,aligned):
        mean = train.mean(0)
        field = projector(mean)
        own = operator(n_samples,scan,"matched_own")(mean) if mode=="adapted" else None
        regions = []
        for ids in groups:
            metric = np.exp(-.5*((FREQ-FREQ[ids].mean())/CFG.metric_width)**2)
            metric = CFG.global_share+(1-CFG.global_share)*metric
            reg = DelayBand().fit(bank,train,np.ones(200),FREQ,phase,CFG,field,metric)
            def compact(values):
                return np.ascontiguousarray(values[ids].reshape(len(ids),-1).T,dtype=np.float32)
            pattern = compact(reg.pattern[:,CFG.jitter])
            control = compact(matched_pattern(reg.w,train,own,q)) if own is not None else None
            regions.append((ids,reg.w.astype(np.float32),pattern,control))
        filters.append(regions)
    return PersonalReader(filters,lag_prior(lags),ref,n_samples,scan,mode)

