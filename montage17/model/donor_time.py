"""Two-repeat templates in donor-derived temporal subspaces."""
import numpy as np
from scipy.linalg import eigh

from .transfer import FREQUENCIES


FEATURES = ("mean", "within_donor", "within_personal", "within_repeat", "within_blend")
OFFSETS = (-2, 0, 2)
BAND_WEIGHTS = (np.arange(1, 6) ** -1.5 + .2).astype(np.float32)
ALL_TARGETS = np.arange(200)


def grouped_center(x):
    return x - x.mean(axis=1, keepdims=True)


def normalize(x, axes):
    return x / np.maximum(np.sqrt(np.mean(x*x, axis=axes, keepdims=True)), 1e-6)


def delayed(x):
    samples = x.shape[-2]
    idx = np.arange(samples)
    return np.concatenate([x[..., np.clip(idx+shift, 0, samples-1), :] for shift in OFFSETS], axis=-1)


def row_norm(x):
    return np.linalg.norm(x, axis=-1).clip(1e-7)


class DonorTimeBasis:
    """Per-flicker temporal prior and separate maps for the same-flicker position contrast."""
    def __init__(self, means):
        # means: donor,40,5,time,channel
        x = np.asarray(means, dtype=np.float32)
        samples = x.shape[-2]
        x = normalize(x-x.mean(axis=-2, keepdims=True), (1, 2, 3, 4))
        centered = x-x.mean(axis=2, keepdims=True)
        profiles = centered.transpose(1, 3, 0, 2, 4).reshape(40,samples,-1)
        shared = x.mean(2).transpose(1,2,0,3).reshape(40,samples,-1)
        # Include the common signal as a weak prior for the time modes in a contrast.
        noise_kernel = (profiles @ profiles.transpose(0,2,1) / profiles.shape[-1]
                        + .15*(shared @ shared.transpose(0,2,1)) / shared.shape[-1])
        lam, axes = np.linalg.eigh(noise_kernel)
        lam = lam[:, -18:].clip(min=0)
        self.time_transform = ((axes[:, :, -18:] * (lam / (lam + .018))[:, None])
                               @ axes[:, :, -18:].transpose(0,2,1)).astype(np.float32)
        # Spatiotemporal dictionaries. Keep the same coordinate transformation
        # for all five positions so their contrasts remain commensurate.
        data = x.transpose(1,2,3,0,4).reshape(200,samples,-1)
        data = delayed(data)
        self.mean_design = self._dictionary(data.reshape(40,5,samples,-1).mean(1))
        self.diff_design = self._dictionary(grouped_center(data.reshape(40,5,samples,-1)).reshape(200,samples,-1))

    @staticmethod
    def _dictionary(data):
        flat = data.reshape(-1,data.shape[-1])
        covariance = flat.T @ flat / len(flat)
        values, axes = np.linalg.eigh(covariance)
        return np.ascontiguousarray(data @ (axes[:,-32:] / np.sqrt(values[-32:].clip(min=0) + .025*values[-1])))

    @staticmethod
    def _fit(x, y, kernel):
        n,samples,d = x.shape
        xx = x.swapaxes(1,2) @ x / samples
        xy = x.swapaxes(1,2) @ y / samples
        cov = (kernel @ xx.reshape(n,-1)).reshape(-1,d,d)
        xy = (kernel @ xy.reshape(n,-1)).reshape(-1,d,y.shape[-1])
        ridge = .20*np.trace(cov,axis1=1,axis2=2)/d + 1e-6
        cov[:,np.arange(d),np.arange(d)] += ridge[:,None]
        return x @ np.linalg.solve(cov,xy)

    def adapt(self, mean):
        samples = mean.shape[-2]
        frequency = FREQUENCIES[:,None] - FREQUENCIES
        rr, cc = np.divmod(np.arange(40), 8)
        screen_dist = (rr[:,None]-rr)**2 + (cc[:,None]-cc)**2
        neighbors = (.07 + .55*np.exp(-.5*(frequency/1.6)**2)
                     + .38*np.exp(-.5*screen_dist/3))
        center = self._fit(self.mean_design, mean.mean(1), neighbors/neighbors.sum(1,keepdims=True))
        same_pos = np.equal.outer(np.arange(5),np.arange(5))
        coupling = (neighbors[:,None,:,None]*(.5 + .5*same_pos[None,:,None,:])).reshape(200,200)
        target = grouped_center(mean).reshape(200,samples,mean.shape[-1])
        diff = self._fit(self.diff_design, target, coupling/coupling.sum(1,keepdims=True))
        return center.astype(np.float32),grouped_center(diff.reshape(40,5,samples,mean.shape[-1])).astype(np.float32)
