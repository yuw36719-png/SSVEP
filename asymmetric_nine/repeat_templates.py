"""Two-repeat templates in donor-derived temporal subspaces."""
import numpy as np
from scipy.linalg import eigh

from .personal import make_field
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
    idx = np.arange(125)
    return np.concatenate([x[..., np.clip(idx+shift, 0, 124), :] for shift in OFFSETS], axis=-1)


def row_norm(x):
    return np.linalg.norm(x, axis=-1).clip(1e-7)


class DonorTimeBasis:
    """Per-flicker temporal prior and separate maps for the same-flicker position contrast."""
    def __init__(self, means):
        # means: donor,40,5,time,9
        x = np.asarray(means, dtype=np.float32)
        x = normalize(x-x.mean(axis=-2, keepdims=True), (1, 2, 3, 4))
        centered = x-x.mean(axis=2, keepdims=True)
        profiles = centered.transpose(1, 3, 0, 2, 4).reshape(40,125,-1)
        shared = x.mean(2).transpose(1,2,0,3).reshape(40,125,-1)
        # Include the common signal as a weak prior for the time modes in a contrast.
        noise_kernel = (profiles @ profiles.transpose(0,2,1) / profiles.shape[-1]
                        + .15*(shared @ shared.transpose(0,2,1)) / shared.shape[-1])
        lam, axes = np.linalg.eigh(noise_kernel)
        lam = lam[:, -18:].clip(min=0)
        self.time_transform = ((axes[:, :, -18:] * (lam / (lam + .018))[:, None])
                               @ axes[:, :, -18:].transpose(0,2,1)).astype(np.float32)
        # Spatiotemporal dictionaries. Keep the same coordinate transformation
        # for all five positions so their contrasts remain commensurate.
        data = x.transpose(1,2,3,0,4).reshape(200,125,-1)
        data = delayed(data)
        self.mean_design = self._dictionary(data.reshape(40,5,125,-1).mean(1))
        self.diff_design = self._dictionary(grouped_center(data.reshape(40,5,125,-1)).reshape(200,125,-1))

    @staticmethod
    def _dictionary(data):
        flat = data.reshape(-1,data.shape[-1])
        covariance = flat.T @ flat / len(flat)
        values, axes = np.linalg.eigh(covariance)
        return np.ascontiguousarray(data @ (axes[:,-32:] / np.sqrt(values[-32:].clip(min=0) + .025*values[-1])))

    @staticmethod
    def _fit(x, y, kernel):
        n,_,d = x.shape
        xx = x.swapaxes(1,2) @ x / 125
        xy = x.swapaxes(1,2) @ y / 125
        cov = (kernel @ xx.reshape(n,-1)).reshape(-1,d,d)
        xy = (kernel @ xy.reshape(n,-1)).reshape(-1,d,y.shape[-1])
        ridge = .20*np.trace(cov,axis1=1,axis2=2)/d + 1e-6
        cov[:,np.arange(d),np.arange(d)] += ridge[:,None]
        return x @ np.linalg.solve(cov,xy)

    def adapt(self, mean):
        frequency = FREQUENCIES[:,None] - FREQUENCIES
        rr, cc = np.divmod(np.arange(40), 8)
        screen_dist = (rr[:,None]-rr)**2 + (cc[:,None]-cc)**2
        neighbors = (.07 + .55*np.exp(-.5*(frequency/1.6)**2)
                     + .38*np.exp(-.5*screen_dist/3))
        center = self._fit(self.mean_design, mean.mean(1), neighbors/neighbors.sum(1,keepdims=True))
        same_pos = np.equal.outer(np.arange(5),np.arange(5))
        coupling = (neighbors[:,None,:,None]*(.5 + .5*same_pos[None,:,None,:])).reshape(200,200)
        target = grouped_center(mean).reshape(200,125,9)
        diff = self._fit(self.diff_design, target, coupling/coupling.sum(1,keepdims=True))
        return center.astype(np.float32),grouped_center(diff.reshape(40,5,125,9)).astype(np.float32)


def metric(first, second):
    """Repeat differences estimate within-target noise without subtracting a fitted mean."""
    def cov(v):
        v = v.reshape(-1, v.shape[-1]).astype(np.float64)
        return (v.T @ v) / len(v)
    noise = cov(first-second) * .5
    mean = (first+second)*.5
    shape = (40,5,125,mean.shape[-1])
    pos = grouped_center(mean.reshape(shape))
    within = cov(pos) - .4*noise
    signal = cov(mean) - .5*noise
    # Balancing class-mean and within-region covariance preserves position information.
    signal += 2*within
    noise += max(.03*noise.trace()/len(noise),1e-8)*np.eye(len(noise))
    values, axes = eigh(signal,noise)
    strength = np.maximum(values,0)
    shrink = .12 + .88*strength/(strength+.15)
    return np.ascontiguousarray((axes * np.sqrt(shrink)).astype(np.float32))


class RepeatBand:
    def __init__(self, first, second, donors):
        first = first - first.mean(axis=-2,keepdims=True)
        second = second - second.mean(axis=-2,keepdims=True)
        self.axes = metric(delayed(first),delayed(second))
        raw = ((first+second)*.5).reshape(40,5,125,9)
        shared, donor = donors.adapt(raw)
        harmonic, transient = make_field(raw.reshape(200,125,9), ALL_TARGETS, 1., 2)
        field = harmonic + .45*transient
        personal = grouped_center(field)
        # Only apply the temporal prior to residuals. Two repeats then supply
        # target-specific deviations from pooled personal and cohort means.
        base = .55*personal + .45*donor
        residual = grouped_center(raw)-base
        matched = (donors.time_transform[:,None] @ residual)
        observed = base + .60*matched + .12*(residual-matched)
        mean = (.4*shared + .45*field.mean(axis=1) + .15*raw.mean(axis=1))
        delayed_mean = delayed(mean) @ self.axes
        self.mean = np.ascontiguousarray(delayed_mean.reshape(40,-1))
        self.mean_power = row_norm(self.mean)**2
        self.variants=[]
        for variant in (donor,personal,observed,.25*donor+.20*personal+.55*observed):
            diff = delayed(variant.reshape(200,125,9)) @ self.axes
            d = np.ascontiguousarray(diff.reshape(40,5,-1))
            # Conditional Gaussian nearest-template score, with a per-query,
            # per-candidate-region scale fitted on its shared template.
            bias = (d*(self.mean[:,None,:]+.5*d)).sum(axis=-1)
            self.variants.append((d.reshape(200,-1),bias))

    def score(self,x):
        x = x - x.mean(axis=-2,keepdims=True)
        flat = np.ascontiguousarray((delayed(x) @ self.axes).reshape(len(x),-1))
        divisor = row_norm(flat)[:,None] * np.sqrt(self.mean_power)
        common = flat @ self.mean.T
        corr = common / divisor
        gain = np.maximum(common/self.mean_power, 0)
        scores = [np.broadcast_to(corr[:,:,None],(len(flat),40,5)).reshape(len(flat),200)]
        for d,bias in self.variants:
            dist = (flat @ d.T).reshape(len(flat),40,5) - gain[:,:,None]*bias
            scores.append((dist/divisor[:,:,None]).reshape(len(flat),200))
        return np.stack(scores)


class RepeatTemplates:
    """Fit with two labelled copies per target and score arbitrary unordered trials."""
    def __init__(self, calibration, labels, donors):
        labels = np.asarray(labels)
        x = np.asarray(calibration)
        if (labels.shape != (400,) or labels.dtype.kind not in "iu" or x.shape != (5,400,125,9)
                or not np.isfinite(x).all() or not np.array_equal(np.sort(labels),np.repeat(ALL_TARGETS,2))):
            raise ValueError("Expected two calibration observations for each target in all five bands")
        order = np.argsort(labels,kind="stable")
        x = x[:,order].reshape(5,200,2,125,9)
        self.readers = [RepeatBand(b[:,0],b[:,1],d) for b,d in zip(x,donors,strict=True)]

    def features(self,query):
        x = np.asarray(query)
        if x.ndim!=4 or x.shape[0]!=5 or x.shape[2:]!=(125,9) or not np.isfinite(x).all():
            raise ValueError("Expected 0.5-s queries with nine channels and five bands")
        parts = [w * model.score(q) for w,model,q in zip(BAND_WEIGHTS,self.readers,x,strict=True)]
        return np.sum(parts,axis=0)


def load_donors(cache, subjects):
    banks=[]
    for j in range(1,6):
        items=[]
        for s in subjects:
            a=np.load(cache/f"S{s}"/f"band{j}.npy", mmap_mode="r", allow_pickle=False)
            items.append(a[...,35:160].mean(1).swapaxes(1,2).reshape(40,5,125,9))
        banks.append(DonorTimeBasis(items))
    return banks


def encode(parts):
    z=np.asarray(parts,dtype=np.float32).reshape(len(FEATURES),-1,40,5)
    common=z[0,:,:,0]
    group=((common-common.mean(1,keepdims=True))/common.std(1,keepdims=True).clip(1e-6))[:,:,None]
    fields=[]
    for v in z[1:-1]:
        d=v-v.mean(axis=-1,keepdims=True)
        local=np.sqrt(np.mean(d*d,axis=-1,keepdims=True))
        global_rms=np.sqrt(np.mean(d*d,axis=(1,2),keepdims=True)).clip(1e-7)
        fields.append(np.clip(d/global_rms,-10,10))
        fields.append(d/np.maximum(local,.10*global_rms))
    return group,np.concatenate(fields,axis=-1)
