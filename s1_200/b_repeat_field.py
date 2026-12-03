"""Personal harmonic waveform matching for two calibration repeats at the published nine channels."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.signal.windows import tukey

ROW, COL = np.divmod(np.arange(40), 8)
FREQ = 8. + COL + .2 * ROW
PHASE = (5 * COL + ROW) * .35 * np.pi - 2*np.pi*FREQ*(ROW-2)/4*.008
HARMONICS = np.arange(1, 7)
TIME = np.arange(125) / 250. + .01
ANGLE = (2*np.pi*FREQ[:,None]*TIME + PHASE[:,None])[:,None,:] * HARMONICS[None,:,None]
WINDOW = tukey(125, .35)
# Soft early/late envelopes retain transient changes without estimating a latency from a query.
EARLY = np.linspace(1.4,.6,125)
WINDOWS = WINDOW * np.stack((EARLY, EARLY[::-1]))
KERNEL = (np.exp(-1j*ANGLE)[:,None] *
          (WINDOWS / WINDOWS.sum(1,keepdims=True))[None,:,None,:]).astype(np.complex64)
PREFERRED = np.clip(((FREQ[:,None]*HARMONICS-8)//8).astype(int),0,4)
NEAR_FREQ = np.exp(-.5*((FREQ[:,None]-FREQ)/1.25)**2)
NEAR_SPACE = np.exp(-.5*((ROW[:,None]-ROW)/1.45)**2 - .5*((COL[:,None]-COL)/1.55)**2)
PAIR = np.triu_indices(9,1)


def unit(x, axis):
    return x / np.maximum(np.sqrt(np.sum(np.abs(x)**2,axis=axis,keepdims=True)),1e-8)


def smooth(spec, kernel):
    shape = spec.shape
    w = kernel / kernel.sum(1, keepdims=True)
    return (w.astype(np.float32) @ spec.reshape(40,-1)).reshape(shape)


def harmonic_response(inputs, group):
    """Return each trial's complex harmonic response in its candidate stimulus phase frame."""
    n = inputs.shape[1]
    result = np.empty((n,2,6,9),np.complex64)
    for band in np.unique(PREFERRED[group]):
        harmonics = np.flatnonzero(PREFERRED[group] == band)
        kernel = KERNEL[group][:,harmonics].reshape(-1,125)
        x = inputs[band,:,:,35:160].astype(np.float32)
        proj = (x @ kernel.T).transpose(0,2,1).reshape(n,2,len(harmonics),9)
        result[:,:,harmonics] = proj
    return result


def position_features(z, common, scale):
    """Matched sensor phase, relative phase and magnitude of each spatial difference."""
    z = z / scale
    ref = np.sum(z * common.conj(),axis=-1,keepdims=True)
    relative = z * ref.conj() / np.maximum(np.abs(ref),.2)
    channels = z[...,PAIR[0]] - z[...,PAIR[1]]
    return np.concatenate((z.real,z.imag,relative.real,relative.imag,np.abs(z),
                           np.abs(channels)),axis=-1).reshape(len(z),-1)


def trial_scales(bands):
    # Remove broadband single-trial amplitude, keeping relative channel topography.
    x = bands[0,...,35:160].astype(np.float32)
    return np.sqrt(np.mean(x*x,axis=(-1,-2))).clip(min=1e-5)


class RepeatField:
    def __init__(self, raw, bank):
        if np.shape(raw)!=(2,200,9,185) or np.shape(bank)!=(5,2,200,9,185):
            raise ValueError("Harmonic templates require two training blocks of 200 nine-electrode records")
        bank = np.asarray(bank).reshape(5,2,40,5,9,185)
        response = []
        for g in range(40):
            b = bank[:,:,g].reshape(5,10,9,185)
            response.append(harmonic_response(b,g) / trial_scales(b)[:,None,None,None])
        z = np.stack(response)
        energy = np.mean(np.abs(z)**2,axis=1)
        self.scale = np.sqrt(smooth(energy,.5*NEAR_FREQ + .5*np.eye(40)) + 1e-6)
        mean = z.mean(1)
        self.common = unit(smooth(mean,.7*NEAR_FREQ + 3*np.eye(40))/self.scale,-1)

        # Whiten across electrodes only inside each harmonic. Means from different
        # frequencies are pooled after demodulation into the same phase frame.
        self.region_template = unit((smooth(mean,NEAR_FREQ)+mean)/self.scale,(1,2,3))
        x = np.stack([position_features(z[g],self.common[g],self.scale[g]) for g in range(40)])
        x = x.reshape(40,2,5,-1)
        # Each class has precisely two observations. Keep the between-position
        # component of the shared-frequency harmonic and attenuate noisy directions.
        self.feature_scale = np.maximum(x.std(axis=(0,1,2)),.12)
        x /= self.feature_scale
        means = x.mean(1)
        group = means.mean(1)
        self.group_pattern = unit(.5*group+.5*smooth(group,NEAR_FREQ),1)
        component = np.einsum("grpd,gd->grp", x, self.group_pattern)
        observed = x - component[:,:,:,None]*self.group_pattern[:,None,None,:]
        mean = observed.mean(1)
        contrast = mean - mean.mean(1,keepdims=True)
        centers = (.12*contrast + .50*smooth(contrast,NEAR_FREQ)
                   + .28*smooth(contrast,NEAR_SPACE) + .10*contrast.mean(0))
        residual = observed - mean.mean(1)[:,None,None,:] - centers[:,None]
        residual = residual.reshape(400,-1).astype(np.float64)
        diag = .68*np.mean(residual**2,axis=0)+.095
        u = residual*np.sqrt(.32/len(residual))
        mid = cho_factor(np.eye(400)+(u/diag)@u.T)
        coeff = centers.reshape(200,-1)/diag
        coeff -= (coeff@u.T) @ cho_solve(mid,u/diag)
        # Normalize template energy without learning a class-specific output offset.
        norm = np.sqrt(np.sum(coeff*centers.reshape(200,-1),axis=1).clip(min=1e-6))
        denom = .6*norm + .4*np.repeat(norm.reshape(40,5).mean(1),5)
        self.weights = (coeff/denom[:,None]).reshape(40,5,-1).astype(np.float32)

    def components(self,raw,bank):
        raw, bank = np.asarray(raw), np.asarray(bank)
        if raw.ndim!=3 or raw.shape[1:]!=(9,185) or bank.shape!=(5,*raw.shape):
            raise ValueError("Expected one or more nine-electrode queries in the published order")
        scale = trial_scales(bank)[:,None,None,None]
        group = np.empty((len(raw),40),np.float32)
        position = np.empty((len(raw),40,5),np.float32)
        for g in range(40):
            z = harmonic_response(bank,g)/scale
            group[:,g] = np.sum((unit(z/self.scale[g],(1,2,3)) *
                                 self.region_template[g].conj()).real,axis=(1,2,3))
            x = position_features(z,self.common[g],self.scale[g]) / self.feature_scale
            m = self.group_pattern[g]
            x -= (x @ m)[:,None]*m
            position[:,g] = x @ self.weights[g].T
        return group, position

    def scores(self,raw,bank):
        group, position = self.components(raw,bank)
        group -= group.mean(1,keepdims=True)
        group /= np.maximum(group.std(1,keepdims=True),1e-6)
        position -= position.mean(2,keepdims=True)
        position /= np.maximum(np.sqrt(np.mean(position**2,axis=(1,2),keepdims=True)),1e-6)
        return (3.2*group[:,:,None] + position).reshape(len(raw),200)

