"""Match each candidate's harmonic spatial pattern using only personal calibration."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.signal.windows import tukey

ROWS, COLS = np.divmod(np.arange(40), 8)
FREQ = 8 + COLS + .2*ROWS
HARM = np.arange(1,7)
CARRIER = np.exp(-2j*np.pi*FREQ[:,None,None]*HARM[None,:,None]*np.arange(125)/250)
CARRIER = np.asarray(CARRIER*tukey(125,.35)/62.5,np.complex64)
I,J = np.triu_indices(9,1)


def response(band):
    v = np.ascontiguousarray(band[...,35:160].swapaxes(-1,-2),dtype=np.float32)
    return v-v.mean(axis=-2,keepdims=True)


def whiten(x):
    flat=x.reshape(-1,9).astype(np.float64)
    values,vec=np.linalg.eigh(flat.T @ flat /len(flat))
    ridge=max(.05*values.mean(),1e-8)
    return np.asarray((vec*(values.clip(min=0)+ridge)**-.5) @ vec.T,np.float32)


def features(x,g):
    z=CARRIER[g] @ x
    power=np.abs(z)**2
    magnitude=np.sqrt(power.mean(-1,keepdims=True))
    norm=z / np.maximum(magnitude,.075)
    edges=norm[...,I] * norm[...,J].conj()
    # Conjugate products are invariant to the common phase of each harmonic.
    # Amplitudes retain complementary information on how strongly each sensor responds.
    blocks=(np.abs(norm)**2,edges.real,edges.imag,np.log1p(12*np.abs(z)))
    return np.concatenate(blocks,axis=-1).reshape(len(x),-1)


class PersonalTopography:
    """Compare observed and expected departures from each flicker's common topography."""
    def __init__(self, raw, bank):
        if raw.shape!=(2,200,9,185) or bank.shape!=(5,2,200,9,185):
            raise ValueError("Require two complete 200-target, nine-electrode calibration blocks")
        x=response(bank[0])
        self.white=whiten(x)
        x=(x @ self.white).reshape(2,40,5,125,9)
        feat=np.stack([features(x[:,g].reshape(10,125,9),g).reshape(2,5,-1)
                       for g in range(40)],axis=1)
        self.location=feat.mean(axis=(0,1,2))
        self.scale=np.sqrt(feat.var(axis=(0,1,2))+.12**2)
        feat=self.standardize(feat)
        observed=feat.mean(0)
        common=observed.mean(1)
        diffs=observed-common[:,None]
        # Pool within-position contrasts across nearby screen locations and frequencies.
        distance=((ROWS[:,None]-ROWS)/1.7)**2+((COLS[:,None]-COLS)/1.7)**2
        kernel=.1+np.exp(-.5*distance)
        kernel/=kernel.sum(1,keepdims=True)
        center=.15*diffs+.85*np.einsum("gh,hpd->gpd",kernel,diffs)
        self.common=.55*common+.45*(kernel@common)
        repeat=((feat[0]-feat[1])/np.sqrt(2.)).reshape(200,-1).astype(np.float64)
        resid=(feat-self.common[None,:,None,:]-center).reshape(400,-1).astype(np.float64)
        cov=.5*(repeat.T@repeat/200)+.5*(resid.T@resid/400)
        cov=.65*cov+np.diag(.35*cov.diagonal()+.05)
        rows=center.reshape(200,-1)
        directions=cho_solve(cho_factor(cov),rows.T).T
        norm=np.sqrt(np.maximum((directions*rows).sum(-1,keepdims=True),1e-7))
        self.directions=(directions/norm).reshape(center.shape).astype(np.float32)

    def standardize(self, value):
        return np.clip((value-self.location)/self.scale,-5,5)

    def scores(self, raw, bank):
        if raw.ndim!=3 or raw.shape[1:]!=(9,185) or bank.shape!=(5,*raw.shape):
            raise ValueError("Expected corresponding raw and five-band nine-electrode queries")
        x=response(bank[0]) @ self.white
        out=np.empty((len(x),40,5),np.float32)
        for g in range(40):
            v=self.standardize(features(x,g))-self.common[g]
            out[:,g]=v @ self.directions[g].T
        return out.reshape(-1,200)

