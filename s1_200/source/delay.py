"""Fit a subject's shared stimulus response after estimating calibration-trial latency."""
from dataclasses import dataclass
import numpy as np
from scipy import linalg
from scipy.ndimage import gaussian_filter1d
from scipy.special import softmax
from decoder import Config, templates, oscillators
from subspace import SubspaceConfig, ccov, filtered, patches

@dataclass(frozen=True)
class DelayConfig(SubspaceConfig):
    envelope: int = 2
    lag: int = 5
    rank: int = 5
    jitter: int = 3
    local: float = .16
    train_steps: int = 2
    train_jitter: int = 3
    align_temp: float = 17.
    align_prior: float = 1.7
    pooling: float = .65
    test_prior: float = .035
    reliability: float = 0.
    common_shift: float = 1.
    use_projection_norm: bool = True
    scan_ms: float = 0.
    adaptive_scan: bool = False


def shift_wave(x,step):
    if not step:
        return x
    ids = np.clip(np.arange(x.shape[-2])+step,0,x.shape[-2]-1)
    return np.take(x,ids,axis=-2)


def smooth_design(x,f,p,cfg,reliability=None,exclude=False):
    base = Config(harmonics=cfg.harmonics,width=cfg.width,latency=cfg.latency,local=0.,
                  phase=cfg.phase,envelope=cfg.envelope)
    return templates(x,f,p,base,reliability=reliability,exclude_self=exclude)


class DelayBand:
    def fit(self,obs,aligned,reliability,f,phase,cfg,pooled=None,metric_weight=None,posterior=None):
        if pooled is None:
            pooled = smooth_design(aligned,f,phase,cfg,reliability)
        avg = aligned.mean(axis=0)
        mu = (1-cfg.local)*pooled+cfg.local*avg
        # Residuals retain the difference between observations and the aligned estimate.
        residual = aligned-pooled
        q = np.linalg.qr(oscillators(f,phase,Config(harmonics=cfg.harmonics),mu.shape[1]))[0]
        if getattr(cfg,"res_periodic",None) is not None:
            delta=avg-pooled
            qres=q
            if cfg.res_envelope>1:
                qres=np.linalg.qr(oscillators(f,phase,Config(harmonics=cfg.harmonics,
                                   envelope=cfg.res_envelope),mu.shape[1]))[0]
            locked=qres @ (qres.swapaxes(1,2) @ delta)
            nonperiodic=delta-locked
            gain=cfg.res_periodic
            if cfg.res_adapt:
                off=np.mean(nonperiodic**2,axis=(1,2))/(mu.shape[1]-qres.shape[-1])
                on=np.mean(locked**2,axis=(1,2))/qres.shape[-1]
                reliability=np.clip(1-off/np.maximum(on,1e-15),-.3,.9)
                gain=gain+cfg.res_adapt*reliability[:,None,None]
            mu=pooled+gain*locked+cfg.res_aperiodic*nonperiodic
        signal = mu-mu.mean(axis=0)
        projected_signal = q.swapaxes(1,2) @ mu
        projected_noise = q.swapaxes(1,2) @ residual
        if metric_weight is not None:
            sw = np.sqrt(metric_weight)[:,None,None]
            signal,projected_signal = signal*sw,projected_signal*sw
            residual,projected_noise = residual*sw,projected_noise*sw
        between = ccov(signal) + ccov(projected_signal)
        within = (ccov(residual)+cfg.noise_projection*ccov(projected_noise))/len(obs)
        ambiguity=getattr(cfg,"confusion",0.)
        if ambiguity:
            flat=mu.reshape(len(mu),-1)
            flat=flat/np.maximum(np.linalg.norm(flat,axis=1,keepdims=True),1e-10)
            similarity=flat @ flat.T
            np.fill_diagonal(similarity,-100)
            pairs=softmax(similarity/.13,axis=1)
            if metric_weight is not None:
                pairs*=metric_weight[:,None]
            lap=np.diag(pairs.sum(axis=0)+pairs.sum(axis=1))-pairs-pairs.T
            weighted=(lap @ mu.reshape(len(mu),-1)).reshape(mu.shape)
            contrast=mu.reshape(-1,mu.shape[-1]).T @ weighted.reshape(-1,mu.shape[-1])
            between=(1-ambiguity)*between+ambiguity*contrast*(np.trace(between)/max(np.trace(contrast),1e-10))
        variance=getattr(cfg,"uncertainty_cov",0.)
        if variance and posterior is not None:
            probs,lags=posterior
            for j,step in enumerate(lags):
                delta=shift_wave(obs,step)-aligned
                weight=probs[:,:,j]
                if metric_weight is not None:
                    weight=weight*metric_weight[None,:]
                delta=delta*np.sqrt(weight)[:,:,None,None]
                within+=variance*(ccov(delta)+cfg.noise_projection*ccov(q.swapaxes(1,2) @ delta))/len(obs)
        within += max(cfg.ridge*np.trace(within)/len(within),1e-10)*np.eye(len(within))
        _, w = linalg.eigh(between,within)
        self.w = np.ascontiguousarray(w[:,-cfg.rank:])
        self.w /= np.linalg.norm(self.w)
        m = mu @ self.w
        pm = q @ (q.swapaxes(1,2) @ m)
        norm = np.sqrt((m*m).sum(axis=(1,2))+cfg.projected*(pm*pm).sum(axis=(1,2)))
        pattern = (m+cfg.projected*pm)/np.maximum(norm,1e-12)[:,None,None]
        temporal=getattr(cfg,"time_weight",0.)
        if temporal:
            rs=(aligned-pooled) @ self.w
            sig=gaussian_filter1d(((pooled @ self.w)**2).mean(axis=(0,2)),9)
            noise=gaussian_filter1d((rs**2).mean(axis=(0,1,3)),9)
            gain=(sig/np.maximum(noise,1e-12))**temporal
            pattern*=np.clip(gain/np.maximum(gain.mean(),1e-12),.35,2.)[None,:,None]
        self.qflat = q.transpose(1,0,2).reshape(q.shape[1],-1)
        self.k = len(m)
        lags = range(-cfg.jitter,cfg.jitter+1)
        # Shifts act on expected waveforms. Every query uses exactly 125 decision samples.
        self.pattern = np.stack([shift_wave(pattern,j) for j in lags],axis=1)
        self.cfg = cfg
        return self

    def scores(self,raw):
        cfg = self.cfg
        u = patches(raw,cfg.lag) @ self.w
        n,t,r = u.shape
        norm = (u*u).sum(axis=(1,2))[:,None]
        if cfg.projected and cfg.use_projection_norm:
            proj = (u.swapaxes(1,2) @ self.qflat).reshape(n,r,self.k,-1)
            norm = norm+cfg.projected*(proj*proj).sum(axis=(1,3))
        score = u.reshape(n,-1) @ self.pattern.reshape(-1,t*r).T
        return score.reshape(n,self.k,-1)/np.maximum(np.sqrt(norm)[:,:,None],1e-10)


class DelayDecoder:
    def __init__(self,cfg=DelayConfig()):
        self.cfg = cfg

    def calibration(self,x,f,phase,positions=None):
        cfg = self.cfg
        banks = [patches(filtered(x,i),cfg.lag) for i in range(cfg.bands)]
        aligned = list(banks)
        b,k,t,d = banks[0].shape
        position=np.arange(k) if positions is None else np.asarray(positions)
        row = (position//8-2)/4
        if getattr(cfg,"screen",None) is not None:
            row=cfg.screen.axes(position)[0]/2
        scan = cfg.scan_ms
        if cfg.adaptive_scan:
            candidates = np.array([-16,-10,-5,0,5,10,16.])
            score = np.zeros(len(candidates))
            for i in (0,min(2,len(banks)-1)):
                y = banks[i].mean(axis=0)
                for j,ms in enumerate(candidates):
                    ph = phase-2*np.pi*f*row*ms/1000
                    m = smooth_design(banks[i],f,ph,cfg,None,True)
                    residual = y-m
                    cov = ccov(residual)
                    cov += max(np.trace(cov)/len(cov)*.003,1e-8)*np.eye(len(cov))
                    score[j] += np.linalg.slogdet(cov)[1]
            scan = np.dot(softmax(-(score-score.min())*2-.5*((candidates-scan)/12)**2),candidates)
        phase=phase-2*np.pi*f*row*scan/1000
        self.scan_ms=float(scan)
        trust = np.ones(k)
        lags = np.arange(-cfg.train_jitter,cfg.train_jitter+1)
        self.calibration_lags = np.zeros((b,k))
        self.posterior = None
        for _ in range(cfg.train_steps):
            score = np.zeros((b,k,len(lags)))
            for i, (observed, current) in enumerate(zip(banks,aligned)):
                m = smooth_design(current,f,phase,cfg,trust,True)
                # Held-target prediction never uses this target's harmonic coefficients.
                noise = ccov(observed-m)/(b*k*t)
                noise += max(np.trace(noise)/d*.002,1e-8)*np.eye(d)
                value, w = linalg.eigh(ccov(m)/(k*t),noise)
                w = w[:,-4:]
                test = observed @ w
                y = m @ w
                scale = np.maximum(np.sqrt((test**2).sum(axis=(-2,-1))*(y*y).sum(axis=(-2,-1))),1e-8)
                for j,lag in enumerate(lags):
                    score[:,:,j] += (shift_wave(test,lag)*y).sum(axis=(-2,-1))/scale/(i+1)**.5
            weights=softmax(cfg.align_temp*score/sum((i+1)**-.5 for i in range(len(banks)))
                            -.5*(lags/cfg.align_prior)**2,axis=-1)
            self.calibration_lags = weights @ lags.astype(float)
            self.posterior = weights,lags
            aligned = [sum(shift_wave(bank,j)*weights[:,:,i,None,None] for i,j in enumerate(lags)) for bank in banks]
            if cfg.reliability:
                confidence = np.max(score,axis=-1).mean(axis=0)
                trust = np.exp(cfg.reliability*(confidence-np.median(confidence)))
                trust = np.clip(trust,.25,4)
        return banks,aligned,trust,phase

    def fit(self,x,f,phase):
        banks,aligned,trust,phase=self.calibration(x,f,phase)
        self.models = [DelayBand().fit(orig,al,trust,f,phase,self.cfg) for orig,al in zip(banks,aligned)]
        return self

    def evidence(self,x):
        return np.stack([m.scores(filtered(x,i)) for i,m in enumerate(self.models)],axis=-1)

    def combine(self,e):
        cfg=self.cfg
        w = np.arange(1,e.shape[-1]+1)**(-cfg.weight_power)+.25
        votes = e*abs(e)*w
        baseline = votes[:,:,cfg.jitter,:].sum(axis=-1)
        lag = np.arange(-cfg.jitter,cfg.jitter+1)
        prior = cfg.test_prior*(abs(lag)/max(cfg.jitter,1))**2
        common = (votes.sum(axis=-1)-prior).max(axis=-1)
        independent = (votes-prior[None,None,:,None]*w/w.sum()).max(axis=2).sum(axis=-1)
        return (1-cfg.pooling)*baseline + cfg.pooling*(cfg.common_shift*common+(1-cfg.common_shift)*independent)

    def scores(self,x):
        return self.combine(self.evidence(x))

