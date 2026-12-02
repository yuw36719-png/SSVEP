"""Classical branches from the study’s matched OS implementation (locked L23)."""
import numpy as np
from scipy import linalg, signal

DEV = [1, 7, 12, 18, 23, 29, 34]
WEIGHTS = np.arange(1, 6)**-1.25 + .25


def set_inputs(reader, first_filter):
    global data, broad_section
    data = reader
    broad_section = first_filter


def folds(ds):
    if ds == "beta":
        return [list(range(j+1, 71, 5)) for j in range(5)]
    others = [i for i in range(1, 36) if i not in DEV]
    return [DEV] + [others[j::4] for j in range(4)]


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def whiten(x):
    return unit(x-x.mean(-1, keepdims=True))


def rereference(x):
    for j in range(x.shape[-1]):
        x[..., j] -= x[..., np.arange(3) != j].mean(-1)
    return x


def subbands(x, upper):
    b, a = signal.butter(4, [7,upper], fs=250, btype="bandpass")
    broad = signal.filtfilt(b, a, x, axis=-2)
    for k in range(1, 6):
        b, a = signal.cheby1(4, 1, [8*k,90], fs=250, btype="bandpass")
        yield signal.filtfilt(b, a, broad, axis=-2)


def refsignals(f, p):
    from calculate_template import ck_signal_nh
    return np.stack([ck_signal_nh(hz,250,phase,125,5).T for hz,phase in zip(f,p)])


def source_library(ds, donors):
    from fun_stcca import canoncorr_2
    source = []
    for i in donors:
        x, f, p = data(ds, i)
        ref = refsignals(f, p)
        per_band = []
        for band in subbands(rereference(x.copy()).mean(0), 100):
            w, _, _ = canoncorr_2(band.reshape(-1,3), ref.reshape(-1,10), True)
            per_band.append(band @ w[:,0])
        source.append(per_band)
    out = []
    for band in np.swapaxes(source, 0, 1):
        design = band.reshape(len(donors), -1).T
        out.append((band, np.linalg.pinv(design.T@design) @ design.T))
    return out


def stcca(x, ref, sources):
    from fun_stcca import canoncorr_2
    block_count = len(x)
    scores = np.zeros((block_count,block_count-1,40,40))
    error = 0.
    for k, band in enumerate(subbands(rereference(x.copy()), 70)):
        source, inverse = sources[k]
        for c in range(block_count):
            support = band[c]
            wx, wy, _ = canoncorr_2(support.reshape(-1,3), ref.reshape(-1,10), True)
            weight = inverse @ (support@wx[:,0]).ravel()
            weight /= max(np.abs(weight).sum(), 1e-12)
            temp = np.einsum("i,ikt->kt",weight,source,optimize=True)
            sine = ref@wy[:,0]
            q = band[np.arange(block_count)!=c].reshape(-1,125,3) @ wx[:,0]
            qn = whiten(q)
            r1, r2 = qn@whiten(sine).T, qn@whiten(temp).T
            error = max(error, abs(r1[0,0]-np.corrcoef(q[0], sine[0])[0,1]),
                        abs(r2[0,0]-np.corrcoef(q[0],temp[0])[0,1]))
            scores[c] += WEIGHTS[k]*(r1*abs(r1)+r2*abs(r2)).reshape(-1,40,40)
    if error > 1e-8:
        raise ArithmeticError(("stCCA", error))
    return scores.astype("f4"), error


def trca(est, x):
    spatial = est.Us_[:, :, 0]
    q = spatial @ (x-x.mean(-1,keepdims=True))
    targets = spatial @ est.templates_
    return whiten(q.reshape(len(q),-1)) @ whiten(targets.reshape(40,-1)).T


def dense_ensemble_kernel(x):
    # Same (PZ)'(PZ), Z'Z generalized eigenproblem as FBTDCA._trca_kernel,
    # where P consists of an M-by-M grid of identity matrices.
    totals = x.sum(axis=0)
    a = len(x)*(totals@totals.T)
    b = np.sum(x@x.transpose(0,2,1), axis=0)
    values, vecs = linalg.eigh(a,b)
    return vecs[:,np.argsort(values)[::-1]]


def tdca(est, x, bases):
    x = x-x.mean(axis=-1,keepdims=True)
    n, channels, samples = x.shape
    aug = np.zeros((n,channels*(1+est.padding_len),samples))
    for lag in range(est.padding_len+1):
        aug[:,lag*channels:(lag+1)*channels,:samples-lag] = x[:,:,lag:]
    w = est.W_[:,:est.n_components].T
    u = w@aug
    mean = w@est.M_
    d = u.shape[1]
    total = 2*samples
    target = whiten(est.templates_[:,:d].reshape(40,-1)).reshape(40,d,total)
    # P = Q Q'. Score the original flattened Pearson correlation using
    # projection coordinates, without constructing the Q*D*250 vectors per class.
    first = u.reshape(n,-1)
    ux = np.sum(u*u, axis=(1,2))
    us = u.sum(-1)
    first_m = first @ mean[:,:samples].ravel()
    first_t = first @ target[:,:,:samples].reshape(40,-1).T
    mt = target.reshape(40,-1) @ mean.ravel()
    mean_sq = np.sum(mean*mean) - mean.sum()**2/(d*total)
    out = np.empty((n,40))
    for k, basis in enumerate(bases):
        h = u@basis
        s = (us + h@basis.sum(0))/total
        flat = h.reshape(n,-1)
        norm = ux + np.sum(h*h, axis=(1,2)) - total*np.sum(s*s, axis=-1)
        cross = first_m + flat @ (mean[:,samples:]@basis).ravel() - s@mean.sum(-1)
        num = first_t[:,k] + flat@(target[k,:,samples:]@basis).ravel() - s@target[k].sum(-1) - mt[k]
        out[:,k] = num/np.maximum(np.sqrt(np.maximum(norm-2*cross+mean_sq, 0)), 1e-12)
    return out


def broad(x):
    b, a, zi = broad_section
    pad = 3*(max(len(b),len(a))-1)
    ext = np.concatenate((2*x[...,:1]-x[...,pad:0:-1],x,2*x[...,-1:]-x[...,-2:-pad-2:-1]), axis=-1)
    forward = signal.lfilter(b,a,ext,axis=-1,zi=zi*ext[...,:1])[0][...,::-1]
    back = signal.lfilter(b,a,forward,axis=-1,zi=zi*forward[...,:1])[0][...,::-1]
    return back[...,pad:-pad]


def same_branches(x, f, p, who):
    import FBTDCA as up
    from SAME import SAME, generate_filterbank
    np.random.seed(6331+who)
    x = x.transpose(0,1,3,2)
    short = broad(x)
    long = broad(np.pad(x,((0,0),(0,0),(0,0),(0,25)), mode="edge"))
    filters = generate_filterbank([(k,90) for k in (5,14,22,30,38)],
                [(k,92) for k in (3,12,20,28,36)],srate=250,order=15,rp=.5)
    qbands = [signal.sosfiltfilt(section, short, axis=-1) for section in filters]
    refs = up.generate_cca_references(f,srate=250,T=.5,phases=p,n_harmonics=5)
    bases = [linalg.qr(v.T, mode="economic")[0] for v in refs]
    names = ("trca","tdca")
    scores = {name: [] for name in names}
    errors = []
    labels = np.arange(40)
    for c in range(len(x)):
        idx = np.arange(len(x))!=c
        for key,cal in zip(names,(short[c],long[c])):
            aug = SAME(fs=250,Nh=5,flist=f,n_Aug=3)
            aug.fit(cal,labels)
            synthetic, y = aug.augment()
            train, target = np.concatenate((cal,synthetic)), np.concatenate((labels,y))
            if key=="trca":
                model = up.FBTRCA(filters,n_components=1,ensemble=True,filterweights=WEIGHTS,n_jobs=1)
                original = up._trca_kernel
                try:
                    up._trca_kernel = dense_ensemble_kernel
                    model.fit(train,target)
                finally:
                    up._trca_kernel = original
            else:
                model = up.FBTDCA(filters,padding_len=5,n_components=8,filterweights=WEIGHTS,n_jobs=1)
                model.fit(train,target,Yf=refs)
            branch = sum(weight*(trca(est, q[idx].reshape(-1,3,125)) if key=="trca" else
                            tdca(est, q[idx].reshape(-1,3,125),bases))
                         for est,q,weight in zip(model.estimators_,qbands,WEIGHTS))
            if c==0:
                control = model.predict(short[idx].reshape(-1,3,125)[:1].copy())[1]
                error = np.max(abs(branch[0]-control[0]))
                if error > 2e-7 or branch[0].argmax()!=control[0].argmax():
                    raise ArithmeticError((who,key,error))
                errors.append(error)
            scores[key].append(branch.reshape(len(x)-1,40,40).astype("f4"))
    return np.stack(scores["trca"]),np.stack(scores["tdca"]),errors
