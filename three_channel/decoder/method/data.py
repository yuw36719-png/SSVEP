"""Official Wang2016 layout. All signal models receive only the declared crop."""
from pathlib import Path
import numpy as np
from scipy.io import loadmat

CHANNELS = "POZ PZ PO3 PO5 PO4 PO6 O1 OZ O2".split()

DEV = (1, 7, 12, 18, 23, 29, 34)

CONFIRM = tuple(i for i in range(1, 36) if i not in DEV)


def subject(root, number):
    root = Path(root)
    compact = root / f"S{number:02d}_crop.npz"
    if compact.exists() and not (root / f"S{number}.mat").is_file():
        with np.load(compact,allow_pickle=False) as saved:
            if saved["channels"].tolist()!=CHANNELS or saved["bounds"].tolist()!=[125,285]:
                raise ValueError("incompatible crop format")
            x, f, p = (saved[name] for name in ("x","freq","phase"))
            if x.shape!=(6,40,160,9) or f.shape!=(40,) or p.shape!=(40,) or not np.isfinite(x).all():
                raise ValueError("invalid compact input")
            return x,f,p
    rows = [r.split() for r in (root / "64-channels.loc").read_text().splitlines() if r.strip()]
    names = {r[-1].upper(): int(r[0])-1 for r in rows}
    raw = loadmat(root / f"S{number}.mat", variable_names=["data"])["data"]
    if raw.shape != (64, 1500, 40, 6) or len(names) != 64:
        raise ValueError((raw.shape, len(names)))
    # 125:285 is 160 samples from stimulus onset (exclusive upper bound).
    x = raw[[names[n] for n in CHANNELS], 125:285].transpose(3, 2, 1, 0).copy()
    ref = loadmat(root / "Freq_Phase.mat")
    f, p = (np.asarray(ref[k]).ravel() for k in ("freqs", "phases"))
    if x.shape != (6, 40, 160, 9) or not np.isfinite(x).all() or len(set(f)) != 40:
        raise ValueError("invalid trials or stimulus table")
    return x, f, p
