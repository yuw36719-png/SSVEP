"""Study data adapter. A participant is read from the original MAT or a hash-equivalent study crop."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from data import CHANNELS, DEV, CONFIRM, subject
from screen_layout import Screen

HERE=Path(__file__).resolve().parent

ROOT=HERE.parent

NAMES=["POZ","PO6","OZ"]


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array,dtype="<f8").tobytes()).hexdigest()


@lru_cache(maxsize=2)
def load_subject(ds,who):
    if ds not in ("wang","beta") or not 1<=who<=(35 if ds=="wang" else 70):
        raise ValueError("invalid corpus or participant ID")
    root=Path(os.environ["SSVEP_DATA"])/ds
    if ds=="wang":
        x,f,p=subject(root,who)
    else:
        compact=root/f"S{who:02d}_beta.npz"
        if (root/f"S{who}.mat").is_file():
            d=loadmat(root/f"S{who}.mat",simplify_cells=True,variable_names=["data"])["data"]
            info=d["suppl_info"]
            channels=[str(row[-1]).upper() for row in np.asarray(info["chan"])]
            raw=d["EEG"]
            if len(set(channels))!=64 or raw.shape not in ((64,750,4,40),(64,1000,4,40)):
                raise ValueError("invalid BETA MAT")
            x=raw[[channels.index(c) for c in CHANNELS],125:282].transpose(2,3,1,0)
            f,p=[np.asarray(info[k],float).ravel() for k in ("freqs","phases")]
        else:
            with np.load(compact,allow_pickle=False) as z:
                if z["channels"].tolist()!=CHANNELS:raise ValueError("BETA channel order")
                x,f,p=z["x"][:,:,:157],z["freq"],z["phase"]
    window=np.take(x[:,:,-125:],[CHANNELS.index(k) for k in NAMES],axis=-1)
    expected=json.loads((ROOT/"inputs.json").read_text())[f"{ds}_S{who:02d}"]
    if [sha(a) for a in (window,f,p)]!=[expected[k] for k in ("window_sha256","freq_sha256","phase_sha256")]:
        raise ValueError(f"{ds} S{who}: recording, stimulus table or release differs from archived data")
    return x,f,p


def inputs(ds,who,channels,montage=None):
    names=NAMES if montage is None and channels==3 else montage
    if names!=NAMES:raise ValueError("review implementation expects POz, PO6, Oz")
    x,f,p=load_subject(ds,who)
    x=np.take(x,[CHANNELS.index(c) for c in names],axis=-1)
    padded=x if ds=="wang" else np.pad(x,((0,0),(0,0),(3,0),(0,0)),mode="edge")
    return x,padded,f,p,None if ds=="wang" else Screen(f)
