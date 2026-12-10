from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import argparse,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
LOOKS=[40,80,120,180,260]
def read(directory,s):
    from scipy.io import loadmat
    try:
        import h5py
    except ModuleNotFoundError:
        # CUDA environments often have torch but no HDF5 reader. Use the bundled reader.
        import subprocess,tempfile,sys
        python=ROOT/'runtime'/'python.exe'
        if not python.exists() or python.resolve()==Path(sys.executable).resolve():raise
        with tempfile.TemporaryDirectory(prefix='Wang579-') as tmp:
            p=Path(tmp)/'input.npy'
            code='from raw_eeg import read;import sys,numpy as np;from pathlib import Path;np.save(sys.argv[3],read(Path(sys.argv[1]),int(sys.argv[2])))'
            subprocess.run([str(python),'-B','-c',code,str(directory.resolve()),str(s),str(p)],cwd=ROOT,check=True)
            return np.load(p,allow_pickle=False)
    name=f'S{s}.mat';path=directory/name
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==json.loads((ROOT/'reference/mat_sha256.json').read_text())[name]
    if h5py.is_hdf5(path):
        with h5py.File(path) as f:x=f['data250Hz'][()].transpose(0,1,3,2)
    else:x=loadmat(path,variable_names=['data250Hz'])['data250Hz'].transpose(3,2,0,1)
    assert x.shape==(18,200,66,185) and np.isfinite(x).all()
    return np.ascontiguousarray(x,dtype='f')

def rebuild(sid,mat,source,device):
    a=read(mat,sid)
    if device=='cuda':
        import cuda_fit as gpu
        eeg=gpu.cuda(a)
    else:import cpu_fit
    folder=source/f'S{sid:02d}';folder.mkdir(parents=True,exist_ok=True)
    for ms in range(20,501,20):
        path=folder/f'{ms}.npz'
        if path.exists():continue
        if device=='cuda':
            go,gi=gpu.window(eeg,ms)
            loc=gpu.model(eeg,ms)
            extra={'dist':gpu.build(eeg,ms)} if ms in LOOKS else {}
            lo,li=loc[:18],loc[18:]
            weights=gpu.W
        else:
            go,gi,lo,li,extra=cpu_fit.window(a,ms)
            weights=cpu_fit.W
        tmp=path.with_suffix('.part.npz')
        np.savez(tmp,sid=sid,ms=ms,weights=weights,global_outer=go,global_inner=gi,local_outer=lo,local_inner=li,**extra)
        tmp.replace(path)
    print(f'EEG S{sid:02d} complete',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mat',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--ids',type=int,nargs='+',default=range(1,16))
    a=p.parse_args()
    for s in a.ids:rebuild(s,a.mat,a.out,a.device)

