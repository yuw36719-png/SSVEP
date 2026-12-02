"""Fit both branches from exactly one block of 40 labeled personal calibration trials."""
from dataclasses import dataclass
import numpy as np
from delay import DelayDecoder
from reference import author_function
from simulation import SimulationConfig
from transport_reference import compact_base, add_subband


@dataclass(frozen=True)
class Config(SimulationConfig):
    screen:object=None


def train_reference(native,x,f,p,dataset,config,source,seed,aux_settings=None):
    from scipy.signal import sosfiltfilt
    kind="Benchmark" if dataset=="wang" else "BETA"
    _,tb=author_function(source,kind)
    latency=.14 if dataset=="wang" else .13
    delay=int(latency*250)
    lag,nearby,rank=aux_settings or ((5,14,8) if dataset=="wang" else (3,10,9))
    sorted_ids=np.argsort(f);hz=f[sorted_ids]
    pr=DelayDecoder(config);pr.calibration(x[None],f,p)
    row=(np.arange(40)//8-2)/4 if dataset=="wang" else config.screen.row/2
    phase=(p/np.pi-2*f*row*pr.scan_ms/1000)[sorted_ids]
    projection=tb.get_P(f_list=hz,Nh=5,sTime=.5,sfreq=250)
    n=native.shape[1]
    params=compact_base(source,n,kind,f,lag,projection)
    end=.5+latency+.5+lag/250;length=int(np.ceil(end*250)+1)-125
    pre=(tb.PreProcessing if dataset=="wang" else tb.PreProcessing_BETA)(".",.5,end,fs_down=250)
    padded=np.pad(native,((0,0),(0,length-n),(0,0)),mode="edge")
    if seed is not None:
        np.random.seed(seed)
    for b,lo in enumerate((5,14,22,30,38)):
        sos=pre._get_iir_sos_band([lo,90],[lo-2,92])
        bank=sosfiltfilt(sos,padded,axis=1)[sorted_ids,delay:delay+125+lag]
        trial=bank.transpose(2,1,0)
        synthetic=[]
        for key,freq in enumerate(hz):
            first=min(5,max(1,int(np.ceil(8*(b+1)/freq))))
            synthetic.append(tb.get_augment_fb_noiseAfter_ms(fs=250,f_list=hz,phi_list=phase,Nh_start=first,Nh_end=5,
                             ntrail_noise=3,mean_temp_all=trial,iEvent=key,nTemplates=nearby))
        train=np.concatenate((trial[:,:,:,None],np.stack(synthetic,axis=2)),axis=3)
        w,mu=tb.TDCA_train(train,P=projection,l=lag,Nk=rank)
        add_subband(params,b,w,mu,projection)
    return params
