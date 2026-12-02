"""Replay a complete enrolled SSVEP system on one raw 125-sample EEG observation."""
import numpy as np
import torch
from complementary import standard


class StrictPredictor:

    @torch.inference_mode()
    def personal_branch(self,raw):
        x=np.asarray(raw)
        if x.shape!=(125,self.channels) or not np.isfinite(x).all():
            raise ValueError(f"expected a finite 125 by {self.channels} EEG trial")
        signal=self.cov_filter@x
        signal-=signal.mean(0,keepdims=True)
        cov=signal.T@signal
        cov=.95*cov/max(cov.trace()/self.channels,1e-20)+.05*self.eye
        white=self.inv@cov@self.inv
        eig,vec=np.linalg.eigh((white+white.T)/2)
        mapping=self.inv@(vec*np.clip(eig,.12,8)**(-.85/2))@vec.T@self.root
        padded=np.pad(x,((35,0),(0,0)),mode="edge")
        native=padded[-self.meta["padded_reference_samples"]:]
        cnn=standard(self.personal.scores(padded@mapping)[0])
        return native,cnn
