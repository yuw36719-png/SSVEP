"""Screen positions for the published BETA QWERT speller, transcribed from Liu et al. Fig. 1."""
import numpy as np


class Screen:
    def __init__(self,frequencies):
        figure=[
            ([14,14.2,14.4,14.6,14.8,15,15.2,15.4,15.6,13.8,8.4],np.arange(11)),
            ([11.8,13,9.4,12,12.4,13.4,12.6,10.2,11.4,11.6],np.arange(10)+.5),
            ([8.6,12.2,9.2,9.6,9.8,10,10.4,10.6,10.8],np.arange(9)+1.),
            ([13.6,13.2,9,12.8,8.8,11.2,11,8],np.arange(8)+1.5),
            ([15.8,8.2],[4.5,8.])]
        mapping={round(float(f),1):(r,float(c)) for r,(freq,coords) in enumerate(figure) for f,c in zip(freq,coords)}
        rc=np.array([mapping[round(float(f),1)] for f in frequencies])
        if len(frequencies)!=40 or len(np.unique(rc,axis=0))!=40:
            raise ValueError("expected the 40 distinct BETA targets")
        self.row=(rc[:,0]-2)/2
        self.col=(rc[:,1]-5)/5
        self.arms=[]
        for dr,dc in ((-1,0),(1,0),(0,-1),(0,1)):
            dst=np.zeros(40,int)
            valid=np.zeros(40,bool)
            for i,(r,c) in enumerate(rc):
                if dr:
                    candidates=np.flatnonzero(rc[:,0]==r+dr)
                else:
                    candidates=np.flatnonzero((rc[:,0]==r)&((rc[:,1]-c)*dc>0))
                if not len(candidates):
                    continue
                gap=abs(rc[candidates,1]-c)
                # The space bar spans almost six key widths. Count edge distance
                # for visibility; prefer the nearest centre, then the left key.
                halfwidth=np.where(np.isclose(frequencies[candidates],15.8),2.9,.41)
                own=2.9 if np.isclose(frequencies[i],15.8) else .41
                edge=np.maximum(0,gap-halfwidth-own)
                best=np.lexsort((rc[candidates,1],gap,edge))[0]
                if edge[best]<=.7:
                    dst[i],valid[i]=candidates[best],True
            self.arms.append((dst,valid))

    def axes(self,position):
        if isinstance(position,np.ndarray):
            return self.row[position],self.col[position]
        import torch
        return tuple(torch.as_tensor(v,device=position.device,dtype=torch.float32)[position] for v in (self.row,self.col))
