"""Calibrate a donor-trained neural population response by a differentiable short FIR map."""
import torch
from torch import nn
from population_model import PersonalHarmonics, dot


class CalibratedPopulation(PersonalHarmonics):
    def __init__(self,ch,f,p,row,d=18):
        super().__init__(ch,f,p,row,d)
        self.project=nn.Parameter(torch.empty(6,d))
        nn.init.orthogonal_(self.project)
        self.ridge=nn.Parameter(torch.tensor(-.5))
        self.blend=nn.Parameter(torch.tensor(0.))
        self.weights=nn.Parameter(torch.tensor([.4,-.2,-.7,-.7,.8]))

    def adapted(self,cal,population,smooth):
        # Convolve population spatial modes at three relative neural delays.
        # Each response is identified without using its own noisy training waveform.
        modes=self.project@population
        t=torch.arange(modes.shape[-1],device=cal.device)
        basis=torch.cat([modes.index_select(-1,(t+lag).clamp(0,len(t)-1)) for lag in (-3,0,3)],dim=1)
        bt=basis.transpose(-1,-2)
        gram=basis@bt
        rhs=(cal-population.unsqueeze(0))@bt
        k=cal.shape[1]
        uniform=(1-torch.eye(k,device=cal.device))/(k-1)
        weights=.45*smooth+.55*uniform
        gram=torch.einsum("ij,jmn->imn",weights,gram)
        rhs=torch.einsum("ij,bjcd->bicd",weights,rhs)
        scale=gram.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-6)
        lam=.08+1.4*torch.sigmoid(self.ridge)
        eye=torch.eye(gram.shape[-1],device=cal.device)
        inverse=torch.linalg.inv(gram+lam*scale[:,None,None]*eye)
        delta=(rhs@inverse)@basis
        return population.unsqueeze(0)+delta

    def templates(self,cal):
        coeff=cal@self.dec
        sigma=.4+2.4*self.width.sigmoid()
        smooth=(-self.dist/(2*sigma.square())).masked_fill(torch.eye(40,device=cal.device,dtype=torch.bool),-1e4).softmax(-1)
        avg=torch.einsum("ij,bjdh->bidh",smooth,coeff)
        own=self.own.sigmoid()
        predicted=((1-own)*avg+own*coeff)@self.wave
        pop_h=self.population_harmonics@self.wave
        alpha=self.blend.sigmoid()
        registered=self.adapted(cal,alpha*self.population+(1-alpha)*pop_h,smooth)
        return predicted,pop_h,registered

    def scores(self,support,query):
        cal=self.encode(support);q=self.encode(query)
        predicted,pop_h,registered=self.templates(cal)
        components=(dot(q,predicted),dot(q,cal),dot(q,self.population.unsqueeze(0)),
                    dot(q,pop_h.unsqueeze(0)),dot(q,registered))
        return (torch.stack(components,-1)@self.weights.softmax(0))*self.logit_scale.exp().clamp(4,90)
