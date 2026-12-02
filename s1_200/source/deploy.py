"""Original shifted_queries scorer primitive from deploy.py."""
import numpy as np


def shifted_queries(x,limit):
    n,t,r=x.shape
    out=np.zeros((n,2*limit+1,t,r),dtype=x.dtype)
    for i,j in enumerate(range(-limit,limit+1)):
        if j==0:
            out[:,i]=x
        elif j>0:
            out[:,i,j:]=x[:,:-j]
            out[:,i,-1]+=x[:,-j:].sum(axis=1)
        else:
            out[:,i,:j]=x[:,-j:]
            out[:,i,0]+=x[:,:-j].sum(axis=1)
    return out.reshape(n*(2*limit+1),-1)
