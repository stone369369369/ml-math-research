import numpy as np
from scipy.stats import binom
from .intervals import intervals

def evaluate(n,p,counts):
    k=np.arange(n+1)
    mass=binom.pmf(k,n,p)
    for name,(l,u) in intervals(k,n).items():
        hit=(l<=p)&(p<=u)
        mc=hit[counts].mean()
        yield name,mass@hit,mc,np.sqrt(mc*(1-mc)/len(counts)),mass@(u-l)
