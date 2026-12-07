"""Exact coverage and reproducible inverse-CDF Monte Carlo (matches archived design)."""
import math
import csv
import sys
import bisect
import numpy as np

Z = 1.959963984540054
NS = [10,20,50,100,200,500,1000]
PS = [.02,.1,.5]
R = 20000

def uniforms(seed=20261207):
    while True:
        seed = (1664525*seed+1013904223) % 2**32
        yield (seed+.5)/2**32

def intervals(n, method):
    q = np.arange(n+1)/n
    if method == "Wald":
        center, half = q, Z*np.sqrt(q*(1-q)/n)
    elif method == "Wilson":
        d = 1+Z**2/n
        center = (q+Z**2/(2*n))/d
        half = Z*np.sqrt(q*(1-q)/n+Z**2/(4*n*n))/d
    else:
        raise ValueError(method)
    return np.maximum(0,center-half), np.minimum(1,center+half)

def binomial_probs(n,p):
    k=np.arange(n+1)
    logcomb=np.array([math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1) for i in range(n+1)])
    mass=np.exp(logcomb+k*np.log(p)+(n-k)*np.log1p(-p))
    return mass/mass.sum()

def main():
    writer=csv.writer(sys.stdout)
    writer.writerow("n,p,method,exact_coverage,mc_coverage,mc_se,expected_width,fisher_information,crlb".split(","))
    rng=uniforms()
    for n in NS:
        for p in PS:
            mass=binomial_probs(n,p)
            cdf=np.cumsum(mass).tolist()
            cdf[-1]=1.
            draws=np.array([bisect.bisect_left(cdf,next(rng)) for _ in range(R)])
            for method in ["Wald","Wilson"]:
                lo,hi=intervals(n,method)
                covered=(lo<=p)&(p<=hi)
                mc=covered[draws].mean()
                writer.writerow([n,p,method,mass@covered,mc,np.sqrt(mc*(1-mc)/R),mass@(hi-lo),n/(p*(1-p)),p*(1-p)/n])

if __name__=="__main__":
    main()
