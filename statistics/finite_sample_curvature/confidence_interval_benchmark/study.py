"""Bernoulli confidence-interval benchmark; run as python study.py."""
from pathlib import Path
import csv
import numpy as np
from scipy.stats import binom, norm
from scipy.special import expit, logit

N = (10, 30, 100, 500, 1000)
P = (.01, .05, .1, .5, .9, .99)
R, B, SEED = 10_000, 1000, 20261204
Z = norm.ppf(.975)


def intervals(n):
    k = np.arange(n + 1)
    q = k / n
    se = np.sqrt(q * (1-q) / n)
    wald = np.clip(np.array([q-Z*se, q+Z*se]), 0, 1)
    center = (q + Z**2/(2*n))/(1+Z**2/n)
    half = Z*np.sqrt(q*(1-q)/n + Z**2/(4*n*n))/(1+Z**2/n)
    wilson = np.clip(np.array([center-half, center+half]), 0, 1)
    wilson[0, 0], wilson[1, -1] = 0, 1
    bootstrap = np.array([binom.ppf(a, n, q)/n for a in (.025, .975)])
    # Inverse observed Hessian on interior; explicit degenerate limit at endpoints.
    h = np.empty_like(q); h[1:-1] = k[1:-1]/q[1:-1]**2 + (n-k[1:-1])/(1-q[1:-1])**2
    h[[0,-1]] = np.inf
    hs = 1/np.sqrt(h)
    hessian = np.clip(np.array([q-Z*hs,q+Z*hs]),0,1)
    # Exploratory logit Hessian: no finite MLE at the boundary. Report separately.
    logit_ci = np.stack([q.copy(), q.copy()])
    eta = logit(q[1:-1]); es = 1/np.sqrt(n*q[1:-1]*(1-q[1:-1]))
    logit_ci[:,1:-1] = expit(np.array([eta-Z*es, eta+Z*es]))
    return dict(wald=wald, wilson=wilson, bootstrap_exact=bootstrap, hessian=hessian, logit_hessian=logit_ci)


def metrics(lo, hi, p, weights):
    hits = (lo-1e-12 <= p) & (p <= hi+1e-12)
    return float(weights @ hits), float(weights @ (hi-lo))


def run():
    rng = np.random.default_rng(SEED)
    rows = []
    for n in N:
        ci = intervals(n)
        np.testing.assert_allclose(ci['wald'], ci['hessian'], atol=1e-14)
        for p in P:
            draws = rng.binomial(n,p,R)
            weights = np.bincount(draws,minlength=n+1)/R
            pmf = binom.pmf(np.arange(n+1),n,p)
            boundary = (1-p)**n+p**n
            for name,(lo,hi) in ci.items():
                c,w = metrics(lo,hi,p,weights); ec,ew = metrics(lo,hi,p,pmf)
                rows.append([n,p,name,c,w,ec,ew,np.sqrt(c*(1-c)/R),boundary])
            # Nonparametric resampling of binary observations is exactly Binomial(n,k/n).
            # Independent inner bootstrap for every outer trial, in bounded-memory batches.
            hits, widths = [], []
            for batch in np.array_split(draws,20):
                samples = rng.binomial(n,batch[:,None]/n,size=(len(batch),B))/n
                lo,hi = np.quantile(samples,[.025,.975],axis=1,method='inverted_cdf')
                hits.extend((lo-1e-12<=p)&(p<=hi+1e-12)); widths.extend(hi-lo)
            c,w = np.mean(hits),np.mean(widths)
            rows.append([n,p,'bootstrap_B1000',c,w,'','',np.sqrt(c*(1-c)/R),boundary])
    path = Path(__file__).with_name('results.csv')
    with path.open('w',newline='') as f:
        writer = csv.writer(f); writer.writerow(['n','p','method','coverage','width','exact_coverage','exact_width','mc_se','boundary_probability']); writer.writerows(rows)
    print(f'Completed {len(N)*len(P)*R:,} outer trials; {len(rows)} method-scenario rows.')


if __name__ == '__main__':
    run()
