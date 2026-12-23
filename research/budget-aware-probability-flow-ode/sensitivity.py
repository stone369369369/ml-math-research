"""Exploratory controller sensitivity, not a held-out hyperparameter selection."""
import csv
import numpy as np
from experiment import (OUT, SEEDS, N, TRUE_MEANS, SIGMA0, VT, REF_STEPS,
                        posterior_means, sample_gmm, solve, rms, endpoint_trace_variance)

rows=[]
for seed in SEEDS:
    rng=np.random.default_rng(seed)
    xT=sample_gmm(rng,TRUE_MEANS,SIGMA0**2+VT,N)
    # Match the sequence used in the primary experiment.
    sample_gmm(rng,TRUE_MEANS,SIGMA0**2,N)
    rng.normal(size=(32,2))
    means=posterior_means(rng)
    start=np.broadcast_to(xT,(len(means),N,2)).copy()
    ref,*_=solve(start,means,"RK4-log",4*REF_STEPS)
    vr=endpoint_trace_variance(ref)
    for tol in (.001,.004,.016):
        for weight in (0.,1.,3.,10.):
            x,c,_,_=solve(start,means,"Adaptive-error+uncertainty",32,tolerance=tol,uncertainty_weight=weight)
            rows.append(dict(seed=seed,tolerance=tol,weight=weight,budget=c,
                         endpoint_rmse=rms(x-ref),variance_relative_rmse=rms(endpoint_trace_variance(x)-vr)/rms(vr)))
with (OUT/"sensitivity.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for tol in (.001,.004,.016):
    for weight in (0.,1.,3.,10.):
        group=[r for r in rows if r["tolerance"]==tol and r["weight"]==weight]
        print(tol,weight,*[f"{np.mean([r[k] for r in group]):.6f}" for k in ("endpoint_rmse","variance_relative_rmse")])
