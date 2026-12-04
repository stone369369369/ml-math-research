import numpy as np

def gaussian_mle(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a finite nonempty vector")
    mu = x.mean()
    v = np.mean((x - mu)**2)
    if v == 0:
        raise ValueError("No positive-variance interior MLE")
    return float(mu), float(v)

def gaussian_mom(x):
    return gaussian_mle(x)

def unbiased_variance(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError("Need at least two finite observations")
    return float(np.sum((x - x.mean())**2)/(x.size-1))
