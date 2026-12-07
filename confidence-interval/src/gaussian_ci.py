import numpy as np
from scipy.stats import norm, t

def gaussian_ci(x, sigma=None, alpha=.05):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not 0 < alpha < 1:
        raise ValueError("Need a one-dimensional sample, n >= 2 and valid alpha")
    if sigma is not None and sigma <= 0:
        raise ValueError("sigma must be positive")
    q = t.ppf(1-alpha/2, len(x)-1) if sigma is None else norm.ppf(1-alpha/2)
    se = (x.std(ddof=1) if sigma is None else sigma)/np.sqrt(len(x))
    return x.mean()-q*se, x.mean()+q*se
