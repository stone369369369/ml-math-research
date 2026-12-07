from scipy.stats import norm
import numpy as np

def wald_ci(k, n, alpha=.05):
    if not (0 <= k <= n and n > 0 and 0 < alpha < 1):
        raise ValueError("Invalid binomial count or alpha")
    p = k/n
    d = norm.ppf(1-alpha/2)*np.sqrt(p*(1-p)/n)
    return p-d, p+d
