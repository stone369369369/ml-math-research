from scipy.stats import norm
import numpy as np

def wilson_ci(k, n, alpha=.05):
    if not (0 <= k <= n and n > 0 and 0 < alpha < 1):
        raise ValueError("Invalid binomial count or alpha")
    p = k/n
    z = norm.ppf(1-alpha/2)
    a = 1+z*z/n
    c = (p+z*z/(2*n))/a
    d = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/a
    return max(0., c-d), min(1., c+d)
