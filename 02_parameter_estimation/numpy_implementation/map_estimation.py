import numpy as np
from .bernoulli_mle import binary_data

def beta_map(x, alpha=2., beta=2.):
    x = binary_data(x)
    if not np.isfinite([alpha, beta]).all() or min(alpha,beta)<1:
        raise ValueError("This implementation requires alpha,beta >= 1")
    return float((x.sum()+alpha-1)/(x.size+alpha+beta-2))

def shrinkage(k, n, center, strength):
    if n <= 0 or not 0 <= center <= 1 or not np.isfinite(strength) or strength < 0:
        raise ValueError("Invalid shrinkage parameters")
    k = np.asarray(k)
    if not np.isfinite(k).all() or np.any((k<0)|(k>n)):
        raise ValueError("Invalid success counts")
    return (k+strength*center)/(n+strength)
