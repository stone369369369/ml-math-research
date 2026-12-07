import numpy as np
from scipy.stats import norm

def covariance(H):
    if np.linalg.eigvalsh(H).min() <= 1e-10:
        raise np.linalg.LinAlgError("Weak or singular curvature")
    return np.linalg.solve(H, np.eye(H.shape[0]))

def intervals(theta, V, alpha=.05):
    d = norm.ppf(1-alpha/2)*np.sqrt(np.diag(V))
    return theta-d, theta+d

def spectrum(H):
    return np.linalg.eigvalsh(H)
