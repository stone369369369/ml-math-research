import numpy as np
from .map_estimation import shrinkage

def select_strength(k, n, validation_k, validation_n, center, grid=(0,1,2,5,10,20,50,100)):
    """Select by independent validation Brier score; vectorized over trials."""
    grid = np.asarray(grid, dtype=float)
    k = np.atleast_1d(k)
    q = (k[:,None]+grid[None,:]*center)/(n+grid[None,:])
    y = np.atleast_1d(validation_k)[:,None]/validation_n
    risk = y*(1-q)**2+(1-y)*q**2
    idx = np.argmin(risk, axis=1)
    return q[np.arange(k.size),idx], grid[idx]

def oracle_strength(p, center):
    return np.inf if p == center else p*(1-p)/(p-center)**2

def fixed_risk(p, n, center, strength):
    bias = strength*(center-p)/(n+strength)
    variance = n*p*(1-p)/(n+strength)**2
    return bias, variance, bias**2+variance
