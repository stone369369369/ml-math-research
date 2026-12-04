import numpy as np

def binary_data(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not x.size or not np.isin(x, [0, 1]).all():
        raise ValueError("Expected a nonempty binary vector")
    return x

def bernoulli_mle(x):
    return float(binary_data(x).mean())
