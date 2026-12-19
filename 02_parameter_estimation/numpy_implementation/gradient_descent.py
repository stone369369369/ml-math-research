import numpy as np
from .bernoulli_mle import binary_data

def fit(x, lr=.1, steps=1000):
    x = binary_data(x)
    z = 0.
    history = []
    for _ in range(steps):
        p = np.exp(-np.logaddexp(0., -z))
        history.append(float(np.logaddexp(0., z)-x.mean()*z))
        z -= lr*(p-x.mean())
    return float(np.exp(-np.logaddexp(0., -z))), history
