import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

def derivatives(X, y, theta):
    z = X @ theta
    p = expit(z)
    loss = np.sum(np.logaddexp(0, z)-y*z)
    g = X.T @ (p-y)
    H = X.T @ ((p*(1-p))[:, None]*X)
    return loss, g, H

def fit(X, y):
    result = minimize(lambda b: derivatives(X,y,b)[0], np.zeros(X.shape[1]),
                      jac=lambda b: derivatives(X,y,b)[1], method="BFGS",
                      options={"gtol": 1e-6})
    if not result.success or np.linalg.norm(result.x)>30:
        raise RuntimeError("MLE failed or possible separation")
    return result.x
