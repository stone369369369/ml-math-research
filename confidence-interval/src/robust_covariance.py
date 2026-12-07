from scipy.special import expit
from .logistic_regression import derivatives
from .hessian_analysis import covariance

def sandwich(X, y, theta):
    H = derivatives(X,y,theta)[2]
    scores = X*(expit(X@theta)-y)[:,None]
    A = covariance(H)
    return A @ (scores.T@scores) @ A.T
