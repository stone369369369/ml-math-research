import numpy as np
from scipy.special import expit
from src.logistic_regression import fit, derivatives
from src.hessian_analysis import covariance, intervals, spectrum
from src.robust_covariance import sandwich

def run(rho, n=200, reps=300, seed=20261207):
    rng=np.random.default_rng(seed)
    truth=np.array([.2,.8,-.5])
    hits=np.zeros((2,3)); widths=np.zeros((2,3)); mins=[]; failures=0
    for _ in range(reps):
        features=rng.multivariate_normal([0,0],[[1,rho],[rho,1]],n)
        X=np.column_stack([np.ones(n),features])
        y=rng.binomial(1,expit(X@truth))
        try:
            theta=fit(X,y)
            H=derivatives(X,y,theta)[2]
            bounds=[intervals(theta,V) for V in (covariance(H),sandwich(X,y,theta))]
        except (RuntimeError,np.linalg.LinAlgError):
            failures+=1
            continue
        mins.append(spectrum(H)[0])
        for j,(lo,hi) in enumerate(bounds):
            hits[j]+=(lo<=truth)&(truth<=hi)
            widths[j]+=hi-lo
    ok=reps-failures
    if ok:
        print("rho",rho,"success",ok,"failures",failures,"conditional coverage",hits/ok,
              "unconditional lower bound",hits/reps,"width",widths/ok,"median min eigenvalue",np.median(mins))
    else:
        print("All fits failed",rho)

if __name__=="__main__":
    for rho in (0,.5,.9,.99):
        run(rho)
