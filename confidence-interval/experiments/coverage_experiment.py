import numpy as np
from src.bernoulli_ci import wald_ci
from src.wilson_ci import wilson_ci

def run(n=30, p=.1, repetitions=5000, seed=20261207):
    rng = np.random.default_rng(seed)
    counts = rng.binomial(n,p,repetitions)
    for fn in (wald_ci,wilson_ci):
        bounds = np.array([fn(k,n) for k in counts])
        coverage = np.mean((bounds[:,0]<=p)&(p<=bounds[:,1]))
        print(n,p,fn.__name__,coverage,np.mean(bounds[:,1]-bounds[:,0]),
              "MCSE",np.sqrt(coverage*(1-coverage)/repetitions))

if __name__ == "__main__":
    run()
