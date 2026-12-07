import numpy as np
from src.wilson_ci import wilson_ci
from src.bernoulli_ci import wald_ci
from src.gaussian_ci import gaussian_ci

def test_boundary():
    assert wald_ci(0,10)==(0,0)
    lo,hi=wilson_ci(0,10)
    assert np.isclose(lo,0) and 0<hi<1

def test_gaussian():
    lo,hi=gaussian_ci([1,2,3],sigma=1)
    assert np.isclose((lo+hi)/2,2)
