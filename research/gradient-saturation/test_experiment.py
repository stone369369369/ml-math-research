"""NumPy gradient checks plus invariants. Run with python -m unittest."""
import unittest
import numpy as np
from experiment import activate, gradient, forward, propagate

class Checks(unittest.TestCase):
    def test_activation_derivatives(self):
        x=np.array([-4.,-1.,.2,1.,4.])
        for kind in ("sigmoid","relu","softplus"):
            _,d=activate(x,kind)
            fd=(activate(x+1e-6,kind)[0]-activate(x-1e-6,kind)[0])/2e-6
            np.testing.assert_allclose(d,fd,atol=1e-9)
    def test_full_jacobian(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=4); weights=[rng.normal(size=(4,4))*.3 for _ in range(3)]
        for kind in ("sigmoid","relu","softplus"):
            a=x.copy(); J=np.eye(4)
            for W in weights:
                a,d=activate(W@a,kind); J=(d[:,None]*W)@J
            def f(a):
                for W in weights: a=activate(W@a,kind)[0]
                return a
            fd=np.stack([(f(x+e*1e-6)-f(x-e*1e-6))/2e-6 for e in np.eye(4)],axis=1)
            np.testing.assert_allclose(J,fd,atol=1e-8)
    def test_parameter_gradients(self):
        rng=np.random.default_rng(1)
        x=rng.normal(size=(5,3)); y=np.array([0,1,1,0,1])
        for kind in ("sigmoid","relu","softplus"):
            weights=[rng.normal(size=(3,4))*.2,rng.normal(size=(4,2))*.2]
            biases=[np.full(4,.1),np.zeros(2)]
            _,gw,gb=gradient(x,y,weights,biases,kind)
            def loss():
                lp=forward(x,weights,biases,kind)[2]
                return -lp[np.arange(len(y)),y].mean()
            for arr,analytic in list(zip(weights,gw))+list(zip(biases,gb)):
                for idx in np.ndindex(arr.shape):
                    old=arr[idx]; arr[idx]=old+1e-6; plus=loss()
                    arr[idx]=old-1e-6; minus=loss(); arr[idx]=old
                    self.assertAlmostEqual((plus-minus)/2e-6,analytic[idx],places=7)
    def test_reproducibility_and_invariants(self):
        for a in ("sigmoid","relu","softplus"):
            r=propagate(4,a)
            self.assertEqual(r,propagate(4,a))
            self.assertTrue(all(0<=x["relative_rank"]<=32 for x in r))
            self.assertTrue(all(x["vjp_norm"]<=x["max_sv"]+1e-12 for x in r))
if __name__=="__main__": unittest.main()
