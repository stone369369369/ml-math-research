import unittest
import numpy as np
from experiment import Quadratic, Logistic, TanhNet, krylov, dense_hessian, integrate

class NumericalTests(unittest.TestCase):
    def test_gradients_hvp_and_symmetry(self):
        rng=np.random.default_rng(7)
        for p in [Quadratic(0,1000),Logistic(0),TanhNet(0)]:
            x=p.initial+rng.normal(scale=.06,size=len(p.initial))
            v=rng.normal(size=len(x)); v/=np.linalg.norm(v)
            eps=1e-5
            self.assertAlmostEqual((p.loss(x+eps*v)-p.loss(x-eps*v))/(2*eps),p.grad(x)@v,places=6)
            fd=(p.grad(x+eps*v)-p.grad(x-eps*v))/(2*eps)
            np.testing.assert_allclose(p.hvp(x,v),fd,rtol=1e-6,atol=1e-7)
            w=rng.normal(size=len(x))
            self.assertAlmostEqual(w@p.hvp(x,v),v@p.hvp(x,w),places=8)
    def test_full_krylov(self):
        for p in [Quadratic(1,100),Logistic(1),TanhNet(1)]:
            x=p.initial
            H=dense_hessian(p,x)
            rho,res,count=krylov(lambda v:p.hvp(x,v),np.arange(1,len(x)+1.),len(x))
            self.assertAlmostEqual(rho,max(abs(np.linalg.eigvalsh(H))),places=8)
            self.assertLess(res,1e-8)
    def test_residual_is_not_upper_bound(self):
        H=np.diag([1.,100.])
        rho,res,_=krylov(lambda v:H@v,np.array([1.,0.]),2)
        self.assertEqual(rho,1.)
        self.assertEqual(res,0.)
        self.assertLess(rho+res,100.)
    def test_integration(self):
        p=Quadratic(1,100)
        for method in ["error-only","dense-r5","krylov8-inflated-r5"]:
            x,s,_,history=integrate(p,method,1e-3,1)
            self.assertTrue(s["complete"])
            self.assertAlmostEqual(history[-1,0],p.T,places=12)
            self.assertTrue(np.all(np.diff(history[:,1])<=1e-12))
            self.assertLess(np.linalg.norm(x-p.exact(p.T)),.01)
            self.assertEqual(s["grad"],2*(s["accepted"]+s["rejected"]))
if __name__=="__main__": unittest.main()
