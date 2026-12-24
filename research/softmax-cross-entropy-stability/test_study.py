import unittest
import numpy as np
from study import softmax, loss_grad, dataset, initialize, forward_backward

class StabilityTests(unittest.TestCase):
    def test_shift_invariance(self):
        z=np.array([[1.,2.,-3.]])
        np.testing.assert_allclose(softmax(z),softmax(z+1000),rtol=1e-14)
        np.testing.assert_allclose(loss_grad(z,np.array([2]))[0],loss_grad(z+1000,np.array([2]))[0],rtol=1e-14)
    def test_naive_failure(self):
        z=np.array([[1000.,1001.,999.]])
        self.assertFalse(np.isfinite(softmax(z,False)).all())
        self.assertTrue(np.isfinite(softmax(z,True)).all())
    def test_underflow_target(self):
        z=np.array([[0.,-1000.]])
        y=np.array([1])
        l,p,g=loss_grad(z,y)
        self.assertEqual(l.item(),1000.)
        np.testing.assert_array_equal(g,[[1.,-1.]])
        self.assertFalse(np.isfinite(loss_grad(z,y,False,True)[0]).all())
    def test_gradient_sum(self):
        _,_,g=loss_grad(np.array([[1.,2.,3.]]),np.array([2]))
        self.assertAlmostEqual(float(g.sum()),0.)
    def test_jacobian_and_hessian(self):
        z=np.array([[.2,-.7,1.3]]); p=softmax(z)[0]
        H=np.diag(p)-np.outer(p,p)
        self.assertGreaterEqual(np.linalg.eigvalsh(H).min(),-1e-15)
        self.assertLessEqual(np.linalg.eigvalsh(H).max(),.5)
        v=np.array([.1,.8,-.3]); eps=1e-5
        fd=(softmax(z+eps*v)-softmax(z-eps*v))[0]/(2*eps)
        np.testing.assert_allclose(fd,H@v,atol=1e-10)
    def test_transformer_directional_gradients(self):
        x,y,*_=dataset(11); x=x[:8].astype(np.float64); y=y[:8]
        w={k:v.astype(np.float64) for k,v in initialize(11).items()}
        _,_,g=forward_backward(x,y,w,True,True)
        rng=np.random.default_rng(5); eps=1e-5
        for key in w:
            v=rng.normal(size=w[key].shape); v/=np.linalg.norm(v)
            plus={**w,key:w[key]+eps*v}; minus={**w,key:w[key]-eps*v}
            fd=(forward_backward(x,y,plus,True,True,gradient=False)[0]-
                forward_backward(x,y,minus,True,True,gradient=False)[0])/(2*eps)
            self.assertAlmostEqual(fd,float(np.sum(g[key]*v)),places=7,msg=key)
    def test_finite_reference_equivalence(self):
        x,y,*_=dataset(11)
        w=initialize(11)
        a,_,ga=forward_backward(x,y,w,False,False)
        b,_,gb=forward_backward(x,y,w,True,True)
        self.assertAlmostEqual(a,b,places=6)
        for key in w: np.testing.assert_allclose(ga[key],gb[key],atol=2e-6)

if __name__=="__main__": unittest.main(verbosity=2)
