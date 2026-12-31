import unittest
import numpy as np
from study import forward, explicit, jvp, vjp, log_vjp, norm, power, sigmoid_derivatives, run_precision

class TestJacobian(unittest.TestCase):
    def test_two_layer_hand_example(self):
        w=np.array([[1.,2.],[-1.,1.]])
        u=np.array([[2.,0.],[1.,-1.]])
        _,cache=forward(np.zeros(2),[w,u])
        expected=np.array([[2.,4.],[2.,1.]])
        np.testing.assert_allclose(explicit(cache,0,1),expected)
        np.testing.assert_allclose(jvp(cache,np.array([1.,-1.]),0,1),[-2,1])
        np.testing.assert_allclose(vjp(cache,np.array([2.,1.]),0,1),[6,9])
    def test_duality(self):
        rng=np.random.default_rng(8)
        _,c=forward(rng.normal(size=4),rng.normal(size=(3,4,4)),1,.2)
        v=rng.normal(size=4); q=rng.normal(size=4)
        self.assertAlmostEqual(q@jvp(c,v,1,.2), v@vjp(c,q,1,.2),places=12)
    def test_rescaled(self):
        cache=[(np.eye(2),np.full(2,.25))]*600
        logg,q=log_vjp(cache,np.array([1.,0.]),0,1)
        self.assertAlmostEqual(logg,-600*np.log(4),places=9)
        np.testing.assert_allclose(q,[1,0])
    def test_zero(self):
        c=[(np.zeros((2,2)),np.ones(2))]
        self.assertEqual(log_vjp(c,np.ones(2),0,1)[0],-np.inf)
        self.assertEqual(power(c,np.ones(2),0,1)[16],0.)
    def test_power_known(self):
        c=[(np.diag([3.,1.]),np.ones(2))]
        self.assertAlmostEqual(power(c,np.ones(2),0,1)[16],3.,places=10)
    def test_precision(self):
        a,b=sigmoid_derivatives(20,np.float32)
        self.assertEqual(a,0)
        self.assertGreater(b,0)
        self.assertGreater(norm(np.array([1e-200,1e-200])),0.); self.assertLess(norm(np.array([1e-200,1e-200])),2e-200)
    def test_fd(self):
        w=np.array([[1.,2.],[-1.,1.]])
        x=np.array([.2,.3]); v=np.array([.4,-.5])
        _,c=forward(x,[w])
        eps=1e-5
        fd=(forward(x+eps*v,[w])[0]-forward(x-eps*v,[w])[0])/(2*eps)
        np.testing.assert_allclose(jvp(c,v,0,1),fd,rtol=1e-8,atol=1e-9)

if __name__=="__main__":
    unittest.main()
