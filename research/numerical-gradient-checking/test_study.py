import unittest
import numpy as np
from study import CASES, finite_gradient, pass_check, errors
from verify_torch import run as verify_torch

class TestGradientChecking(unittest.TestCase):
    def test_cubic_exact_error(self):
        f,g,q=CASES["cubic"]
        for h in (.1,.01,.001):
            self.assertAlmostEqual(float(finite_gradient(f,q,h)[0]-g(q)[0]),h*h,places=9)
    def test_all_manual_gradients(self):
        for name,(f,g,q) in CASES.items():
            with self.subTest(name=name):
                original=q.copy()
                self.assertTrue(pass_check(finite_gradient(f,q,1e-5),g(q)))
                np.testing.assert_array_equal(q,original)
    def test_quadratic_central(self):
        f,g,q=CASES["linear_regression"]
        np.testing.assert_allclose(finite_gradient(f,q,.1),g(q),atol=1e-14,rtol=0)
    def test_injected_bug(self):
        f,g,q=CASES["tanh_mlp"]
        a=g(q);a[0]+=1.
        self.assertFalse(pass_check(finite_gradient(f,q,1e-5),a))
    def test_precision_effect(self):
        f,g,q=CASES["tanh_mlp"]
        self.assertLess(errors(finite_gradient(f,q,1e-5),g(q))[0],
                        errors(finite_gradient(f,q.astype(np.float32),1e-10),g(q))[0])
    def test_relu_kink(self):
        f=lambda q:np.maximum(q[0],q.dtype.type(0.))
        self.assertEqual(finite_gradient(f,np.array([0.]),.01)[0],.5)
    def test_autograd(self):
        self.assertEqual(len(verify_torch()["checks"]),4)

if __name__=="__main__":unittest.main()
