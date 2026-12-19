import unittest
import numpy as np
from numpy_implementation.bernoulli_mle import bernoulli_mle
from numpy_implementation.gaussian_mle import gaussian_mle, unbiased_variance
from numpy_implementation.map_estimation import beta_map
from numpy_implementation.gradient_descent import fit
from numpy_implementation.adaptive_prior import fixed_risk, select_strength

class EstimatorTests(unittest.TestCase):
    def test_mle(self):
        self.assertAlmostEqual(bernoulli_mle([1]*7+[0]*3),.7)
        self.assertEqual(bernoulli_mle([0,0]),0)
        self.assertEqual(bernoulli_mle([1,1]),1)
    def test_gaussian(self):
        self.assertEqual(gaussian_mle([2,4,6,8,10]),(6.,8.))
        self.assertEqual(unbiased_variance([2,4,6,8,10]),10.)
        with self.assertRaises(ValueError):
            gaussian_mle([1,1])
    def test_map(self):
        self.assertAlmostEqual(beta_map([1]*7+[0]*3),8/12)
    def test_gradient_descent(self):
        p, losses=fit([1]*7+[0]*3)
        self.assertAlmostEqual(p,.7,places=6)
        self.assertLess(losses[-1],losses[0])
    def test_risk(self):
        b,v,r=fixed_risk(.7,10,.5,2)
        self.assertAlmostEqual(b,-1/30)
        self.assertAlmostEqual(v,2.1/144)
        self.assertAlmostEqual(r,b*b+v)
    def test_selection(self):
        q,s=select_strength([7],10,[7],10,.5)
        np.testing.assert_allclose(q,[.7])
        np.testing.assert_allclose(s,[0])

if __name__=="__main__":
    unittest.main()
