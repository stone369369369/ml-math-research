"""Run with python -m unittest -v test_gradient_variance."""
import unittest
import numpy as np
from gradient_variance import run

class GradientTests(unittest.TestCase):
    def test_exact_formulas(self):
        for mu, sigma in [(1,2), (0,1), (-2,.5), (4,2)]:
            r=run(mu,sigma,20,42)
            e=r["estimators"]
            self.assertAlmostEqual(r["true_gradient"],2*mu)
            self.assertAlmostEqual(e["pathwise"]["theoretical_variance"],4*sigma**2)
            self.assertAlmostEqual(e["score"]["theoretical_variance"],mu**4/sigma**2+14*mu**2+15*sigma**2)
            self.assertAlmostEqual(e["score_optimal_constant_baseline"]["theoretical_variance"],8*mu**2+6*sigma**2)
    def test_monte_carlo(self):
        r=run()
        for e in r["estimators"].values():
            self.assertLess(abs(e["bias_estimate"]),5*e["standard_error_of_mean"])
            self.assertLess(abs(e["sample_variance"]/e["theoretical_variance"]-1),.05)
    def test_invalid(self):
        for sigma,n in [(0,20),(1,1)]:
            with self.assertRaises(ValueError):
                run(sigma=sigma,n=n)

if __name__ == "__main__":
    unittest.main()
