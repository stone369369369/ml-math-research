import unittest
import numpy as np
from experiment import (Field, SIGMA0, UT, U0, TRUE_MEANS, METHODS, BUDGETS, solve,
                        endpoint_trace_variance, rms)


class TestProbabilityFlow(unittest.TestCase):
    def test_single_gaussian_closed_form(self):
        # For one Gaussian, dx/du=(x-mu)/2.
        mu = np.array([[[1., -2.]]])
        x = np.array([[[3., 4.], [-2., 1.]]])
        expected = mu + (x-mu)*np.exp((U0-UT)/2)
        got, calls, _, _ = solve(x, mu, "RK4-log", 256)
        self.assertEqual(calls, 256)
        self.assertLess(rms(got-expected), 1e-7)

    def test_score_finite_difference(self):
        x = np.array([[[.2, 1.1], [-.1, -.8]]])
        means = TRUE_MEANS[None]
        s2 = np.exp(0.2)
        f = Field(means)
        score = -2*f(x,.2)/s2
        def logdensity(y):
            d = y[:,:,None,:]-means[:,None,:,:]
            return np.log(np.mean(np.exp(-np.sum(d*d,axis=-1)/(2*s2)),axis=-1)/(2*np.pi*s2))
        num = np.zeros_like(x)
        for j in range(2):
            d=np.zeros_like(x); d[:,:,j]=1e-5
            num[:,:,j]=(logdensity(x+d)-logdensity(x-d))/(2e-5)
        np.testing.assert_allclose(score,num,atol=1e-9,rtol=1e-7)

    def test_log_and_variance_chain_rule(self):
        x=np.array([[[2.,1.]]]); v=1.5
        f=Field(TRUE_MEANS[None])
        np.testing.assert_allclose(f(x,np.log(v+SIGMA0**2)),f(x,v,"var")*(v+SIGMA0**2))

    def test_budget_and_endpoint(self):
        mu=np.stack((TRUE_MEANS,TRUE_MEANS+.1))
        x=np.ones((2,3,2))
        for m in METHODS:
            for b in BUDGETS:
                y,c,_,tr=solve(x,mu,m,b)
                self.assertEqual(c,b)
                self.assertTrue(np.isfinite(y).all())
                self.assertTrue(all(h>0 for _,_,h,_,_ in tr))
                expected_length = 9 if m=="Heun-var" else UT-U0
                self.assertAlmostEqual(sum(h for _,_,h,_,_ in tr),expected_length)

    def test_bad_budget(self):
        with self.assertRaises(ValueError):
            solve(np.zeros((1,1,2)),TRUE_MEANS[None],"RK4-log",10)

    def test_identical_members_zero_uncertainty(self):
        self.assertEqual(float(endpoint_trace_variance(np.ones((5,2,2))).sum()),0.0)


if __name__ == "__main__":
    unittest.main()
