import unittest
import numpy as np
from experiment import (P, TRUE, TRAIN, TEST, SIGMA, LAMBDA, solve, truth, fit, linvar, metrics)


class ResearchTests(unittest.TestCase):
    def test_initial_sensitivity_zero_and_shape(self):
        z, s = solve(TRUE, TEST, n=4, sensitivity=True)
        self.assertEqual(z.shape, (len(TEST), 5, 2))
        self.assertEqual(s.shape, (len(TEST), 5, 2, P))
        np.testing.assert_array_equal(s[:, 0], 0)
        np.testing.assert_array_equal(z[:, 0], TEST)

    def test_sensitivity_central_difference(self):
        z, s = solve(TRUE, TEST, n=40, sensitivity=True)
        eps = 1e-5
        for j in range(P):
            d = np.eye(P)[j]*eps
            fd = (solve(TRUE+d, TEST, n=40)-solve(TRUE-d, TEST, n=40))/(2*eps)
            np.testing.assert_allclose(fd, s[..., j], atol=2e-9, rtol=1e-6)

    def test_batched_weights(self):
        t = np.stack((TRUE, TRUE+0.01))
        z = solve(t[:, None, :], np.broadcast_to(TEST, (2,)+TEST.shape), n=8)
        for i in range(2):
            np.testing.assert_allclose(z[i], solve(t[i], TEST, n=8))

    def test_curvature_and_covariance(self):
        rng = np.random.default_rng(901)
        y = truth(TRAIN, 40)[:, 1:]
        y += SIGMA*rng.normal(size=y.shape)
        theta, g, h, score, nfev = fit(y)
        self.assertLess(score, 0.01)
        np.testing.assert_allclose(g, g.T)
        self.assertGreaterEqual(np.linalg.eigvalsh(g).min(), LAMBDA-1e-8)
        np.testing.assert_allclose(g@np.linalg.solve(g,np.eye(P)), np.eye(P), atol=1e-10)
        self.assertGreater(np.linalg.eigvalsh(h).min(), 0)
        _, s = solve(theta, TEST, n=5, sensitivity=True)
        self.assertTrue(np.all(linvar(s, np.linalg.inv(g))>=0))

    def test_covariance_example(self):
        cov = np.array([[.2, -.1],[-.1,.3]])
        self.assertAlmostEqual(float(linvar(np.array([2.,1.]),cov)), .7)
        self.assertAlmostEqual(float(linvar(np.array([2.,1.]),np.diag(np.diag(cov)))), 1.1)

    def test_deterministic_metrics(self):
        x = np.array([1.,2.])
        m = metrics(x,np.zeros_like(x),x,x)
        self.assertEqual(m["rmse"],0)
        self.assertEqual(m["obs_coverage"],1)
        self.assertAlmostEqual(m["obs_width"],2*1.959963984540054*SIGMA)


if __name__ == "__main__":
    unittest.main()
