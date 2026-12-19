"""Independent checks of the problem-set answers.

    python -m unittest discover -s statistics/mle/exercises -v

SciPy and scikit-learn checks run when those packages are installed;
PyTorch autograd checks run when torch is installed (skipped otherwise).
"""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research  # noqa: E402
import solutions as S  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


class Level1(unittest.TestCase):
    def test_coin(self):
        r = S.l1_1_coin()
        self.assertAlmostEqual(r["L(0.5)"], 1 / 1024)
        self.assertAlmostEqual(r["ratio"], 2.2769, places=4)
        self.assertAlmostEqual(r["integral_numeric"], 1 / 1320, places=9)
        self.assertAlmostEqual(r["argmax_grid"], 0.7, places=6)

    def test_poisson_and_uniform(self):
        self.assertEqual(S.l1_2_poisson()["lambda_hat"], 2.0)
        u = S.l1_3_uniform()
        self.assertEqual(u["theta_hat"], 3.1)
        self.assertAlmostEqual(u["E_max_mc"], 0.8, places=2)


class Level2(unittest.TestCase):
    def test_gaussian_bias(self):
        r = S.l2_1_gaussian()
        self.assertEqual((r["mu_hat"], r["sigma2_mle"]), (4.0, 6.5))
        self.assertAlmostEqual(r["mc_E_sigma2_mle_n5"], 3.2, delta=0.02)

    def test_exponential_bias(self):
        r = S.l2_2_exponential()
        self.assertAlmostEqual(r["mc_E_lambda_hat"], 2.5, delta=0.01)

    def test_ols(self):
        r = S.l2_3_linear_gaussian()
        np.testing.assert_allclose(r["w_hat"], [1.2, 1.7])
        self.assertAlmostEqual(r["sigma2_mle"], 0.075)


class Level3(unittest.TestCase):
    def test_logistic_gradient_and_scipy(self):
        from scipy import optimize
        r = S.l3_1_logistic()
        self.assertLess(r["grad_fd_max_abs_err"], 1e-5)
        X, y, _ = S.logistic_data()
        res = optimize.minimize(S.logistic_nll, np.zeros(3), args=(X, y), jac=S.logistic_grad, method="BFGS",
                                options={"gtol": 1e-10})
        np.testing.assert_allclose(r["w_hat"], res.x, atol=1e-5)

    @unittest.skipUnless(HAS_SKLEARN, "scikit-learn not installed")
    def test_logistic_sklearn(self):
        from sklearn.linear_model import LogisticRegression
        X, y, _ = S.logistic_data()
        m = LogisticRegression(C=1e12, fit_intercept=False, tol=1e-12, max_iter=10_000).fit(X, y)
        np.testing.assert_allclose(S.l3_1_logistic()["w_hat"], m.coef_[0], atol=1e-4)

    def test_em_monotone_and_stationary(self):
        r = S.l3_2_em()
        self.assertTrue(r["monotone"])
        # EM fixed point is a stationary point of the log-likelihood (finite differences)
        x = S.gmm_data()
        th = np.r_[np.log(r["pi"][0] / r["pi"][1]), r["mu"], np.log(r["var"])]

        def ll(t):
            p = 1 / (1 + np.exp(-t[0]))
            return S.gmm_loglik(x, np.array([p, 1 - p]), t[1:3], np.exp(t[3:5]))
        g = [(ll(th + 1e-5 * e) - ll(th - 1e-5 * e)) / 2e-5 for e in np.eye(5)]
        self.assertLess(np.max(np.abs(g)), 1e-3)

    @unittest.skipUnless(HAS_SKLEARN, "scikit-learn not installed")
    def test_em_sklearn(self):
        from sklearn.mixture import GaussianMixture
        x = S.gmm_data()
        g = GaussianMixture(2, tol=1e-10, max_iter=1000, random_state=0).fit(x[:, None])
        self.assertAlmostEqual(g.score(x[:, None]) * len(x), S.l3_2_em()["loglik_final"], delta=1e-3)

    def test_digamma_gamma_mle(self):
        from scipy import special, stats
        z = np.array([0.05, 0.5, 1.0, 2.5, 7.0, 50.0])
        np.testing.assert_allclose(S.digamma(z), special.digamma(z), atol=1e-9)
        np.testing.assert_allclose(S.trigamma(z), special.polygamma(1, z), rtol=1e-8)
        rng = np.random.default_rng(3)
        x = rng.gamma(2.5, 1 / 1.5, 2000)
        a, b, _ = S.gamma_mle(x)
        a_s, _, scale = stats.gamma.fit(x, floc=0)
        self.assertAlmostEqual(a, a_s, places=4)
        self.assertAlmostEqual(b, 1 / scale, places=4)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed: pip install torch")
class TorchAutograd(unittest.TestCase):
    def test_logistic_grad_hessian(self):
        import torch
        X, y, _ = S.logistic_data()
        w0 = np.array([0.3, -0.2, 0.5])
        f = lambda w: torch.sum(torch.nn.functional.softplus(torch.tensor(X) @ w) - torch.tensor(y) * (torch.tensor(X) @ w))
        wt = torch.tensor(w0, requires_grad=True)
        f(wt).backward()
        np.testing.assert_allclose(wt.grad.numpy(), S.logistic_grad(w0, X, y), rtol=1e-10)
        H = torch.autograd.functional.hessian(f, torch.tensor(w0)).numpy()
        np.testing.assert_allclose(H, S.logistic_hess(w0, X, y), rtol=1e-10)

    def test_em_stationary_autograd(self):
        import torch
        r = S.l3_2_em()
        x = torch.tensor(S.gmm_data())
        t = torch.tensor(np.r_[np.log(r["pi"][0] / r["pi"][1]), r["mu"], np.log(r["var"])], requires_grad=True)
        p = torch.sigmoid(t[0])
        comp = torch.distributions.Normal(t[1:3], torch.exp(0.5 * t[3:5]))
        ll = torch.logsumexp(torch.log(torch.stack([p, 1 - p])) + comp.log_prob(x[:, None]), dim=1).sum()
        ll.backward()
        self.assertLess(t.grad.abs().max().item(), 1e-3)
        self.assertAlmostEqual(ll.item(), r["loglik_final"], places=6)

    def test_digamma(self):
        import torch
        z = np.array([0.05, 0.5, 2.5, 50.0])
        np.testing.assert_allclose(S.digamma(z), torch.special.digamma(torch.tensor(z)).numpy(), atol=1e-9)


class Level4Theory(unittest.TestCase):
    def test_divisor_formula(self):
        self.assertAlmostEqual(research.optimal_divisor_theory(10, 3.0), 11.0)   # Gaussian -> n+1
        self.assertAlmostEqual(research.optimal_divisor_theory(10, 1.8), 9.92)

    def test_svm_constraints(self):
        X, y = research.separable_data(0)
        w = research.hard_margin_svm(X, y)
        self.assertGreaterEqual(np.min(y * (X @ w)), 1 - 1e-6)


if __name__ == "__main__":
    unittest.main()
