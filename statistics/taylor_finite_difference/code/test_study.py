"""Unit tests for Lecture 6 (Taylor expansion, finite differences, local model error).

Run from the repository root:
    python -m unittest discover -s statistics/taylor_finite_difference/code -v
Each test checks one theorem or formula from README.md.
"""
import math
import unittest

import numpy as np

import taylor_fd as T


def fit_slope(xs, ys):
    return np.polyfit(np.log10(xs), np.log10(ys), 1)[0]


class TruncationOrder(unittest.TestCase):
    """Theorem 2: forward O(h), central O(h^2), second difference O(h^2)."""

    def test_orders_on_exp(self):
        hs = np.logspace(-3, -1, 9)
        fwd = [abs(T.forward_diff(np.exp, 1.0, h) - math.e) for h in hs]
        cen = [abs(T.central_diff(np.exp, 1.0, h) - math.e) for h in hs]
        sec = [abs(T.second_diff(np.exp, 1.0, h) - math.e) for h in hs]
        self.assertAlmostEqual(fit_slope(hs, fwd), 1.0, delta=0.05)
        self.assertAlmostEqual(fit_slope(hs, cen), 2.0, delta=0.05)
        self.assertAlmostEqual(fit_slope(hs, sec), 2.0, delta=0.05)

    def test_leading_constants(self):
        h = 1e-2  # e^x at 0: errors ~ h/2, h^2/6, h^2/12
        self.assertAlmostEqual((T.forward_diff(np.exp, 0.0, h) - 1) / (h / 2), 1, delta=0.01)
        self.assertAlmostEqual((T.central_diff(np.exp, 0.0, h) - 1) / (h * h / 6), 1, delta=1e-3)
        self.assertAlmostEqual((T.second_diff(np.exp, 0.0, h) - 1) / (h * h / 12), 1, delta=1e-3)


class TaylorRemainder(unittest.TestCase):
    """Theorem 1: Lagrange bound holds."""

    def test_lagrange_bound(self):
        h = 0.5
        for n in range(5):
            err = abs(math.exp(h) - T.taylor_poly([1.0] * (n + 1), h))
            self.assertLessEqual(err, T.lagrange_bound(math.exp(h), h, n))


class RoundingAndOptimalStep(unittest.TestCase):
    """Theorem 3: the total-error bound holds near h*, and h* minimises the bound."""

    def test_optimal_h_closed_forms(self):
        hf, Ef = T.optimal_h_forward(math.e, math.e)
        hc, Ec = T.optimal_h_central(math.e, math.e)
        self.assertAlmostEqual(T.total_error_forward(hf, math.e, math.e), Ef, places=20)
        self.assertAlmostEqual(T.total_error_central(hc, math.e, math.e), Ec, places=20)
        for s in [0.5, 2.0]:
            self.assertGreater(T.total_error_forward(hf * s, math.e, math.e), Ef)
            self.assertGreater(T.total_error_central(hc * s, math.e, math.e), Ec)

    def test_measured_error_below_bound(self):
        hc, Ec = T.optimal_h_central(math.e, math.e)
        err = abs(T.central_diff(np.exp, 1.0, hc) - math.e)
        self.assertLess(err, Ec)
        self.assertLess(err, 1e-9)

    def test_too_small_h_is_worse(self):
        good = abs(T.central_diff(np.exp, 1.0, 1e-5) - math.e)
        bad = abs(T.central_diff(np.exp, 1.0, 1e-13) - math.e)
        self.assertGreater(bad, 100 * good)


class GradientCheck(unittest.TestCase):
    """Theorem 4 and the ReLU failure mode."""

    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = np.c_[rng.normal(size=(200, 4)), np.ones(200)]
        w = np.array([1., -2., .5, 0., .3])
        self.y = (rng.random(200) < T.sigmoid(self.X @ w)).astype(float)
        self.theta = rng.normal(size=5)

    def test_logistic_gradient_and_hessian(self):
        f = lambda t: T.logistic_loss(t, self.X, self.y)
        g = lambda t: T.logistic_grad(t, self.X, self.y)
        self.assertLess(T.gradient_check(f, g, self.theta)["rel_err"], 1e-9)
        Hn = T.numerical_hessian(g, self.theta)
        self.assertLess(T.relative_error(T.logistic_hess(self.theta, self.X, self.y), Hn), 1e-9)

    def test_mlp_backprop(self):
        rng = np.random.default_rng(1)
        X, Y = rng.normal(size=(16, 4)), rng.integers(0, 3, 16)
        for act in ["tanh", "relu"]:
            net = T.MLP(4, 8, 3, act)
            th = net.init(np.random.default_rng(2))
            r = T.gradient_check(lambda t: net.loss(t, X, Y), lambda t: net.grad(t, X, Y), th)["rel_err"]
            self.assertLess(r, 1e-8, act)

    def test_relu_fails_when_kink_within_h(self):
        rng = np.random.default_rng(1)
        X, Y = rng.normal(size=(16, 4)), rng.integers(0, 3, 16)
        net = T.MLP(4, 8, 3, "relu")
        th = net.init(np.random.default_rng(2))
        kink = net.kink_distance(th, X)
        f = lambda t: net.loss(t, X, Y)
        ga = net.grad(th, X, Y)
        r_small = T.relative_error(ga, T.numerical_grad(f, th, kink / 100))
        r_large = T.relative_error(ga, T.numerical_grad(f, th, kink * 2))
        self.assertLess(r_small, 1e-6)
        self.assertGreater(r_large, 1e-5)


class LocalModels(unittest.TestCase):
    """Theorem 5, Theorem 6 and Corollary 7."""

    x = np.array([-1.2, 1.0])

    def test_model_error_orders(self):
        f0, g, H = T.rosenbrock(self.x), T.rosenbrock_grad(self.x), T.rosenbrock_hess(self.x)
        d = np.array([0.6, -0.8])
        ts = np.logspace(-4, -2, 9)
        e1 = [abs(T.rosenbrock(self.x + t * d) - T.linear_model(f0, g, t * d)) for t in ts]
        e2 = [abs(T.rosenbrock(self.x + t * d) - T.quadratic_model(f0, g, H, t * d)) for t in ts]
        self.assertAlmostEqual(fit_slope(ts, e1), 2.0, delta=0.05)
        self.assertAlmostEqual(fit_slope(ts, e2), 3.0, delta=0.05)

    def test_cauchy_decrease(self):
        rng = np.random.default_rng(5)
        for _ in range(200):
            A = rng.normal(size=(4, 4))
            B = 0.5 * (A + A.T)
            g = rng.normal(size=4)
            D = 10 ** rng.uniform(-2, 1)
            p = T.cauchy_point(g, B, D)
            pred = -(g @ p + 0.5 * p @ B @ p)
            gn = np.linalg.norm(g)
            bound = 0.5 * gn * min(D, gn / np.linalg.norm(B, 2))
            self.assertLessEqual(np.linalg.norm(p), D * (1 + 1e-12))
            self.assertGreaterEqual(pred, bound * (1 - 1e-12))

    def test_rho_tends_to_one(self):
        f0, g, H = T.rosenbrock(self.x), T.rosenbrock_grad(self.x), T.rosenbrock_hess(self.x)
        Ds = np.logspace(-4, -2, 9)
        om = []
        for D in Ds:
            p = T.tr_subproblem_exact(g, H, D)
            om.append(abs(1 - T.rho_ratio(T.rosenbrock, self.x, p, f0, g, H)[0]))
        self.assertAlmostEqual(fit_slope(Ds, om), 2.0, delta=0.1)

    def test_trust_region_converges(self):
        xs, hist = T.trust_region(T.rosenbrock, T.rosenbrock_grad, T.rosenbrock_hess, self.x)
        np.testing.assert_allclose(xs, [1.0, 1.0], atol=1e-7)
        self.assertLess(len(hist["rho"]), 50)


class PyTorchAutograd(unittest.TestCase):
    def test_autograd_matches_numpy(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")
        torch.set_default_dtype(torch.float64)
        x = np.array([-1.2, 1.0])
        f = lambda v: (1 - v[0]) ** 2 + 100 * (v[1] - v[0] ** 2) ** 2
        H = torch.autograd.functional.hessian(f, torch.tensor(x)).numpy()
        np.testing.assert_allclose(H, T.rosenbrock_hess(x), rtol=1e-14)
        rng = np.random.default_rng(1)
        X, Y = rng.normal(size=(16, 4)), rng.integers(0, 3, 16)
        net = T.MLP(4, 8, 3, "tanh")
        th = net.init(np.random.default_rng(2))
        Xt, Yt = torch.tensor(X), torch.tensor(Y)

        def loss(t):
            W1, b1, W2, b2 = torch.split(t, net.sizes)
            h1 = torch.tanh(Xt @ W1.reshape(4, 8) + b1)
            return torch.nn.functional.cross_entropy(h1 @ W2.reshape(8, 3) + b2, Yt)

        tt = torch.tensor(th, requires_grad=True)
        (g,) = torch.autograd.grad(loss(tt), tt)
        self.assertLess(T.relative_error(g.numpy(), net.grad(th, X, Y)), 1e-13)


if __name__ == "__main__":
    unittest.main()
