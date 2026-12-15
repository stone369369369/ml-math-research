"""Unit tests for Experiment 04. Run from the repository root:

    python -m unittest discover -s calculus/lecture-07-matrix-differentiation/experiment-04-attention-jacobian-curvature -v
"""
import unittest

import numpy as np
import torch
from torch.func import jacrev

import numpy_impl as npi
import torch_impl as ti
import worked_examples

torch.set_default_dtype(torch.float64)


class SoftmaxJacobianTheorem(unittest.TestCase):
    def test_theorem1_on_random_logits(self):
        rng = np.random.default_rng(0)
        for _ in range(2000):
            n = int(rng.integers(2, 40))
            a = npi.softmax(rng.normal(size=n) * rng.choice([0.1, 1.0, 10.0]))
            J = npi.softmax_jacobian(a)
            ev = np.linalg.eigvalsh(J)
            self.assertGreaterEqual(ev[0], -1e-12)                              # positive semidefinite
            self.assertLess(np.linalg.norm(J @ np.ones(n)), 1e-12)              # J 1 = 0
            self.assertAlmostEqual(np.trace(J), 1 - a @ a, places=12)           # trace identity
            self.assertLessEqual(ev[-1], npi.theorem1_upper_bound(a) + 1e-12)   # <= min(max a, 1/2)
            self.assertGreaterEqual(ev[-1], npi.theorem1_lower_bound(a) - 1e-12)  # >= a_(2)

    def test_equality_case(self):
        self.assertAlmostEqual(npi.softmax_jacobian_eigs([0.5, 0.5, 0.0])[-1], 0.5, places=14)

    def test_uniform_spectrum(self):
        np.testing.assert_allclose(npi.softmax_jacobian_eigs(np.full(5, 0.2)), [0, .2, .2, .2, .2], atol=1e-14)


class AttentionDerivatives(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.X = rng.normal(size=(5, 6))
        self.W = [rng.normal(size=(6, 3)) for _ in range(3)]
        _, self.cache = npi.attention_forward(self.X, *self.W)

    def test_jvp_matches_central_difference(self):
        dX = np.random.default_rng(2).normal(size=self.X.shape)
        h = 1e-6
        fd = (npi.attention_forward(self.X + h * dX, *self.W)[0] - npi.attention_forward(self.X - h * dX, *self.W)[0]) / (2 * h)
        np.testing.assert_allclose(npi.attention_jvp_x(self.cache, dX), fd, atol=1e-8)

    def test_input_jacobian_matches_autograd(self):
        tW = [torch.tensor(w) for w in self.W]
        Ja = jacrev(lambda x: ti.attention(x, *tW).reshape(-1))(torch.tensor(self.X)).reshape(15, 30).numpy()
        Jm = npi.attention_input_jacobian(self.cache)
        np.testing.assert_allclose(Jm, Ja, atol=1e-13)
        self.assertLessEqual(np.linalg.norm(Jm, 2), npi.jacobian_upper_bound(self.cache)[0] + 1e-12)

    def test_value_path_is_kronecker_product(self):
        dX = np.random.default_rng(3).normal(size=self.X.shape)
        lhs = npi.attention_value_path_jacobian(self.cache) @ dX.reshape(-1)
        np.testing.assert_allclose(lhs, (self.cache['A'] @ dX @ self.W[2]).reshape(-1), atol=1e-13)

    def test_backward_matches_autograd(self):
        G = np.random.default_rng(4).normal(size=(5, 3))
        g = npi.attention_backward(self.cache, G)
        tX = torch.tensor(self.X, requires_grad=True)
        tW = [torch.tensor(w, requires_grad=True) for w in self.W]
        (ti.attention(tX, *tW) * torch.tensor(G)).sum().backward()
        for k, t in zip(('WQ', 'WK', 'WV'), tW):
            np.testing.assert_allclose(g[k], t.grad.numpy(), atol=1e-13)
        np.testing.assert_allclose(g['X'], tX.grad.numpy(), atol=1e-13)


class CurvatureTools(unittest.TestCase):
    def test_softmax_regression_hessian_hvp_and_bound(self):
        rng = np.random.default_rng(5)
        X, W, lam = rng.normal(size=(30, 4)), rng.normal(size=(4, 3)), 0.05
        H = npi.softmax_regression_hessian(W, X, lam)
        V = rng.normal(size=(4, 3))
        np.testing.assert_allclose(H @ V.reshape(-1), npi.softmax_regression_hvp(W, X, lam, V).reshape(-1), atol=1e-13)
        self.assertLessEqual(np.linalg.eigvalsh(H)[-1], 0.5 * np.linalg.eigvalsh(X.T @ X / 30)[-1] + lam + 1e-12)

    def test_lanczos_recovers_extreme_eigenvalue(self):
        rng = np.random.default_rng(6)
        M = rng.normal(size=(60, 60)); M = M + M.T
        ritz, res = npi.lanczos(lambda v: M @ v, 60, 60, rng)
        self.assertAlmostEqual(ritz[-1], np.linalg.eigvalsh(M)[-1], places=9)

    def test_classifier_gradient_and_hvp(self):
        rng = np.random.default_rng(7)
        shapes = npi.param_shapes(4, 2, 2, 2)
        theta = rng.normal(size=sum(int(np.prod(s)) for _, s in shapes))
        Xs, ys = rng.normal(size=(6, 3, 4)), rng.integers(0, 2, size=6)
        f = lambda th: ti.classifier_loss(th, torch.tensor(Xs), torch.tensor(ys), shapes)
        L, g = npi.classifier_loss_grad(theta, Xs, ys, shapes)
        Lt, gt = ti.grad(f, torch.tensor(theta))
        self.assertAlmostEqual(L, Lt, places=12)
        np.testing.assert_allclose(g, gt.numpy(), atol=1e-13)
        v = rng.normal(size=theta.size)
        fd = npi.central_difference_hvp(lambda th: npi.classifier_loss_grad(th, Xs, ys, shapes)[1], theta, v, 1e-5)
        np.testing.assert_allclose(fd, ti.hvp(f, torch.tensor(theta), torch.tensor(v)).numpy(), atol=1e-8)

    def test_quadratic_stability_threshold(self):
        H = np.diag([1.0, 10.0])
        self.assertLess(np.abs(npi.quadratic_gd(H, [1, 1], 0.19, 200)[-1]).max(), 1e-6)  # eta < 2/10
        self.assertGreater(np.abs(npi.quadratic_gd(H, [1, 1], 0.21, 200)[-1]).max(), 1e3)  # eta > 2/10


class WorkedExamplesMatchDocument(unittest.TestCase):
    def test_values_quoted_in_derivations(self):
        w = worked_examples.compute()
        np.testing.assert_allclose(w['W1_softmax']['eigenvalues'], [0.0, 0.118553, 0.370904], atol=1e-6)
        np.testing.assert_allclose(w['W2_attention']['A'], [[0.5, 0.5], [0.330238, 0.669762]], atol=1e-6)
        np.testing.assert_allclose(w['W2_attention']['grad_WQ'], [[0, 0.193138], [0, 0.10475]], atol=1e-6)
        np.testing.assert_allclose(w['W2_attention']['jvp_E11'], w['W2_attention']['fd_jvp_E11'], atol=1e-6)
        np.testing.assert_allclose(w['W3_softmax_regression']['hessian_eigenvalues'], [0.1, 0.1, 0.35, 1.1], atol=1e-12)
        self.assertAlmostEqual(w['W3_softmax_regression']['kron_bound'], 1.1, places=12)
        np.testing.assert_allclose(w['W5_power']['rayleigh_quotients'], [2.0, 3.0, 3.5, 3.6], atol=1e-12)
        self.assertAlmostEqual(w['W6_central_hvp']['0.1'], 3.01, places=9)


class QuickExperiment(unittest.TestCase):
    def test_quick_run(self):
        import experiment
        r = experiment.main(quick=True)
        self.assertTrue(all(row['violations_upper'] == 0 and row['violations_lower'] == 0 for row in r['e1']))
        self.assertTrue(all(row['bound_ratio_mean'] >= 1 for row in r['e2']))


if __name__ == '__main__':
    unittest.main()
