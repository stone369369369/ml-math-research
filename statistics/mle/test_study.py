import unittest
import numpy as np
from study import bernoulli_mle, gaussian_mle, objective, example, fit, monte_carlo


class MLETests(unittest.TestCase):
    def test_closed_forms(self):
        self.assertAlmostEqual(bernoulli_mle([1,1,0,1,1]), .8)
        self.assertEqual(bernoulli_mle([0,0]), 0)
        self.assertEqual(bernoulli_mle([1,1]), 1)
        self.assertEqual(gaussian_mle([2,4,6,8]), (5.,5.))
        with self.assertRaises(ValueError):
            gaussian_mle([2,2])

    def test_finite_differences(self):
        X, y = example()
        w = np.array([.3,-.7,.4])
        _, g, H = objective(X,y,w)
        eps = 1e-5
        basis = np.eye(len(w))
        g_fd = np.array([(objective(X,y,w+eps*e)[0]-objective(X,y,w-eps*e)[0])/(2*eps) for e in basis])
        H_fd = np.column_stack([(objective(X,y,w+eps*e)[1]-objective(X,y,w-eps*e)[1])/(2*eps) for e in basis])
        np.testing.assert_allclose(g,g_fd,atol=1e-9)
        np.testing.assert_allclose(H,H_fd,atol=1e-9)
        self.assertTrue(np.all(np.linalg.eigvalsh(H)>0))

    def test_fit_and_stability(self):
        X,y = example()
        initial = objective(X,y,np.zeros(3))[0]
        loss,g,_ = objective(X,y,fit(X,y))
        self.assertLess(loss,initial)
        self.assertLess(np.linalg.norm(g),1e-8)
        self.assertTrue(np.isfinite(objective(X,y,np.full(3,1000.))[0]))

    def test_monte_carlo(self):
        for row in monte_carlo():
            self.assertAlmostEqual(row['mse'],row['bias']**2+row['variance'])
            self.assertLess(abs(row['mse']-row['theoretical_mse']),5*row['mse_mc_se'])

    def test_pytorch_autograd(self):
        try:
            import torch
            import torch.nn.functional as F
        except ImportError:
            self.skipTest('Install PyTorch for independent autograd verification')
        X,y = example()
        Xt,yt = torch.tensor(X),torch.tensor(y)
        for w in (np.zeros(3),np.array([.3,-.7,.4])):
            wt = torch.tensor(w,requires_grad=True)
            def loss_fn(v):
                return F.binary_cross_entropy_with_logits(Xt@v,yt)
            loss,g,H = objective(X,y,w)
            np.testing.assert_allclose(loss,loss_fn(wt).item(),atol=1e-12)
            np.testing.assert_allclose(g,torch.autograd.grad(loss_fn(wt),wt)[0].detach().numpy(),atol=1e-12)
            np.testing.assert_allclose(H,torch.autograd.functional.hessian(loss_fn,wt).detach().numpy(),atol=1e-12)


if __name__ == '__main__':
    unittest.main()
