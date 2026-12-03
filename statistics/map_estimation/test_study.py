import unittest
import numpy as np
from study import beta_map,normal_map,risk,objective,fit,sample,parameter_experiments


class MAPTests(unittest.TestCase):
    def test_estimates(self):
        self.assertEqual(beta_map(4,5,.5,0),.8)
        self.assertAlmostEqual(beta_map(4,5,.5,10),.6)
        self.assertAlmostEqual(normal_map(4,5,0,2,2.5),2.)
        self.assertAlmostEqual(risk(5,.7,.21,.7,10)[2],5*.21/225)

    def test_derivatives(self):
        rng=np.random.default_rng(9)
        X,y=sample(rng,40,.4,np.array([.1,.3,-.5]))
        w=np.array([.2,-.7,.4]); e=1e-5
        for alpha in (0.,10.):
            _,g,H=objective(X,y,w,alpha)
            I=np.eye(w.size)
            gd=np.array([(objective(X,y,w+e*v,alpha)[0]-objective(X,y,w-e*v,alpha)[0])/(2*e) for v in I])
            Hd=np.column_stack([(objective(X,y,w+e*v,alpha)[1]-objective(X,y,w-e*v,alpha)[1])/(2*e) for v in I])
            np.testing.assert_allclose(g,gd,atol=1e-8)
            np.testing.assert_allclose(H,Hd,atol=1e-8)
            self.assertGreater(np.linalg.eigvalsh(H)[0],0.)

    def test_fit(self):
        X,y=sample(np.random.default_rng(2),100,.9,np.array([.1,.3,-.5]))
        for alpha in (0.,10.):
            w,ok,_=fit(X,y,alpha)
            self.assertTrue(ok)
            self.assertLess(np.linalg.norm(objective(X,y,w,alpha)[1],np.inf)/len(y),1e-8)

    def test_monte_carlo(self):
        for r in parameter_experiments():
            self.assertLess(abs(r['mse']-r['theoretical_mse']),5*r['mse_mc_se'])

    def test_autograd(self):
        try:
            import torch
            import torch.nn.functional as F
        except ImportError:
            self.skipTest('PyTorch unavailable')
        X,y=sample(np.random.default_rng(7),20,.4,np.array([.1,.3,-.5]))
        w=np.array([.2,-.7,.4]); Xt=torch.tensor(X); yt=torch.tensor(y); wt=torch.tensor(w,requires_grad=True)
        for alpha in (0.,10.):
            def fn(v):
                return F.binary_cross_entropy_with_logits(Xt@v,yt,reduction='sum')+.5*alpha*(v[1:]**2).sum()
            loss,g,H=objective(X,y,w,alpha)
            np.testing.assert_allclose(loss,fn(wt).item(),atol=1e-10)
            np.testing.assert_allclose(g,torch.autograd.grad(fn(wt),wt)[0].detach().numpy(),atol=1e-10)
            np.testing.assert_allclose(H,torch.autograd.functional.hessian(fn,wt).detach().numpy(),atol=1e-10)


if __name__=='__main__':
    unittest.main()
