import unittest
import torch
from torch import nn
from probability.diagnostic_trust.study import inv_power,MatrixPreconditioner,quadratic_prediction,trust_step,interval_update
from probability.lanczos_transformer.study import flat
from probability.adaptive_krylov.study import adam_direction


class DiagnosticTrustTests(unittest.TestCase):
    def test_quadratic_prediction(self):
        H=torch.diag(torch.tensor([2.,4.],dtype=torch.float64)); w=torch.tensor([1.,2.],dtype=torch.float64); g=H@w; d=g; a=.1
        f=lambda x:float(x@H@x/2)
        self.assertAlmostEqual(quadratic_prediction(float(g@d),float(d@H@d),a),f(w)-f(w-a*d))

    def test_trust_accept_and_rollback(self):
        p=nn.Parameter(torch.tensor([1.],dtype=torch.float64)); theta=p.detach().clone(); g=theta.clone()
        r=trust_step([p],theta,g,g,.5,lambda:p.square().sum()/2,1.,1.)
        self.assertTrue(r['accepted']); self.assertAlmostEqual(r['rho'],1.,places=8)
        with torch.no_grad(): p.copy_(theta)
        r=trust_step([p],theta,g,g,.5,lambda:torch.tensor(10.,dtype=torch.float64),1.,1.,max_trials=1)
        self.assertFalse(r['accepted']); torch.testing.assert_close(p.detach(),theta)

    def test_inv_power(self):
        A=torch.diag(torch.tensor([1.,4.],dtype=torch.float64)); B=inv_power(A,-.25,damping=0.); torch.testing.assert_close(B@B@B@B,torch.linalg.inv(A))

    def test_grafted_preconditioners(self):
        for name in ('shampoo_graft','kfac_graft'):
            torch.manual_seed(5); model=nn.Linear(3,2).double(); pre=MatrixPreconditioner(model,name); pre.enabled=True; pre.batch_size=5
            x=torch.randn(5,3,dtype=torch.float64); p=tuple(model.parameters()); theta=flat([q.detach() for q in p]); g=flat(torch.autograd.grad(model(x).square().mean(),p)); pre.enabled=False
            _,_,_,d=adam_direction(g,theta,torch.zeros_like(g),torch.zeros_like(g),1); z=pre.direction(p,g,d,theta,0); pre.close()
            self.assertTrue(torch.isfinite(z).all()); self.assertAlmostEqual((z[:6]-.01*theta[:6]).norm().item(),(d[:6]-.01*theta[:6]).norm().item())

    def test_interval_bounds(self):
        self.assertEqual(interval_update(20,.6),10); self.assertEqual(interval_update(5,1.),5); self.assertEqual(interval_update(20,.01),40); self.assertEqual(interval_update(40,.01),40)
