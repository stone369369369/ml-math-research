import unittest
import numpy as np
import torch
import torch.nn.functional as F
from probability.dependence.study import cmi, fit, evidence, objective, newton, temperature, metrics, spectrum


class DependenceTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(42)

    def test_cmi_limits(self):
        self.assertAlmostEqual(cmi(.5),0.)
        self.assertAlmostEqual(cmi(0),-(.25*np.log(.25)+.75*np.log(.75)))
        self.assertGreater(cmi(.1),cmi(.3))

    def test_duplicate_evidence(self):
        x=self.rng.integers(0,2,(20,3)); y=np.repeat([0,1],10)
        theta,b=fit(x,y); r=evidence(x,theta)
        xd=np.tile(x,(1,4)); td,bd=fit(xd,y); rd=evidence(xd,td)
        np.testing.assert_allclose(b+rd.sum(1)/4,b+r.sum(1),atol=1e-12)
        np.testing.assert_allclose(bd,b)

    def test_weighted_derivatives(self):
        r=self.rng.normal(size=(12,4)); y=self.rng.integers(0,2,12); w=self.rng.normal(size=4); b=.3; lam=.1
        loss,g,h=objective(r,y,w,b,lam)
        rt=torch.tensor(r); yt=torch.tensor(y,dtype=torch.float64); wt=torch.tensor(w,requires_grad=True)
        def fn(v):
            return F.binary_cross_entropy_with_logits(rt@v+b,yt)+lam*v.square().sum()/2
        t_loss=fn(wt); tg=torch.autograd.grad(t_loss,wt)[0]; th=torch.autograd.functional.hessian(fn,wt)
        self.assertAlmostEqual(loss,t_loss.item()); np.testing.assert_allclose(g,tg.numpy(),atol=1e-10); np.testing.assert_allclose(h,th.numpy(),atol=1e-10)
        step=1e-5; eye=np.eye(len(w)); finite=np.column_stack([(objective(r,y,w+step*v,b,lam)[1]-objective(r,y,w-step*v,b,lam)[1])/(2*step) for v in eye])
        np.testing.assert_allclose(h,finite,atol=1e-8)
        w_fit=newton(r,y,b,lam); self.assertLess(np.linalg.norm(objective(r,y,w_fit,b,lam)[1]),1e-7)

    def test_hessian_rank_and_ridge(self):
        r=self.rng.normal(size=(50,3)); r=np.tile(r,(1,2)); y=np.zeros(len(r)); w=np.zeros(6)
        h=objective(r,y,w)[2]; h2=objective(r,y,w,lam=.1)[2]
        self.assertEqual(spectrum(h)['rank'],3); self.assertIsNone(spectrum(h)['condition']); self.assertEqual(spectrum(h2)['rank'],6)
        np.testing.assert_allclose(np.linalg.eigvalsh(h2),np.linalg.eigvalsh(h)+.1,atol=1e-10)

    def test_temperature_preserves_decisions(self):
        z=np.array([-2.,-1.,1.,3.]); y=np.array([0,1,1,1]); t=temperature(z,y)
        self.assertGreater(t,0); self.assertEqual(metrics(z,y)['accuracy'],metrics(z/t,y)['accuracy'])
        self.assertLessEqual(metrics(z/t,y)['nll'],metrics(z,y)['nll']+1e-4)

    def test_temperature_gradient(self):
        z=torch.tensor([-3.,1.,2.],dtype=torch.float64); y=torch.tensor([0.,0.,1.],dtype=torch.float64); tau=torch.tensor(.5,dtype=torch.float64,requires_grad=True)
        u=z/tau.exp(); loss=F.binary_cross_entropy_with_logits(u,y); grad=torch.autograd.grad(loss,tau)[0]
        manual=((y-u.sigmoid())*u).mean(); self.assertAlmostEqual(grad.item(),manual.item())
