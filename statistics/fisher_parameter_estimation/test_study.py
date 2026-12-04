import unittest
import torch
from torch.func import jacrev, jvp, grad
from torch.nn import functional as F
from study import Transformer, data, flatten, Fisher, cg, spectrum, metrics

class NumericalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.w,self.f=flatten(Transformer())
        self.X,self.y=data(18,6)
        self.alpha=1.3
        self.op=Fisher(self.f,self.w,self.X,self.alpha)
        J=jacrev(lambda z:self.f(z,self.X))(self.w)
        self.A=J.T@(self.op.weight[:,None]*J)+self.alpha*torch.eye(len(self.w))

    def test_fisher_product(self):
        v=torch.randn_like(self.w)
        torch.testing.assert_close(self.op(v),self.A@v,atol=1e-10,rtol=1e-9)

    def test_cg_certificate(self):
        b=torch.randn_like(self.w)
        exact=b@torch.linalg.solve(self.A,b)
        for k in [1,2,4,8]:
            z,rel,bound,steps=cg(self.op,b,k)
            self.assertLessEqual(float((b@z-exact).abs()),bound+1e-9)
            self.assertEqual(self.op.alpha,self.alpha)
        z,rel,bound,steps=cg(self.op,b,32,tol=1e-9,variance_tol=1e-8)
        torch.testing.assert_close(z,torch.linalg.solve(self.A,b),rtol=1e-8,atol=1e-8)

    def test_hvp(self):
        loss=lambda w:F.binary_cross_entropy_with_logits(self.f(w,self.X),self.y,reduction='sum')+self.alpha*w.square().sum()/2
        v=torch.randn_like(self.w); eps=1e-5
        exact=jvp(grad(loss),(self.w,),(v,))[1]
        fd=(grad(loss)(self.w+eps*v)-grad(loss)(self.w-eps*v))/(2*eps)
        torch.testing.assert_close(exact,fd,rtol=1e-5,atol=1e-6)

    def test_ritz_bounds(self):
        e=torch.linalg.eigvalsh(self.A)
        lo,hi=spectrum(self.op,self.w,budget=8)
        self.assertGreaterEqual(lo,float(e.min())-1e-9)
        self.assertLessEqual(hi,float(e.max())+1e-9)

    def test_predictive_zero_variance(self):
        logits=self.f(self.w,self.X)
        p=metrics(logits,self.y)
        q=metrics(logits,self.y,torch.zeros_like(logits))
        for key in p: self.assertAlmostEqual(p[key],q[key],places=10)

if __name__=='__main__': unittest.main()
