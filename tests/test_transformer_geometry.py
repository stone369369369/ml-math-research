import unittest
import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call
from probability.transformer_geometry.study import TinyTransformer, variant, analytic_readout_hessian, full_hessian


class TransformerGeometryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.model=TinyTransformer().double()
        self.x=torch.randint(0,2,(8,6))
        self.y=torch.randint(0,2,(8,)).double()

    def test_uniform_replication_invariance(self):
        h,a=self.model.representation(self.x,torch.arange(6))
        for m in (2,4):
            x,p=variant(self.x,'uniform',m); hh,aa=self.model.representation(x,p)
            torch.testing.assert_close(h,hh,atol=1e-12,rtol=1e-12)
            grouped=aa@F.one_hot(p,6).double()
            torch.testing.assert_close(a.repeat(1,m,1),grouped,atol=1e-12,rtol=1e-12)

    def test_readout_hessian_and_duplicate_nullspace(self):
        with torch.no_grad(): h,_=self.model.representation(self.x,torch.arange(6))
        r=h.repeat(1,2); w=torch.randn(9,dtype=torch.float64)
        def loss(w): return F.binary_cross_entropy_with_logits(r@w[:-1]+w[-1],self.y)
        z=r@w[:-1]+w[-1]; H=analytic_readout_hessian(r,z)
        auto=torch.autograd.functional.hessian(loss,w)
        torch.testing.assert_close(H,auto,atol=1e-12,rtol=1e-10)
        v=torch.cat((torch.ones(4),-torch.ones(4),torch.zeros(1))).double()
        torch.testing.assert_close(H@v,torch.zeros_like(v),atol=1e-12,rtol=0)
        eig=torch.linalg.eigvalsh(H)
        self.assertGreaterEqual(eig[0].item(),-1e-10)
        torch.testing.assert_close(torch.linalg.eigvalsh(H+.1*torch.eye(9,dtype=H.dtype)),eig+.1)

    def test_full_hessian_directional_finite_difference(self):
        x,p=variant(self.x[:3],'base'); y=self.y[:3]
        H=full_hessian(self.model,x,p,y)
        params=dict(self.model.named_parameters()); shapes=[v.shape for v in params.values()]; sizes=[v.numel() for v in params.values()]
        w=torch.cat([v.detach().flatten() for v in params.values()]); d=torch.randn_like(w); d=d/d.norm()
        def loss(w):
            pp={k:v.reshape(s) for k,v,s in zip(params,w.split(sizes),shapes)}
            return F.binary_cross_entropy_with_logits(functional_call(self.model,pp,(x,p)),y)
        eps=1e-4; numeric=(loss(w+eps*d)-2*loss(w)+loss(w-eps*d))/eps**2
        self.assertAlmostEqual((d@H@d).item(),numeric.item(),places=5)
