import unittest
import torch
import torch.nn.functional as F
from probability.lanczos_transformer.study import hvp_operator, lanczos, slq, MultiHead


class LanczosTests(unittest.TestCase):
    def test_hvp_indefinite(self):
        h=torch.tensor([[3.,1.],[1.,-2.]],dtype=torch.float64)
        w=torch.tensor([.2,.3],dtype=torch.float64,requires_grad=True); n,mv=hvp_operator(w@h@w/2,[w]); v=torch.tensor([2.,-1.],dtype=torch.float64)
        self.assertEqual(n,2); torch.testing.assert_close(mv(v),h@v)

    def test_lanczos_quadrature(self):
        A=torch.diag(torch.tensor([-3.,-.5,0.,2.,5.],dtype=torch.float64)); q=torch.ones(5,dtype=torch.float64)
        eig,weights,Q,U=lanczos(lambda v:A@v,q,5)
        torch.testing.assert_close(eig,torch.linalg.eigvalsh(A)); torch.testing.assert_close(weights,torch.full((5,),.2,dtype=q.dtype)); torch.testing.assert_close(Q.T@Q,torch.eye(5,dtype=q.dtype))
        r=slq(lambda v:A@v,5,5,3,123); self.assertAlmostEqual(sum(r['weights']),1.); self.assertAlmostEqual(r['trace'],float(A.trace())); self.assertAlmostEqual(r['negative_mass'],.4)

    def test_lanczos_early_breakdown(self):
        q=torch.ones(3,dtype=torch.float64); eig,weights,_,_=lanczos(lambda v:2*v,q,3)
        self.assertEqual(len(eig),1); self.assertAlmostEqual(eig.item(),2.); self.assertAlmostEqual(weights.item(),1.)

    def test_multihead_hvp_symmetry(self):
        torch.manual_seed(11); m=MultiHead(d=8,heads=2).double(); x=torch.rand(2,8,8,dtype=torch.float64); y=torch.tensor([1,0]); loss=F.cross_entropy(m(x),y)
        n,mv=hvp_operator(loss,m.parameters()); u=torch.randn(n,dtype=torch.float64); v=torch.randn(n,dtype=torch.float64)
        self.assertAlmostEqual(float(u@mv(v)),float(v@mv(u)),places=8)
