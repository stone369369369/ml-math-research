import unittest
import torch
from probability.adaptive_krylov.study import estimate,armijo,adam_direction,DeepVision,put


class AdaptiveKrylovTests(unittest.TestCase):
    def test_budget_and_exact_diagonal(self):
        A=torch.diag(torch.tensor([-2.,1.,3.,7.],dtype=torch.float64))
        for adaptive in (False,True):
            r=estimate(lambda q:A@q,4,12,adaptive)
            self.assertLessEqual(r['calls'],54); self.assertAlmostEqual(r['top'],7.); self.assertTrue(r['resolved'])

    def test_adamw_direction_matches_reference(self):
        theta=torch.tensor([.2,-.5],dtype=torch.float64); g=torch.tensor([.3,-.1],dtype=torch.float64); p=torch.nn.Parameter(theta.clone()); opt=torch.optim.AdamW([p],lr=.003,weight_decay=.01)
        m,v,inv,d=adam_direction(g,theta,torch.zeros_like(theta),torch.zeros_like(theta),1); p.grad=g.clone(); opt.step(); torch.testing.assert_close(p,theta-.003*d)

    def test_armijo_acceptance_and_rollback(self):
        p=torch.nn.Parameter(torch.tensor([1.],dtype=torch.float64)); theta=p.detach().clone(); g=theta.clone(); obj=lambda:p.square().sum()/2
        a=armijo([p],theta,g,g,.5,obj,4.); self.assertTrue(a['accepted']); self.assertLess(a['loss_after'],.5); self.assertGreater(a['trials'],1)
        put([p],theta); b=armijo([p],theta,g,g,.5,obj,4.,max_trials=1); self.assertFalse(b['accepted']); torch.testing.assert_close(p,theta)

    def test_fallback_and_deep_shape(self):
        p=torch.nn.Parameter(torch.tensor([1.],dtype=torch.float64)); theta=p.detach().clone(); a=armijo([p],theta,theta,-theta,.5,lambda:p.square().sum()/2,.1); self.assertTrue(a['fallback']); self.assertTrue(a['accepted'])
        m=DeepVision(3).double(); self.assertEqual(tuple(m(torch.zeros(2,28,28,dtype=torch.float64)).shape),(2,10))
