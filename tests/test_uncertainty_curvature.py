import unittest
import torch
from probability.uncertainty_curvature.study import single_probe, aggregate, cap, VisionTransformer


class UncertaintyTests(unittest.TestCase):
    def test_residual_and_trace(self):
        A=torch.diag(torch.tensor([-2.,1.,4.],dtype=torch.float64)); q=torch.ones(3,dtype=torch.float64)/3**.5
        p=single_probe(lambda v:A@v,q,3)
        self.assertAlmostEqual(p['top'],4.); self.assertAlmostEqual(p['bottom'],-2.); self.assertAlmostEqual(p['residual'],0.,places=10); self.assertAlmostEqual(p['trace'],3.)

    def test_proxy_is_not_a_bound(self):
        A=torch.diag(torch.tensor([1.,100.],dtype=torch.float64)); q=torch.tensor([1.,0.],dtype=torch.float64)
        p=single_probe(lambda v:A@v,q,2); a=aggregate([p]); self.assertAlmostEqual(a['residual_max'],0.); self.assertLess(a['proxy'],100.)

    def test_aggregate_and_rate(self):
        a=aggregate([dict(top=20.,bottom=-2.,residual=3.,trace=1.),dict(top=22.,bottom=-4.,residual=1.,trace=3.)]); self.assertGreaterEqual(a['proxy'],a['top']); self.assertLessEqual(cap(a['proxy']),cap(a['top'])); self.assertAlmostEqual(a['trace_se'],1.)

    def test_vision_model_shape(self):
        m=VisionTransformer().double(); z=m(torch.zeros((2,28,28),dtype=torch.float64)); self.assertEqual(tuple(z.shape),(2,10)); self.assertTrue(torch.isfinite(z).all())
