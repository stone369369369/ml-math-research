import unittest
import numpy as np
from study import cases, analytic, forward, sweep, slope, EPS

class TestTaylor(unittest.TestCase):
    def setUp(self):
        self.cases = {c.name:c for c in cases()}
    def test_quadratic_exact_vector(self):
        c = self.cases["quadratic"]
        j,h = analytic(c,c.x,c.v)
        np.testing.assert_equal(j, [[2,1],[2,1]])
        np.testing.assert_equal(j@c.v, [0,0])
        np.testing.assert_equal(h, [2,-4])
        e=.1
        np.testing.assert_allclose(forward(c,c.x+e*c.v)-forward(c,c.x)-e*j@c.v,
                                   e**2*np.array([1,-2]), atol=1e-14)
    def test_quadratic_order(self):
        r=sweep(self.cases["quadratic"], np.float64)[:4]
        np.testing.assert_allclose([a["e1"] for a in r], np.sqrt(5)*EPS[:4]**2, rtol=1e-6)
        self.assertAlmostEqual(slope(EPS[:4],[a["e1"] for a in r]),2.,places=6)
    def test_affine_roundoff_only(self):
        r=sweep(self.cases["affine"],np.float64)
        self.assertLess(max(a["e1"] for a in r),1e-14)
    def test_cubic_and_relu(self):
        for name,p in [("cubic_flat",3),("relu_kink",1)]:
            r=sweep(self.cases[name],np.float64)[:4]
            self.assertAlmostEqual(slope(EPS[:4],[a["e1"] for a in r]),p,places=10)
    def test_smooth_curvature(self):
        for c in cases():
            if c.family not in ("tanh","sigmoid"): continue
            j,h=analytic(c,c.x,c.v)
            e=1e-4
            fd=(forward(c,c.x+e*c.v)-forward(c,c.x-e*c.v))/(2*e)
            np.testing.assert_allclose(fd,j@c.v,rtol=1e-5,atol=1e-8)
            r=sweep(c,np.float64)[3]
            self.assertLess(r["e2"],r["e1"])
    def test_zero_not_logged(self):
        self.assertIsNone(slope([.1,.01],[.1,0.]))
    def test_dtype_and_reproducibility(self):
        for c in cases():
            x=c.x.astype(np.float32)
            j,h=analytic(c,x,c.v.astype(np.float32))
            self.assertEqual(forward(c,x).dtype,np.float32)
            self.assertEqual(j.dtype,np.float32)
            self.assertEqual(h.dtype,np.float32)
        np.testing.assert_equal(cases()[-1].weights[0],cases()[-1].weights[0])
if __name__=="__main__":
    unittest.main()
