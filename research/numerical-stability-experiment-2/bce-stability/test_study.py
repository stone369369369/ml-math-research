import unittest
import numpy as np
from study import methods, reference, logistic_hessian, DTYPES

class TestBCE(unittest.TestCase):
    def test_anchor_failures(self):
        z=np.array([0.,1000.,-1000.,1000.]);y=np.array([1.,0.,1.,1.])
        d=methods(z,y)["loss"]
        self.assertTrue(np.isinf(d["naive"][1:3]).all())
        self.assertTrue(np.isnan(d["naive"][3]))
        np.testing.assert_allclose(d["signed_logaddexp"],[np.log(2),1000,1000,0])

    def test_small_tail(self):
        z=np.array([50.]);y=np.ones_like(z)
        d=methods(z,y)
        self.assertEqual(d["loss"]["softplus_minus_yz"][0],0)
        self.assertEqual(d["gradient"]["sigmoid_minus_y"][0],0)
        for q,m,j in [("loss","signed_logaddexp",0),("gradient","signed_sigmoid",1),("curvature","exp_tail",2)]:
            np.testing.assert_allclose(d[q][m],float(reference(50,1)[j]),atol=0,rtol=1e-14)
    
    def test_all_finite_extremes(self):
        for dtype in DTYPES:
            z=np.array([-1000,-100,-20,0,20,100,1000],dtype=dtype)
            for label in (0,1):
                d=methods(z,np.full_like(z,label))
                for q,m in [("loss","signed_logaddexp"),("loss","max_log1p"),("gradient","signed_sigmoid"),("curvature","exp_tail")]:
                    self.assertTrue(np.isfinite(d[q][m]).all())
                self.assertTrue((d["loss"]["signed_logaddexp"]>=0).all())

    def test_equivalence_and_finite_difference(self):
        z=np.array([-4.,-1.,0.,1.,4.]);eps=1e-4
        for label in (0,1):
            y=np.full_like(z,label);d=methods(z,y)
            for v in d["loss"].values():
                np.testing.assert_allclose(v,d["loss"]["signed_logaddexp"],rtol=1e-13)
            fp=methods(z+eps,y);fm=methods(z-eps,y)
            g=(fp["loss"]["signed_logaddexp"]-fm["loss"]["signed_logaddexp"])/(2*eps)
            h=(fp["gradient"]["signed_sigmoid"]-fm["gradient"]["signed_sigmoid"])/(2*eps)
            np.testing.assert_allclose(g,d["gradient"]["signed_sigmoid"],rtol=1e-7)
            np.testing.assert_allclose(h,d["curvature"]["exp_tail"],rtol=1e-7)

    def test_soft_labels_counterexample(self):
        z=np.array([2.]);y=np.array([.5])
        loss=methods(z,y)["loss"]
        np.testing.assert_allclose(loss["max_log1p"],loss["softplus_minus_yz"])
        self.assertGreater(float(loss["max_log1p"][0]-loss["signed_logaddexp"][0]),.4)

    def test_hvp_nonzero(self):
        d=logistic_hessian()["comparison"]
        self.assertEqual(d["sigmoid_product"]["eigenvalues"],[0,0])
        self.assertTrue(all(v>0 for v in d["exp_tail"]["eigenvalues"]))

if __name__=="__main__":
    unittest.main()
