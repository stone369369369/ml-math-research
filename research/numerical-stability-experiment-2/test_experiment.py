"""Independent Decimal checks and finite differences in float64."""
import unittest
from decimal import Decimal, localcontext
import numpy as np
from experiment import (GRID, DTYPES, softplus, bce, bce_gradient, softmax, sigmoid, training)

def decimal_softplus(x):
    with localcontext() as ctx:
        # e^-1000 ~ 5e-435; 500 digits retains the addition to one.
        ctx.prec=500
        a=Decimal.from_float(float(x))
        return float((1+a.exp()).ln())

class TestStability(unittest.TestCase):
    def test_anchor(self):
        for dtype in DTYPES:
            z=np.array(1000,dtype=dtype)
            self.assertEqual(float(softplus(z,"stable")),1000.)
            for zz,y in [(z,0),(-z,1)]:
                self.assertEqual(float(bce(zz,np.array(y,dtype=dtype),"stable")),1000.)
            p=softmax(np.array([1000,1001,1002],dtype=dtype),"shifted")
            np.testing.assert_allclose(p,[.09003057,.24472847,.66524096],atol=5e-4,rtol=0)
    def test_dtypes(self):
        for dt in DTYPES:
            z=np.array(2,dtype=dt);y=np.array(1,dtype=dt)
            for fn in (lambda:softplus(z,"stable"),lambda:bce(z,y,"stable"),lambda:bce_gradient(z,y,"stable"),lambda:softmax(np.array([1,2],dtype=dt),"shifted")):
                self.assertEqual(fn().dtype,np.dtype(dt))
    def test_decimal_scalar(self):
        for z in GRID:
            ref=decimal_softplus(z)
            np.testing.assert_allclose(softplus(z,"stable"),ref,rtol=2e-14,atol=0)
            for y in (0,1):
                np.testing.assert_allclose(bce(z,y,"stable"),decimal_softplus((1-2*y)*z),rtol=2e-14,atol=0)
    def test_decimal_vector(self):
        with localcontext() as ctx:
            ctx.prec=100
            z=np.array([1000.25,1001.5,999.75])
            e=[Decimal.from_float(float(a)).exp() for a in z]
            p=[float(a/sum(e)) for a in e]
        np.testing.assert_allclose(softmax(z,"shifted"),p,rtol=2e-14,atol=0)
    def test_gradients_and_curvature(self):
        h=1e-4
        for z in (-4.,-.2,0.,.2,4.):
            p=sigmoid(np.array(z));curv=np.exp(-abs(z))/(1+np.exp(-abs(z)))**2
            for y in (0.,1.):
                f=lambda a:bce(np.array(a),np.array(y),"stable")
                g=lambda a:bce_gradient(np.array(a),np.array(y),"stable")
                self.assertAlmostEqual((f(z+h)-f(z-h))/(2*h),g(z),places=8)
                self.assertAlmostEqual((g(z+h)-g(z-h))/(2*h),curv,places=8)
                self.assertAlmostEqual(g(z),p-y,places=14)
            self.assertAlmostEqual((softplus(np.array(z+h),"stable")-softplus(np.array(z-h),"stable"))/(2*h),p,places=8)
    def test_softmax_jacobian(self):
        z=np.array([1.,2.,3.]); h=1e-5
        p=softmax(z,"shifted"); J=np.diag(p)-np.outer(p,p)
        approx=np.column_stack([(softmax(z+h*v,"shifted")-softmax(z-h*v,"shifted"))/(2*h) for v in np.eye(3)])
        np.testing.assert_allclose(J,approx,atol=1e-10,rtol=1e-8)
        np.testing.assert_allclose(softmax(z+1000,"shifted"),p,atol=1e-15)
        np.testing.assert_allclose(J@np.ones(3),0,atol=1e-15)
    def test_tail_and_naive_failure(self):
        with np.errstate(all="ignore"):
            z=np.array(1000.)
            self.assertTrue(np.isinf(softplus(z,"direct")))
            self.assertTrue(np.isnan(softmax(np.array([1000.,1001.,1002.]),"direct")).all())
            z=np.array(50.)
            self.assertEqual(bce(z,1.,"subtract"),0.)
            self.assertGreater(bce(z,1.,"stable"),0.)
    def test_training(self):
        with np.errstate(all="ignore"): rows=training()
        self.assertEqual(len(rows),100)
        full=[r for r in rows if r["forward"]==r["gradient"]=="stable"]
        self.assertEqual(sum(r["completed"] for r in full),25)
        self.assertTrue(all(r["last_finite_loss"]<r["initial_loss"] for r in full))

if __name__=="__main__": unittest.main(verbosity=2)
