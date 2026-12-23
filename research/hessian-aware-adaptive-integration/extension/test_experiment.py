import unittest
import numpy as np
from experiment import digits_problem, quadratic, reference, radau
from study import integrate

class Checks(unittest.TestCase):
    def test_digits_derivatives(self):
        for scale in (1,10):
            (loss,g,H,p,_),_,n,m=digits_problem(0,scale)
            eye=np.eye(len(p)); eps=1e-5
            fd=np.array([(loss(p+eps*v)-loss(p-eps*v))/(2*eps) for v in eye])
            fdH=np.column_stack([(g(p+eps*v)-g(p-eps*v))/(2*eps) for v in eye])
            np.testing.assert_allclose(g(p),fd,rtol=1e-5,atol=1e-7)
            np.testing.assert_allclose(H(p),fdH,rtol=1e-5,atol=2e-6)
            np.testing.assert_allclose(H(p),H(p).T,atol=1e-12)
            self.assertEqual(n+m,357)
    def test_quadratic(self):
        problem,exact=quadratic(100)
        for method in ("error_only","hybrid","hybrid_stale"):
            result=integrate(problem,method,refresh=5 if method=="hybrid_stale" else 1)
            self.assertTrue(result["complete"])
            self.assertLess(np.linalg.norm(result["p"][-1]-exact(2)),.01)
        imp=radau(problem,1e-3,1e-6)
        self.assertTrue(imp["complete"])
        self.assertLess(np.linalg.norm(imp["p"][-1]-exact(2)),1e-4)
    def test_references_and_preprocessing(self):
        a,ev,_,_=digits_problem(1,1)
        b,evb,_,_=digits_problem(1,10)
        # Matched initial logits by inverse feature/weight rescaling.
        np.testing.assert_allclose(ev(a[3]),evb(b[3]),atol=1e-12)
        ref,gap=reference(b)
        self.assertLess(gap,1e-8)
        self.assertTrue(np.isfinite(ref(4.)).all())
if __name__=="__main__":
    unittest.main()
