import unittest
import numpy as np
from study import make_problem, integrate, reference


class Tests(unittest.TestCase):
    def test_derivatives(self):
        eps=1e-5
        for name in ("quadratic","logistic","tanh"):
            loss,grad,hess,p,_=make_problem(name,2)
            I=np.eye(len(p))
            g_fd=np.array([(loss(p+eps*v)-loss(p-eps*v))/(2*eps) for v in I])
            H_fd=np.column_stack([(grad(p+eps*v)-grad(p-eps*v))/(2*eps) for v in I])
            np.testing.assert_allclose(grad(p),g_fd,rtol=1e-5,atol=1e-7)
            np.testing.assert_allclose(hess(p),H_fd,rtol=1e-5,atol=1e-7)
            np.testing.assert_allclose(hess(p),hess(p).T,atol=1e-12)

    def test_exact_quadratic(self):
        prob=make_problem("quadratic")
        ref=reference(prob,"quadratic")
        np.testing.assert_allclose(ref(0),[1,1])
        np.testing.assert_allclose(ref(3),np.exp([-3,-300]))
        h=.018
        result=integrate(prob,"fixed",fixed=h)
        self.assertTrue(result["complete"])
        self.assertTrue(np.all(np.diff(result["loss"])<=1e-10))
        self.assertFalse(integrate(prob,"fixed",fixed=.1)["complete"])

    def test_acceptance_and_cost(self):
        for name in ("quadratic","logistic","tanh"):
            for method in ("error_only","hybrid","hybrid_stale"):
                run=integrate(make_problem(name,0),method,refresh=5 if method=="hybrid_stale" else 1)
                self.assertTrue(run["complete"])
                self.assertEqual(run["grad_calls"],2*(run["steps"]+run["rejected"]))
                self.assertEqual(run["loss_calls"],run["steps"]+run["rejected"])
                self.assertTrue(np.all(np.diff(run["loss"])<=1e-10))
                self.assertTrue(np.all(run["step_sizes"]>0))
                self.assertAlmostEqual(run["t"][-1],make_problem(name)[4])
                if method=="hybrid":
                    self.assertEqual(run["hess_calls"],run["steps"])

    def test_tighter_tolerance_quadratic(self):
        prob=make_problem("quadratic"); exact=reference(prob,"quadratic")(3)
        coarse=integrate(prob,"hybrid",rtol=1e-2,atol=1e-5)
        fine=integrate(prob,"hybrid",rtol=1e-4,atol=1e-7)
        self.assertLess(np.linalg.norm(fine["p"][-1]-exact),np.linalg.norm(coarse["p"][-1]-exact))


if __name__=="__main__":
    unittest.main()
