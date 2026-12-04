import unittest
import numpy as np
from scipy.stats import binom
from study import intervals, metrics, N, Z


class IntervalTests(unittest.TestCase):
    def test_bounds_and_equivalence(self):
        for n in N:
            methods = intervals(n)
            np.testing.assert_allclose(methods['wald'], methods['hessian'], atol=1e-14)
            for lo, hi in methods.values():
                self.assertTrue(np.all((0 <= lo) & (lo <= hi) & (hi <= 1)))

    def test_boundary(self):
        for n in N:
            methods = intervals(n)
            self.assertAlmostEqual(methods['wilson'][1,0], Z**2/(n+Z**2))
            for name in ('wald','hessian','bootstrap_exact','logit_hessian'):
                np.testing.assert_array_equal(methods[name][:,0], [0,0])
                np.testing.assert_array_equal(methods[name][:,-1], [1,1])

    def test_exact_coverage_bound(self):
        for n in N:
            for p in (.01,.05,.1,.5,.9,.99):
                pmf = binom.pmf(np.arange(n+1),n,p)
                self.assertAlmostEqual(pmf.sum(),1)
                for name in ('wald','hessian','bootstrap_exact','logit_hessian'):
                    c, _ = metrics(*intervals(n)[name],p,pmf)
                    self.assertLessEqual(c,1-(1-p)**n-p**n+1e-12)

    def test_hessian_finite_difference(self):
        n,k=30,8; q=k/n; h=1e-5
        def f(p): return -k*np.log(p)-(n-k)*np.log1p(-p)
        numerical=(f(q+h)-2*f(q)+f(q-h))/h**2
        self.assertAlmostEqual(numerical/(n/(q*(1-q))),1,places=5)


if __name__ == '__main__': unittest.main()
