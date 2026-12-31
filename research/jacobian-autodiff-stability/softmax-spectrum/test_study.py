import unittest
import numpy as np

from study import ANCHORS, ATOL, symmetric_prob, jacobian, jvp, theory, softmax, diagnostics


class SpectrumTests(unittest.TestCase):
    def test_anchor_values(self):
        for a, vals in zip(ANCHORS, [[0,1/3,1/3],[0,.25,.375],[0,.125,.28125],
                                      [0,.05,.135],[0,.005,.01485]]):
            np.testing.assert_allclose(np.linalg.eigvalsh(jacobian(symmetric_prob(a))),
                                       vals, atol=ATOL, rtol=0)

    def test_explicit_eigenvectors(self):
        for a in ANCHORS:
            j = jacobian(symmetric_prob(a))
            for v, lam in zip([np.ones(3), np.array([0,1,-1]), np.array([2,-1,-1])], theory(a)):
                np.testing.assert_allclose(j@v, lam*v, atol=ATOL, rtol=0)

    def test_general_k(self):
        for k in [3,5,10,32]:
            for a in [1/k,.5,.9,.99]:
                diagnostics(symmetric_prob(a,k), theory(a,k))

    def test_variance_identity(self):
        s = np.array([.6,.3,.1])
        v = np.array([2.,-3.,1.])
        self.assertAlmostEqual(float(v@jacobian(s)@v), float(s@((v-s@v)**2)))

    def test_shift_and_matrix_free(self):
        z = np.array([-2.,.2,1.])
        s = softmax(z)
        np.testing.assert_allclose(softmax(z+100), s, atol=ATOL)
        v = np.array([1.,-1.,2.])
        np.testing.assert_allclose(jacobian(s)@v,jvp(s,v), atol=ATOL)

    def test_peak_and_condition(self):
        self.assertGreater(theory(.5)[-1], theory(1/3)[-1])
        self.assertGreater(theory(.5)[-1], theory(.9)[-1])
        self.assertAlmostEqual(theory(.99)[-1]/theory(.99)[1], 3*.99)

    def test_asymmetry(self):
        j1 = jacobian(np.array([.75,.125,.125]))
        j2 = jacobian(np.array([.75,.2475,.0025]))
        self.assertGreater(np.linalg.eigvalsh(j2)[-1], np.linalg.eigvalsh(j1)[-1])


if __name__ == "__main__":
    unittest.main()
