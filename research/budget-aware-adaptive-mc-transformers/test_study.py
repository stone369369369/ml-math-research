import itertools, unittest
import numpy as np
from study import allocate, uniform, draws, softmax, entropy, encoder, toy

class TestStudy(unittest.TestCase):
    def test_integer_optimum(self):
        for v in ([1,4,9],[0,0,0],[.01,2,6],[3,3,3]):
            for B in range(3,15):
                n=allocate(v,B); self.assertEqual(n.sum(),B); self.assertTrue(np.all(n>=1))
                feasible=[np.sum(np.array(v)/a) for a in map(np.array,itertools.product(range(1,B-1),repeat=3)) if sum(a)==B]
                self.assertAlmostEqual(np.sum(np.array(v)/n),min(feasible),places=12)
    def test_uniform_and_validation(self):
        np.testing.assert_array_equal(uniform(3,10),[4,3,3])
        with self.assertRaises(ValueError): allocate([1,2,3],2)
        with self.assertRaises(ValueError): allocate([-1,0],3)
    def test_probability_and_attention(self):
        p=softmax(np.array([[1000.,999.,998.]])); self.assertAlmostEqual(p.sum(),1)
        self.assertAlmostEqual(float(entropy(np.array([.5,.5]))),np.log(2))
        x=encoder(np.ones((2,8,8))); self.assertEqual(x.shape,(2,193)); self.assertTrue(np.isfinite(x).all())
    def test_gaussian_projection(self):
        rng=np.random.default_rng(7); phi=np.array([1.,-2.]); mu=np.array([[.1,.3],[.4,-.2]]); variance=np.array([[.3,.7],[.1,.2]])
        w=mu+np.sqrt(variance)*rng.normal(size=(100000,2,2)); logits=np.einsum('d,sdk->sk',phi,w)
        np.testing.assert_allclose(logits.mean(0),phi@mu,atol=.015)
        np.testing.assert_allclose(logits.var(0),(phi**2)@variance,rtol=.025)
    def test_toy_expected_risk(self):
        rows=toy()
        for method in ['uniform','adaptive','oracle']:
            r=[t for t in rows if t['method']==method]; empirical=np.mean([x['mc_mse'] for x in r]); theory=np.mean([x['conditional_risk'] for x in r]); self.assertLess(abs(empirical-theory)/theory,.16)

if __name__=='__main__': unittest.main(verbosity=2)
