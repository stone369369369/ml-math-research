import unittest
import numpy as np
from experiment import (
    scalar_chain, activate, derivative, mlp_forward, mlp_backward, probe_inputs,
    bce, scalar_rows, training_trial,
)

class GradientTests(unittest.TestCase):
    def test_centered_sigmoid(self):
        for n in (1,5,10,20,50,100):
            _, b, g = scalar_chain(n,"sigmoid",1.,0.)
            self.assertEqual(float(b[0]),0.)
            if n>1:
                self.assertEqual(float(b[1]),-.5)
            self.assertEqual(g, .25**n)

    def test_scalar_bound_and_sign(self):
        for z in (-30.,-5.,0.,3.,20.):
            d = derivative(np.array(z),activate(np.array(z),"sigmoid"),"sigmoid")
            self.assertGreater(float(d),0.)
            self.assertLessEqual(float(d),.25)
        _,_,g = scalar_chain(3,"sigmoid",-2.,0.)
        self.assertEqual(g,-.125)

    def test_relu_branches(self):
        self.assertEqual(scalar_chain(20,"relu",1.,1.)[-1],1.)
        self.assertEqual(scalar_chain(20,"relu",1.,-1.)[-1],0.)

    def test_precision_underflow(self):
        self.assertGreater(scalar_chain(100,"sigmoid",1.,0.,np.float64)[-1],0.)
        self.assertEqual(scalar_chain(100,"sigmoid",1.,0.,np.float32)[-1],0.)

    def test_directional_central_difference(self):
        x,q,base = probe_inputs(7, width=8, max_depth=3)
        weights = list(base)
        rng=np.random.default_rng(19)
        d=rng.normal(size=x.shape); d/=np.linalg.norm(d)
        for kind in ("sigmoid","tanh","relu"):
            hs,zs=mlp_forward(x,weights,kind)
            g,_=mlp_backward(hs,zs,weights,kind,q)
            def f(x): return float(np.sum(mlp_forward(x,weights,kind)[0][-1]*q))
            eps=1e-5
            actual=(f(x+eps*d)-f(x-eps*d))/(2*eps)
            self.assertAlmostEqual(actual,float(np.sum(g*d)),places=8)

    def test_parameter_directional_difference(self):
        x,q,base=probe_inputs(3,width=8,max_depth=3)
        weights=list(base)
        hs,zs=mlp_forward(x,weights,"tanh")
        _,gs=mlp_backward(hs,zs,weights,"tanh",q)
        direction=np.ones_like(weights[0]); direction/=np.linalg.norm(direction)
        def f(t):
            w=[weights[0]+t*direction,*weights[1:]]
            return float(np.sum(mlp_forward(x,w,"tanh")[0][-1]*q))
        eps=1e-5
        self.assertAlmostEqual((f(eps)-f(-eps))/(2*eps),float(np.sum(gs[0]*direction)),places=8)

    def test_stable_bce(self):
        self.assertEqual(bce(np.array([1000.,-1000.]), np.array([0.,1.])),1000.)
        self.assertTrue(np.isfinite(bce(np.array([-1000.,1000.]),np.array([0.,1.]))))

    def test_reproducible_training(self):
        a=training_trial(2,5,"tanh",1.,steps=10)
        b=training_trial(2,5,"tanh",1.,steps=10)
        self.assertEqual(a,b)
        self.assertLess(a[-1]["train_bce"],a[0]["train_bce"])

    def test_all_scalar_cases(self):
        self.assertEqual(len(scalar_rows()),42)

if __name__ == "__main__":
    unittest.main()
