import unittest
import numpy as np
from experiment import ACTS, activation, verification, dataset, init, evaluate

class MathTests(unittest.TestCase):
    def test_finite_differences(self):
        self.assertEqual(len(verification()),len(ACTS))
    def test_activation_derivatives(self):
        z=np.array([-1.2,-.2,.2,1.2])
        eps=1e-5
        for name in ACTS:
            a,da,dda=activation(z,name)
            ap,dap,_=activation(z+eps,name)
            am,dam,_=activation(z-eps,name)
            np.testing.assert_allclose((ap-am)/(2*eps),da,atol=1e-8)
            np.testing.assert_allclose((dap-dam)/(2*eps),dda,atol=1e-7)
    def test_indefinite_tanh_example(self):
        h=np.array([[.25,-.5],[-.5,0.]])
        self.assertLess(np.linalg.eigvalsh(h)[0],0)
        self.assertGreater(np.linalg.eigvalsh(h)[1],0)
    def test_hessian_decomposition(self):
        for task in ('moons','digits38'):
            x,y,*_=dataset(task)
            for name in ACTS:
                _,_,h,g,r,_=evaluate(init(x.shape[1],11),x,y,name,True)
                np.testing.assert_allclose(h,g+r,atol=1e-12)
                self.assertGreaterEqual(np.linalg.eigvalsh(g)[0],-1e-10)

if __name__=="__main__":
    unittest.main()
