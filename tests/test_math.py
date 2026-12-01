import unittest
import numpy as np
from projects import regression, optimizers, autodiff, jacobian, hessian


class MathTests(unittest.TestCase):
    def test_regression(self):
        X=np.array([[1.,1.],[2.,1.],[3.,1.]]); y=np.array([3.,5.,7.])
        loss,g=regression.loss_grad(X,y,np.array([2.,1.])); self.assertEqual(loss,0); np.testing.assert_allclose(g,0)
    def test_optimizers(self):
        for method in ['SGD','Momentum','Adam']:
            h=optimizers.optimize(method,0); self.assertTrue(np.isfinite(h).all()); self.assertLess(h[-1],h[0])
    def test_shared_graph(self):
        x=autodiff.Value(3); z=x*x+x; z.backward(); self.assertEqual(x.grad,7); z.backward(); self.assertEqual(x.grad,7)
    def test_softmax(self):
        z=np.array([1.,2.,3.]); J=jacobian.softmax_jacobian(z); np.testing.assert_allclose(J.sum(axis=0),0,atol=1e-12); np.testing.assert_allclose(J,J.T)
    def test_hessian(self):
        x=np.linspace(-2,2,81); y=1.5*np.tanh(1.2*x); t=np.array([.15,.2]); _,g,H=hessian.loss_grad_hessian(t,x,y); eps=1e-5
        numerical=np.column_stack([(hessian.loss_grad_hessian(t+eps*v,x,y)[1]-hessian.loss_grad_hessian(t-eps*v,x,y)[1])/(2*eps) for v in np.eye(2)])
        np.testing.assert_allclose(H,numerical,atol=1e-8); self.assertLess(np.linalg.eigvalsh(H)[0],0)


if __name__=='__main__': unittest.main()
