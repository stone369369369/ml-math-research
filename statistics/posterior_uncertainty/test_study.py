import unittest
import numpy as np
from study import objective,fit,reference,laplace_predict,ref_predict,features,sigmoid


class Tests(unittest.TestCase):
    def test_derivatives(self):
        X=features(np.random.default_rng(1),20,.9); y=np.arange(20)%2; w=np.array([.3,-.6]); e=1e-5
        _,g,H=objective(X,y,w,2.)
        gd=np.array([(objective(X,y,w+e*v,2.)[0]-objective(X,y,w-e*v,2.)[0])/(2*e) for v in np.eye(2)])
        Hd=np.column_stack([(objective(X,y,w+e*v,2.)[1]-objective(X,y,w-e*v,2.)[1])/(2*e) for v in np.eye(2)])
        np.testing.assert_allclose(g,gd,atol=1e-8); np.testing.assert_allclose(H,Hd,atol=1e-8)

    def test_prior_only(self):
        X=np.zeros((3,2)); y=np.array([1,0,1]); w,C,H=fit(X,y,2.)
        W,m,mean,cov=reference(X,y,2.,w,C,24)
        np.testing.assert_allclose(w,0); np.testing.assert_allclose(mean,0,atol=1e-12); np.testing.assert_allclose(cov,C,atol=1e-12)
        np.testing.assert_allclose(H@C,np.eye(2),atol=1e-12)
        T=np.array([[1.,0.],[0.,1.],[1.,1.]])
        p,v=laplace_predict(T,w,C); q,t=ref_predict(T,W,m)
        np.testing.assert_allclose(p,.5,atol=1e-12); np.testing.assert_allclose(p,q,atol=1e-12); np.testing.assert_allclose(v,t,atol=1e-8)

    def test_reference_resolution(self):
        rng=np.random.default_rng(5); X=features(rng,30,.98); y=rng.binomial(1,sigmoid(X@np.array([1.,-1.])))
        w,C,H=fit(X,y,2.); _,_,m,c=reference(X,y,2.,w,C,40); _,_,m2,c2=reference(X,y,2.,w,C,64)
        np.testing.assert_allclose(m,m2,atol=1e-6); np.testing.assert_allclose(c,c2,atol=1e-6)
        self.assertGreater(np.linalg.eigvalsh(C)[0],0)

    def test_total_variance(self):
        X=np.array([[1.,1.],[2.,-1.]])
        p,epi=laplace_predict(X,np.array([.3,.1]),np.eye(2))
        self.assertTrue(np.all(epi>=0)); self.assertTrue(np.all(epi<=p*(1-p)))


if __name__=='__main__': unittest.main()
