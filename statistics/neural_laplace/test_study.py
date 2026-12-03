import unittest
import numpy as np
from scipy.special import softmax
from study import B,Curvature,fit_head,dense_logits,spectral_logits,diagonal_logits,residual_logits,tail_fit,tail_queries,queries,optimal_subspace,subspace_logits,predict


class Tests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42); self.X=rng.normal(size=(30,4)); self.y=rng.integers(0,10,30); self.W=fit_head(self.X,self.y,2.); self.c=Curvature(self.X,self.W,2.); self.rng=rng

    def test_contrast_basis(self):
        np.testing.assert_allclose(B.T@B,np.eye(9),atol=1e-12); np.testing.assert_allclose(B.T@np.ones(10),0,atol=1e-12)

    def test_dense_hvp_finite_difference(self):
        v=self.rng.normal(size=self.c.d); H=self.c.dense(); np.testing.assert_allclose(self.c.H(v),H@v,atol=1e-10)
        def grad(w):
            z=self.X@w.reshape(9,-1).T@B.T; p=softmax(z,axis=1); p[np.arange(len(self.y)),self.y]-=1
            return ((p@B).T@self.X).ravel()+2*w
        w=self.W.ravel(); e=1e-5
        np.testing.assert_allclose(self.c.H(v),(grad(w+e*v)-grad(w-e*v))/(2*e),atol=1e-8)

    def test_cg_and_spectral(self):
        H=self.c.dense(); C=np.linalg.inv(H); Q=queries(self.X[:5],self.rng)
        np.testing.assert_allclose(self.c.reference_queries(Q),np.sum(Q*(Q@C),axis=1),rtol=1e-8)
        np.testing.assert_allclose(self.c.reference_covariances(self.X[:3]),dense_logits(self.X[:3],C),atol=1e-8)
        v,U=np.linalg.eigh(H-2*np.eye(len(H)))
        np.testing.assert_allclose(spectral_logits(self.X,v,U,2.,.5),dense_logits(self.X,C),atol=1e-10)
        np.testing.assert_allclose(residual_logits(self.X,self.c,v.clip(0),U),dense_logits(self.X,C),atol=1e-10)

    def test_subspace(self):
        C=np.linalg.inv(self.c.dense()); V=self.X[:3]; L=optimal_subspace(C,V,27)
        np.testing.assert_allclose(subspace_logits(V,L),dense_logits(V,C),atol=1e-10)

    def test_tail_and_predict(self):
        U=np.eye(36)[:,:2]; vals=np.array([8.,4.]); Q=self.rng.normal(size=(40,36)); C=np.diag([.1,1/6]+[.25]*34); ref=np.sum(Q*(Q@C),axis=1)
        t=tail_fit(Q,ref,vals,U,2.); self.assertAlmostEqual(t,.25); np.testing.assert_allclose(tail_queries(Q,vals,U,2.,t),ref,atol=1e-10)
        cov=diagonal_logits(self.X,np.ones(36)); p,e=predict(self.X,self.W,cov,self.rng.normal(size=(128,9)))
        np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-12); self.assertTrue(np.all(e>=0))


if __name__=='__main__': unittest.main()
