import unittest
import numpy as np
from study import Curvature,fit,lanczos,low_rank_model,cg_variance,relative_error,predict,calibrated_tail


class Tests(unittest.TestCase):
    def test_hvp_and_cg(self):
        rng=np.random.default_rng(1); X=rng.normal(size=(40,12)); y=rng.integers(0,2,40); w=fit(X,y,2.)
        c=Curvature(X,w,2.); H=X.T@(c.s[:,None]*X)+2*np.eye(12); T=rng.normal(size=(5,12))
        np.testing.assert_allclose(c.precision(T[0]),H@T[0],atol=1e-12)
        true=np.sum(T*np.linalg.solve(H,T.T).T,axis=1)
        np.testing.assert_allclose(cg_variance(c,T),true,rtol=1e-8)

    def test_woodbury(self):
        rng=np.random.default_rng(2); X=rng.normal(size=(30,9)); w=np.zeros(9); c=Curvature(X,w,2.); T=rng.normal(size=(7,9))
        values,U=lanczos(c,4,2)
        for residual in ('prior','diagonal'):
            query,_=low_rank_model(2.,c.diag,values,U,residual)
            D=np.full(9,2.) if residual=='prior' else 2.+np.maximum(c.diag-(U*U)@values,0)
            H=np.diag(D)+(U*values)@U.T
            np.testing.assert_allclose(query(T),np.sum(T*np.linalg.solve(H,T.T).T,axis=1),atol=1e-10)

    def test_exact_full_rank_and_upper_bound(self):
        rng=np.random.default_rng(3); X=rng.normal(size=(30,9)); c=Curvature(X,np.zeros(9),2.)
        H=X.T@(c.s[:,None]*X); values,U=np.linalg.eigh(H); T=rng.normal(size=(7,9))
        true=np.sum(T*np.linalg.solve(H+2*np.eye(9),T.T).T,axis=1)
        for res in ('prior','diagonal'):
            q,_=low_rank_model(2.,c.diag,values,U,res); np.testing.assert_allclose(q(T),true,atol=1e-10)
        q,_=low_rank_model(2.,c.diag,values[-3:],U[:,-3:],'prior'); self.assertTrue(np.all(q(T)>=true-1e-12))

    def test_predict(self):
        T=np.eye(2); w=np.zeros(2); p,e=predict(T,w,np.ones(2)); np.testing.assert_allclose(p,.5,atol=1e-12); self.assertTrue(np.all((e>=0)&(e<=.25)))

    def test_calibrated_tail(self):
        rng=np.random.default_rng(9); U=np.eye(6)[:,:2]; values=np.array([8.,4.]); V=rng.normal(size=(20,6)); T=rng.normal(size=(10,6))
        C=np.diag([.1,1/6,.25,.25,.25,.25]); ref=np.sum(V*(V@C),axis=1)
        query,_=calibrated_tail(2.,values,U,V,ref)
        np.testing.assert_allclose(query(T),np.sum(T*(T@C),axis=1),atol=1e-12)


if __name__=='__main__': unittest.main()
