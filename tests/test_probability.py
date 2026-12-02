import unittest
import numpy as np
import torch
from probability import numpy_models as nm, torch_models as tm


class ProbabilityTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(17)

    def check_grad(self,params,grads,objective):
        for key,array in params.items():
            for idx in np.ndindex(array.shape):
                old=array[idx]; h=1e-5
                array[idx]=old+h; a=objective()
                array[idx]=old-h; b=objective()
                array[idx]=old
                self.assertAlmostEqual(grads[key][idx],(a-b)/(2*h),places=6,msg=f'{key}{idx}')

    def test_bayes(self):
        x=np.array([[1,0],[1,1],[0,0],[0,1]],float); y=np.array([1,1,0,0])
        m=nm.NaiveBayes().fit(x,y)
        p=m.predict_proba(x)
        self.assertTrue(np.allclose(p[:,1],[.75,.75,.25,.25]))
        prior,probs=tm.naive_bayes(tm.tensor(x),torch.tensor(y))
        self.assertTrue(np.allclose(p,tm.nb_predict(tm.tensor(x),prior,probs).numpy()))

    def test_logistic_gradient_and_hessian(self):
        x=self.rng.normal(size=(8,3)); y=self.rng.integers(0,2,8).astype(float)
        m=nm.Logistic(3); m.w[:]=self.rng.normal(size=3)
        _,g=m.loss_grad(x,y,.1)
        self.check_grad({'w':m.w},{'w':g},lambda:m.loss_grad(x,y,.1)[0])
        w=tm.tensor(m.w,True); loss=tm.logistic(tm.tensor(x),tm.tensor(y),w,.1); loss.backward()
        self.assertTrue(np.allclose(g,w.grad.numpy()))
        h=torch.autograd.functional.hessian(lambda w:tm.logistic(tm.tensor(x),tm.tensor(y),w,.1),w)
        self.assertTrue(np.allclose(m.hessian(x,.1),h.numpy()))
        self.assertGreater(np.linalg.eigvalsh(m.hessian(x,.1)).min(),0)

    def test_attention_gradient_and_causality(self):
        m=nm.AttentionLM(4,3,self.rng); x=np.array([[0,1,2],[2,1,0]]); y=(x+1)%4
        loss,g,p=m.loss_grad(x,y)
        self.check_grad(m.params,g,lambda:m.loss_grad(x,y)[0])
        t={n:tm.tensor(v,True) for n,v in m.params.items()}; l=tm.lm_loss(torch.tensor(x),torch.tensor(y),t); l.backward()
        for n in g: self.assertTrue(np.allclose(g[n],t[n].grad.numpy(),atol=1e-9))
        x[:,2]=3
        self.assertTrue(np.allclose(p[:,:2],m.loss_grad(x,y)[2][:,:2]))

    def test_vae_gradient(self):
        m=nm.VAE(3,2,self.rng); x=self.rng.normal(size=(5,3)); eps=self.rng.normal(size=(5,2))
        loss,g,_,kl=m.loss_grad(x,eps,.3)
        self.check_grad(m.params,g,lambda:m.loss_grad(x,eps,.3)[0]); self.assertGreaterEqual(kl,0)
        t={n:tm.tensor(v,True) for n,v in m.params.items()}; l=tm.vae(tm.tensor(x),tm.tensor(eps),t,.3); l.backward()
        for n in g: self.assertTrue(np.allclose(g[n],t[n].grad.numpy(),atol=1e-9))

    def test_policy_gradient(self):
        x=self.rng.normal(size=(6,3)); w=self.rng.normal(size=(3,2)); a=np.array([0,1,0,1,1,0]); adv=np.array([1,-1,1,-1,1,-1.])
        for old in (None,np.array([.2,.8,.5,.3,.1,.7])):
            loss,g=nm.policy_gradient(w,x,a,adv,old)
            self.check_grad({'w':w},{'w':g},lambda:nm.policy_gradient(w,x,a,adv,old)[0])
            tw=tm.tensor(w,True); l=tm.policy(tw,tm.tensor(x),torch.tensor(a),tm.tensor(adv),None if old is None else tm.tensor(old)); l.backward()
            self.assertTrue(np.allclose(g,tw.grad.numpy()))


if __name__=='__main__': unittest.main()
