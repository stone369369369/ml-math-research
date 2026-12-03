import unittest
import torch
from torch.func import grad
from torch.nn import functional as F
from study import TinyViT,flat_function,GGN,exact_hvp,jacobian,curvature_factor,dual_reference,joint_reference,matrix_free_dual_diagnostic,helmert,lanczos,covariance,ella,faller


class Tests(unittest.TestCase):
    def setUp(self): torch.manual_seed(2); torch.set_num_threads(1)

    def test_hvp_ggn_transformer(self):
        model=TinyViT(1,4).double(); w,f=flat_function(model); X=torch.randn(2,1,16,16,dtype=w.dtype); y=torch.tensor([2,5]); v=torch.randn_like(w); alpha=2.
        loss=lambda z:F.cross_entropy(f(z,X),y,reduction='sum')+alpha*z.square().sum()/2
        g=grad(loss); h=exact_hvp(f,w,X,y,v,alpha); fd=(g(w+1e-5*v)-g(w-1e-5*v))/(2e-5)
        torch.testing.assert_close(h,fd,atol=2e-5,rtol=2e-4)
        op=GGN(f,w,X); J=jacobian(f,w,X); A=curvature_factor(J,op.p,1.)
        torch.testing.assert_close(op(v),A.T@(A@v),atol=1e-9,rtol=1e-7); self.assertGreaterEqual(float(v@op(v)),-1e-10)

    def test_dual_cg_and_covariance(self):
        model=TinyViT(1,4).double(); w,f=flat_function(model); X=torch.randn(2,1,16,16,dtype=w.dtype); op=GGN(f,w,X); J=jacobian(f,w,X); A=curvature_factor(J,op.p,1.); alpha=5.; B=helmert(w.device,w.dtype); Q=jacobian(f,w,X[:1],B)
        solve=dual_reference(A,alpha); ref=Q@solve(Q[0].T).T.unsqueeze(0).transpose(-2,-1)
        exact=torch.linalg.solve(A.T@A+alpha*torch.eye(w.numel(),dtype=w.dtype),Q[0].T); torch.testing.assert_close(solve(Q[0].T),exact,atol=1e-9,rtol=1e-7)
        c,_,_=joint_reference(op,Q,alpha,1e-8); torch.testing.assert_close(c,ref,atol=1e-7,rtol=1e-6)
        dual,j,v,_=matrix_free_dual_diagnostic(op,Q,alpha); torch.testing.assert_close(dual,ref,atol=1e-8,rtol=1e-7); self.assertEqual(j,v+len(Q.flatten(0,1)))
        e,U=torch.linalg.eigh(A.T@A); e=e.flip(0).clamp_min(0); U=U.flip(1); torch.testing.assert_close(covariance(Q,U,e,alpha,1/alpha),ref,atol=1e-8,rtol=1e-7)

    def test_krylov_early_stop(self):
        class Op:
            def __init__(self): self.w=torch.zeros(10,dtype=torch.float64); self.calls=0
            def __call__(self,v): self.calls+=1; return 2*v
        op=Op(); Q=torch.randn(2,3,10,dtype=torch.float64); ref=Q@Q.transpose(-2,-1)/5
        U,e,t,trace,_,calls=lanczos(op,Q,ref,Q,ref,3.,8,3,True,.1)
        self.assertEqual(calls,1); self.assertLess(trace[-1]['validation_error'],1e-10)

    def test_ella_and_faller(self):
        J=torch.randn(3,10,20,dtype=torch.float64); A=J.flatten(0,1); solve=dual_reference(A,2.); L=ella(J,A,2.,8,42); self.assertEqual(tuple(L.shape),(20,8)); Q=torch.randn(1,9,20,dtype=torch.float64); L=faller(Q,solve,9); torch.testing.assert_close((Q@L)@(Q@L).transpose(-2,-1),Q@solve(Q[0].T).unsqueeze(0),atol=1e-8,rtol=1e-7)


if __name__=='__main__': unittest.main()
