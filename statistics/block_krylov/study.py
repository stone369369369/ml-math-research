"""Block CG with rank-breakdown fallback and Galerkin recycling; CPU pilot."""
import torch
import time
import json
torch.set_default_dtype(torch.float64)

def cg(A,b,tol=1e-10,maxiter=500):
    x=torch.zeros_like(b); r=b.clone(); p=r.clone(); rr=r@r
    if rr.sqrt() <= tol*b.norm(): return x,0
    for k in range(maxiter):
        ap=A(p); a=rr/(p@ap); x=x+a*p; r=r-a*ap
        new=r@r
        if new.sqrt()<=tol*b.norm(): return x,k+1
        p=r+(new/rr)*p; rr=new
    return x,maxiter

def block_cg(A,B,X=None,tol=1e-10,maxiter=500):
    X=torch.zeros_like(B) if X is None else X.clone()
    R=B-A(X); P=R.clone(); G=R.T@R
    for k in range(maxiter):
        if (R.norm(dim=0)<=tol*B.norm(dim=0)).all(): return X,k,0
        AP=A(P); D=P.T@AP
        # Rank loss is expected as individual right-hand sides converge.
        if torch.linalg.cond(D)>1e12:
            cols=[]; count=0
            for j in range(B.shape[1]):
                dx,it=cg(A,R[:,j],tol=tol,maxiter=maxiter)
                cols.append(X[:,j]+dx); count+=it
            return torch.stack(cols,dim=1),k,count
        alpha=torch.linalg.solve(D,G)
        X=X+P@alpha; R=R-AP@alpha; Gn=R.T@R
        if (R.norm(dim=0)<=tol*B.norm(dim=0)).all(): return X,k+1,0
        P=R+P@torch.linalg.solve(G,Gn); G=Gn
    return X,maxiter,0

def recycle(A,B,U):
    Q=torch.linalg.qr(U,mode='reduced').Q
    return Q@torch.linalg.solve(Q.T@A(Q),Q.T@B)

def run(seed):
    torch.manual_seed(seed)
    n=64; Q=torch.linalg.qr(torch.randn(n,n)).Q
    H=(Q*torch.logspace(0,2,n))@Q.T
    A=lambda v:H@v
    w=torch.randn(n,requires_grad=True); v=torch.randn(n)
    f=(w@H@w)/2
    g=torch.autograd.grad(f,w,create_graph=True)[0]
    hv=torch.autograd.grad(g@v,w)[0]
    assert torch.allclose(hv,H@v,atol=1e-10)
    B=torch.randn(n,4); B2=B+0.01*torch.randn_like(B)
    X,k,fallback=block_cg(A,B)
    ref=torch.linalg.solve(H,B)
    assert torch.allclose(X,ref,rtol=1e-7,atol=1e-8)
    cold,ck,cf=block_cg(A,B2)
    warm,wk,wf=block_cg(A,B2,recycle(A,B2,X))
    assert torch.allclose(warm,cold,rtol=1e-7,atol=1e-8)
    return dict(seed=seed,hvp_error=float((hv-H@v).norm()),relative_error=float((X-ref).norm()/ref.norm()),block_steps=k,fallback_scalar_steps=fallback,cold_steps=ck,cold_fallback=cf,recycled_steps=wk,recycled_fallback=wf)
if __name__=='__main__':
    print(json.dumps([run(s) for s in range(5)],indent=2))
