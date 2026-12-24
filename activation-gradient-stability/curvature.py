"""Full-parameter small-MLP Hessian and finite-difference matrix-free Lanczos validation."""
import itertools
from pathlib import Path
import argparse
import numpy as np
from research import ACTS,SEEDS,network,grads,csvwrite

def lanczos(hvp,n,seed,k=16):
    q=np.random.default_rng(seed).normal(size=n);q/=np.linalg.norm(q)
    Q=[];alpha=[];beta=[];prev=np.zeros(n);b=0.
    for i in range(min(n,k)):
        z=hvp(q)-b*prev;a=float(q@z);z-=a*q
        Q.append(q.copy())
        # Two-pass reorthogonalization to reduce numerical loss of orthogonality.
        for _ in range(2):
            for v in Q:z-=v*(v@z)
        alpha.append(a);b=np.linalg.norm(z)
        if b<1e-10 or i==min(n,k)-1:break
        beta.append(b);prev,q=q,z/b
    T=np.diag(alpha)+np.diag(beta,1)+np.diag(beta,-1)
    return np.linalg.eigvalsh(T)

def run():
    rows=[]
    for seed,depth,name in itertools.product(SEEDS,(2,8),ACTS):
        rng=np.random.default_rng(seed+200)
        x=rng.normal(size=(12,3));y=rng.integers(0,10,len(x))
        w,b=network(seed,3,4,depth,name,"xavier")
        # Nonzero small bias offset avoids exact ReLU kink at initialization.
        for c in b[:-1]:c[:]=rng.normal(scale=.03,size=c.shape)
        shapes=[v.shape for v in w+b];sizes=[v.size for v in w+b]
        theta=np.concatenate([v.ravel() for v in w+b])
        cuts=np.cumsum([0]+sizes)
        def gradient(t):
            par=[t[cuts[i]:cuts[i+1]].reshape(s) for i,s in enumerate(shapes)]
            _,gw,gb,*_=grads(x,y,par[:len(w)],par[len(w):],name)
            return np.concatenate([v.ravel() for v in gw+gb])
        def hvp(v):
            h=1e-5/max(np.linalg.norm(v),1e-30)
            return (gradient(theta+h*v)-gradient(theta-h*v))/(2*h)
        H=np.column_stack([hvp(v) for v in np.eye(len(theta))])
        asym=np.max(np.abs(H-H.T));H=(H+H.T)/2
        e=np.linalg.eigvalsh(H);r=lanczos(hvp,len(theta),seed,16)
        g=gradient(theta);rq=g@hvp(g)/(g@g)
        rows.append(dict(seed=seed,depth=depth,activation=name,n_parameters=len(theta),hessian_asymmetry=asym,
            lambda_min=e[0],lambda_max=e[-1],negative_eigen_share=np.mean(e< -1e-7),
            lambda_min_ritz=r[0],lambda_max_ritz=r[-1],max_eigen_abs_error=abs(r[-1]-e[-1]),gradient_rayleigh=rq))
    return rows

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("results"));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    r=run();csvwrite(a.out/"curvature.csv",r)
    print("Full-parameter Hessian runs:",len(r))
    for act in ACTS:
        s=[v for v in r if v["activation"]==act and v["depth"]==8]
        print(act,*[f"{np.mean([v[k] for v in s]):.5g}" for k in ("lambda_min","lambda_max","max_eigen_abs_error","negative_eigen_share","hessian_asymmetry")])
    print("max asymmetry:",max(v["hessian_asymmetry"] for v in r))
