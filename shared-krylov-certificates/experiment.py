import numpy as np
import csv
from pathlib import Path

def run(seed, correlation, n=256, m=8, tol=1e-4):
    rng=np.random.default_rng(seed)
    d=np.geomspace(1,1000,n)
    A=lambda x: d[:,None]*x if x.ndim==2 else d*x
    g=rng.normal(size=n); g/=np.linalg.norm(g)
    B=correlation*g[:,None]+np.sqrt(1-correlation**2)*rng.normal(size=(n,m))/np.sqrt(n)
    B/=np.linalg.norm(B,axis=0)
    def cg(b,x,mode):
        r=b-A(x); p=r.copy(); rr=r@r; calls=1
        target=tol*(b@b)/d.max()
        for k in range(2000):
            rtrue=b-A(x); calls+=1
            q=rtrue@rtrue
            est=b@x+x@rtrue
            bound=np.linalg.norm(b)*np.sqrt(q) if mode=='linear' else q
            if bound<=target:
                assert abs(np.sum(b*b/d)-est)<=q+1e-12
                return calls,k
            ap=A(p); calls+=1
            step=rr/(p@ap); x=x+step*p; r=r-step*ap
            new=r@r; p=r+(new/rr)*p; rr=new
        raise RuntimeError('no convergence')
    Q=[]; AQ=[]; z=g.copy()
    for k in range(24):
        for _ in range(2):
            for q in Q: z-=q*(q@z)
        z/=np.linalg.norm(z); Q.append(z.copy()); az=A(z); AQ.append(az); z=az.copy()
    Q=np.column_stack(Q); AQ=np.column_stack(AQ)
    X=Q@np.linalg.solve(Q.T@AQ,Q.T@B)
    rows=[]
    for mode in ('linear','quadratic','shared'):
        results=[cg(B[:,j],X[:,j].copy() if mode=='shared' else np.zeros(n),mode) for j in range(m)]
        rows.append((seed,correlation,mode,sum(t[0] for t in results)+(24 if mode=='shared' else 0),sum(t[1] for t in results)))
    return rows

if __name__=='__main__':
    rows=[r for seed in range(10) for c in (0.,0.9,0.999) for r in run(seed,c)]
    with open(Path(__file__).with_name('results.csv'),'w') as f:
        w=csv.writer(f); w.writerow(['seed','correlation','method','operator_calls','cg_iterations']); w.writerows(rows)
    for c in (0.,0.9,0.999):
        for method in ('linear','quadratic','shared'):
            a=np.array([r[3] for r in rows if r[1]==c and r[2]==method]); print(c,method,a.mean(),a.std(ddof=1))
