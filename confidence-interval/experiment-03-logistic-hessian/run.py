import numpy as np
from scipy.special import expit
from scipy.stats import chi2
import csv
from pathlib import Path
from threadpoolctl import threadpool_limits

def fit(X,y,alpha=0):
    d=X.shape[1]; b=np.zeros(d); I=np.eye(d)
    def obj(b):
        z=X@b
        return np.sum(np.logaddexp(0,z)-y*z)+alpha*(b@b)/2
    for _ in range(60):
        p=expit(X@b); g=X.T@(p-y)+alpha*b; H=X.T@((p*(1-p))[:,None]*X)+alpha*I
        if np.linalg.norm(g,np.inf)<1e-8: break
        try: step=np.linalg.solve(H,g)
        except np.linalg.LinAlgError: return None
        t=1.; old=obj(b)
        while t>1e-8 and obj(b-t*step)>old-1e-4*t*(g@step): t*=.5
        b-=t*step
        if np.linalg.norm(b)>100: return None
    p=expit(X@b); H=X.T@((p*(1-p))[:,None]*X)+alpha*I
    e=np.linalg.eigvalsh(H)
    if np.linalg.norm(X.T@(p-y)+alpha*b,np.inf)>1e-6 or e[0]<1e-8: return None
    return b,H,e

def main():
    rng=np.random.default_rng(20261207); R=300; rows=[]
    for n in [100,300,1000]:
      for d in [2,10,50]:
       for rho in [0.,.5,.95]:
        beta=np.zeros(d); beta[:2]=[.7,-.7]; records={0:[],1:[]}
        for _ in range(R):
            X=np.sqrt(rho)*rng.normal(size=(n,1))+np.sqrt(1-rho)*rng.normal(size=(n,d)); y=rng.binomial(1,expit(X@beta))
            for alpha in records:
                f=fit(X,y,alpha)
                if f is None: continue
                b,H,e=f; C=np.linalg.solve(H,np.eye(d)); se=np.sqrt(np.diag(C)); delta=b-beta
                records[alpha].append([np.mean(np.abs(delta)<=1.95996398454*se),np.mean(2*1.95996398454*se),float(delta@H@delta<=chi2.ppf(.95,d)),e[0],e[-1]/e[0],np.mean(delta**2),np.abs(delta[0])<=1.95996398454*se[0]])
        for alpha,v in records.items():
            a=np.array(v); m=a.mean(axis=0) if len(a) else np.full(7,np.nan); se=a[:,0].std(ddof=1)/np.sqrt(len(a)) if len(a)>1 else np.nan
            rows.append([n,d,rho,alpha,R,len(a),*m,se,m[0]*len(a)/R if len(a) else 0])
    path=Path(__file__).with_name('results.csv')
    with path.open('w') as f:
        w=csv.writer(f);w.writerow('n,d,rho,alpha,reps,success,marginal_coverage,width,joint_coverage,min_eigenvalue,condition,mse,beta0_coverage,mc_se,coverage_with_failures_as_misses'.split(','));w.writerows(rows)
if __name__=='__main__':
    with threadpool_limits(limits=1): main()
