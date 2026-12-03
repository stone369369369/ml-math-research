"""Laplace posterior approximation versus adaptive quadrature for Bayesian logistic regression."""
import csv
from pathlib import Path
import numpy as np
from numpy.polynomial.hermite import hermgauss


def sigmoid(z):
    return np.exp(-np.logaddexp(0.,-z))


def objective(X,y,w,alpha):
    z=X@w; p=sigmoid(z)
    J=np.sum(np.logaddexp(0,z)-y*z)+alpha*(w@w)/2
    g=X.T@(p-y)+alpha*w
    H=X.T@((p*(1-p))[:,None]*X)+alpha*np.eye(w.size)
    return J,g,H


def fit(X,y,alpha):
    if alpha<=0: raise ValueError('A proper positive-precision Gaussian prior is required')
    w=np.zeros(X.shape[1])
    for _ in range(100):
        loss,g,H=objective(X,y,w,alpha)
        if np.linalg.norm(g,np.inf)/len(y)<1e-9:
            return w,np.linalg.solve(H,np.eye(w.size)),H
        step=np.linalg.solve(H,g); eta=1.
        while eta>1e-12:
            candidate=w-eta*step
            if objective(X,y,candidate,alpha)[0]<=loss-1e-4*eta*(g@step)+1e-13:
                w=candidate; break
            eta*=.5
        else: break
    raise RuntimeError('MAP solver did not converge')


def reference(X,y,alpha,w,C,order):
    """Tensor Gauss-Hermite quadrature using Laplace as change of variables.

    The normalized importance weights correct the Gaussian proposal to the
    actual unnormalized posterior; numerical integration only, not MCMC.
    """
    if X.shape[1]!=2: raise ValueError('Reference is intentionally two-dimensional')
    nodes,weights=hermgauss(order)
    u,v=np.meshgrid(nodes,nodes,indexing='ij')
    t=np.column_stack((u.ravel(),v.ravel()))*np.sqrt(2)
    W=w+t@np.linalg.cholesky(C).T
    z=X@W.T
    J=np.sum(np.logaddexp(0,z)-y[:,None]*z,axis=0)+alpha*np.sum(W*W,axis=1)/2
    logweight=np.log(np.outer(weights,weights).ravel())-J+np.sum(t*t,axis=1)/2
    mass=np.exp(logweight-logweight.max()); mass/=mass.sum()
    mean=mass@W; delta=W-mean
    cov=delta.T@(mass[:,None]*delta)
    return W,mass,mean,cov


def laplace_predict(X,w,C,order=40):
    nodes,weights=hermgauss(order)
    mu=X@w; v=np.einsum('ij,jk,ik->i',X,C,X)
    p=sigmoid(mu[:,None]+np.sqrt(2*np.maximum(v,0))[:,None]*nodes)
    mean=p@weights/np.sqrt(np.pi)
    second=(p*p)@weights/np.sqrt(np.pi)
    return mean,np.maximum(second-mean*mean,0)


def ref_predict(X,W,mass):
    p=sigmoid(X@W.T); mean=p@mass
    return mean,np.maximum((p*p)@mass-mean*mean,0)


def features(rng,n,rho):
    a,b=rng.normal(size=(2,n)); return np.column_stack((a,rho*a+np.sqrt(1-rho*rho)*b))


def score(y,p):
    p=np.clip(p,1e-12,1-1e-12)
    return float(np.mean(-y*np.log(p)-(1-y)*np.log1p(-p))),float(np.mean((y-p)**2))


def run(seeds=24):
    rows=[]; truth=np.array([1.4,-1.])
    for rho in (0.,.98):
        for n in (10,40,200):
            for seed in range(seeds):
                rng=np.random.default_rng(4200+seed)
                X=features(rng,n,rho); y=rng.binomial(1,sigmoid(X@truth))
                T=features(rng,256,rho); ty=rng.binomial(1,sigmoid(T@truth))
                for alpha in (.2,2.,10.):
                    w,C,H=fit(X,y,alpha)
                    W,m,mean,cov=reference(X,y,alpha,w,C,64)
                    W0,m0,mean0,cov0=reference(X,y,alpha,w,C,40)
                    lp,lv=laplace_predict(T,w,C)
                    rp,rv=ref_predict(T,W,m); rp0,_=ref_predict(T,W0,m0)
                    mp=sigmoid(T@w)
                    eig,Q=np.linalg.eigh(H)
                    # Eigen-directions are evaluated against the reference posterior covariance.
                    directional=np.diag(Q.T@cov@Q)
                    map_nll,map_brier=score(ty,mp); lap_nll,lap_brier=score(ty,lp); ref_nll,ref_brier=score(ty,rp)
                    rows.append(dict(rho=rho,n=n,alpha=alpha,seed=seed,map_nll=map_nll,lap_nll=lap_nll,ref_nll=ref_nll,
                        map_brier=map_brier,lap_brier=lap_brier,ref_brier=ref_brier,
                        mean_error=float(np.linalg.norm(mean-w)),cov_error=float(np.linalg.norm(C-cov)/np.linalg.norm(cov)),
                        quadrature_cov_error=float(np.linalg.norm(cov0-cov)/np.linalg.norm(cov)),
                        quadrature_mean_error=float(np.linalg.norm(mean0-mean)),quadrature_pred_error=float(np.mean(abs(rp-rp0))),
                        pred_error=float(np.mean(abs(lp-rp))),map_pred_error=float(np.mean(abs(mp-rp))),
                        lap_epistemic=float(lv.mean()),ref_epistemic=float(rv.mean()),
                        min_eig=float(eig[0]),max_eig=float(eig[-1]),lap_flat_variance=float(1/eig[0]),lap_steep_variance=float(1/eig[-1]),
                        ref_flat_variance=float(directional[0]),ref_steep_variance=float(directional[-1]),
                        lap_fixed_truth_coverage=float(np.mean(abs(truth-w)<=1.959964*np.sqrt(np.diag(C))))))
    return rows


def calibration(repeats=300):
    """Prior-predictive coverage: draw a new truth from the very prior being used."""
    rows=[]
    for n,rho,alpha in ((10,0.,.2),(10,.98,.2),(40,.98,2.),(200,.98,2.)):
        hits=[]; widths=[]
        rng=np.random.default_rng(9001)
        for _ in range(repeats):
            truth=rng.normal(size=2)/np.sqrt(alpha)
            X=features(rng,n,rho); y=rng.binomial(1,sigmoid(X@truth))
            w,C,_=fit(X,y,alpha)
            sd=np.sqrt(np.diag(C)); hits.append(abs(truth[0]-w[0])<=1.959964*sd[0]); widths.append(2*1.959964*sd[0])
        p=float(np.mean(hits))
        rows.append(dict(n=n,rho=rho,alpha=alpha,repeats=repeats,coverage=p,mc_se=float(np.sqrt(p*(1-p)/repeats)),mean_width=float(np.mean(widths))))
    return rows


def summarize(rows):
    result=[]
    for rho in (0.,.98):
        for n in (10,40,200):
            for alpha in (.2,2.,10.):
                r=[x for x in rows if (x['rho'],x['n'],x['alpha'])==(rho,n,alpha)]
                out=dict(rho=rho,n=n,alpha=alpha,seeds=len(r))
                for k in r[0]:
                    if k not in ('rho','n','alpha','seed'): out[k]=float(np.mean([x[k] for x in r]))
                out['max_quadrature_cov_error']=max(x['quadrature_cov_error'] for x in r)
                delta=np.array([x['lap_nll']-x['map_nll'] for x in r]); out['paired_delta_nll']=float(delta.mean()); out['paired_delta_se']=float(delta.std(ddof=1)/np.sqrt(len(delta)))
                result.append(out)
    return result


def write_csv(name,rows):
    with Path(__file__).with_name(name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


if __name__=='__main__':
    rows=run(); summary=summarize(rows); cal=calibration()
    write_csv('raw.csv',rows); write_csv('summary.csv',summary); write_csv('calibration.csv',cal)
    print('Replicate fits:',len(rows),'Prior-predictive fits:',sum(r['repeats'] for r in cal))
    for r in summary: print(r['rho'],r['n'],r['alpha'],*[round(r[k],6) for k in ('cov_error','max_quadrature_cov_error','pred_error','map_pred_error','paired_delta_nll','paired_delta_se')])
    print(cal)
