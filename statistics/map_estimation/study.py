"""Controlled MLE/MAP study: parameter risk, prior mismatch and generalization."""
import json
import csv
from pathlib import Path
import numpy as np


def beta_map(successes, n, center, strength):
    # Beta(1+s*m, 1+s*(1-m)); strength=0 recovers MLE.
    return (successes + strength * center) / (n + strength)


def risk(n, truth, sampling_variance, center, strength):
    bias = strength * (center-truth)/(n+strength)
    variance = n * sampling_variance/(n+strength)**2
    return bias, variance, bias**2 + variance


def normal_map(mean, n, center, noise_var, prior_precision):
    return (n*mean + noise_var*prior_precision*center)/(n+noise_var*prior_precision)


def parameter_experiments(seed=42, repeats=20000):
    rng = np.random.default_rng(seed)
    rows = []
    for distribution, truth, var, centers in [('bernoulli',.7,.21,(.2,.5,.7)), ('gaussian',2.,4.,(0.,1.,2.))]:
        for n in (5,20,100,1000):
            # Exact distribution of sufficient statistic (no simulation approximation).
            means = rng.binomial(n,truth,repeats)/n if distribution=='bernoulli' else rng.normal(truth,np.sqrt(var/n),repeats)
            mle_errors = (means-truth)**2
            for center in centers:
                for strength in (0.,2.,10.,50.):
                    estimates = beta_map(means*n,n,center,strength) if distribution=='bernoulli' else normal_map(means,n,center,var,strength/var)
                    bias, variance, mse = risk(n,truth,var,center,strength)
                    errors = (estimates-truth)**2
                    diff = errors-mle_errors
                    rows.append(dict(distribution=distribution,n=n,truth=truth,center=center,strength=strength,
                        bias=float(np.mean(estimates)-truth),variance=float(np.var(estimates)),mse=float(errors.mean()),
                        theoretical_bias=bias,theoretical_variance=variance,theoretical_mse=mse,
                        mse_mc_se=float(errors.std(ddof=1)/np.sqrt(repeats)),
                        paired_delta_mse=float(diff.mean()),paired_delta_se=float(diff.std(ddof=1)/np.sqrt(repeats))))
    return rows


def sigmoid(z):
    return np.exp(-np.logaddexp(0,-z))


def objective(X,y,w,alpha):
    z = X@w
    p = sigmoid(z)
    penalty = np.ones(w.size)
    penalty[0] = 0. # flat (unpenalized) intercept prior
    loss = np.sum(np.logaddexp(0,z)-y*z) + .5*alpha*np.sum(penalty*w*w)
    g = X.T@(p-y)+alpha*penalty*w
    H = X.T@((p*(1-p))[:,None]*X)+alpha*np.diag(penalty)
    return float(loss),g,H


def fit(X,y,alpha,max_iter=100,tol=1e-8):
    # Newton with backtracking; numerical damping affects step, not objective.
    w = np.zeros(X.shape[1])
    for k in range(max_iter):
        loss,g,H = objective(X,y,w,alpha)
        if np.linalg.norm(g,np.inf)/len(y) < tol:
            return w, bool(np.linalg.eigvalsh(H)[0]>1e-7), k
        step = np.linalg.solve(H+1e-10*np.eye(w.size),g)
        eta = 1.
        while eta > 1e-12:
            candidate = w-eta*step
            if objective(X,y,candidate,alpha)[0] <= loss-1e-4*eta*(g@step):
                break
            eta *= .5
        if eta <= 1e-12:
            break
        w = candidate
    return w,False,k+1


def metrics(X,y,w):
    z = X@w
    p = sigmoid(z)
    return dict(nll=float(np.mean(np.logaddexp(0,z)-y*z)),brier=float(np.mean((p-y)**2)),accuracy=float(np.mean((p>=.5)==y)))


def sample(rng,n,rho,w):
    features = rng.normal(size=(n,len(w)-1))
    shared = rng.normal(size=(n,1))
    features = np.sqrt(1-rho)*features+np.sqrt(rho)*shared
    X = np.column_stack((np.ones(n),features))
    return X,rng.binomial(1,sigmoid(X@w)).astype(float)


def logistic_experiments(seeds=40):
    rows=[]
    truth=np.array([.1,.6,-.5,.4,-.3,.2,0.,0.,0.])
    for rho in (0.,.9):
        for n in (60,200,1000):
            for seed in range(seeds):
                rng=np.random.default_rng(10000+seed)
                X,y=sample(rng,n,rho,truth)
                T,t=sample(rng,2000,rho,truth)
                if len(np.unique(y))<2:
                    raise RuntimeError('Flat intercept has no finite optimum for single-class data')
                for alpha in (0.,.1,1.,10.,100.):
                    w,converged,it=fit(X,y,alpha)
                    H=objective(X,y,w,alpha)[2]
                    eig=np.linalg.eigvalsh(H)
                    rows.append(dict(rho=rho,n=n,seed=seed,alpha=alpha,converged=converged,iterations=it,
                        weight_error=float(np.mean((w-truth)**2)),weight_norm=float(np.linalg.norm(w[1:])),
                        condition=float(eig[-1]/max(eig[0],1e-15)),train=metrics(X,y,w),test=metrics(T,t,w)))
    return rows


def summarize(rows):
    groups=[]
    for rho in (0.,.9):
        for n in (60,200,1000):
            baseline={r['seed']:r for r in rows if r['rho']==rho and r['n']==n and r['alpha']==0}
            for alpha in (0.,.1,1.,10.,100.):
                rs=[r for r in rows if r['rho']==rho and r['n']==n and r['alpha']==alpha]
                # Explicitly count failures; retain all returned iterates, not just successful fits.
                delta=np.array([r['test']['nll']-baseline[r['seed']]['test']['nll'] for r in rs])
                groups.append(dict(rho=rho,n=n,alpha=alpha,seeds=len(rs),converged=sum(r['converged'] for r in rs),
                    test_nll=float(np.mean([r['test']['nll'] for r in rs])),test_brier=float(np.mean([r['test']['brier'] for r in rs])),
                    accuracy=float(np.mean([r['test']['accuracy'] for r in rs])),train_nll=float(np.mean([r['train']['nll'] for r in rs])),
                    weight_mse=float(np.mean([r['weight_error'] for r in rs])),median_condition=float(np.median([r['condition'] for r in rs])),
                    paired_delta_nll=float(delta.mean()),paired_delta_se=float(delta.std(ddof=1)/np.sqrt(len(delta)))))
    return groups


def main():
    p=parameter_experiments()
    l=logistic_experiments()
    out=Path(__file__).parent
    result=dict(parameter=p,logistic_summary=summarize(l))
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    (out/'raw_logistic.json').write_text(json.dumps(l,separators=(',',':'))+'\n')
    for name, data in [('parameter_results.csv', p), ('logistic_summary.csv', result['logistic_summary'])]:
        with (out/name).open('w', newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print('Parameter conditions:',len(p),'Logistic fits:',len(l),'Converged:',sum(r['converged'] for r in l))
    for row in result['logistic_summary']:
        print(row['rho'],row['n'],row['alpha'],round(row['test_nll'],5),round(row['paired_delta_nll'],5),row['converged'])


if __name__=='__main__':
    main()
