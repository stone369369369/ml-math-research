"""CPU research pilot: finite-sample coverage and curvature uncertainty."""
import json
import platform
import numpy as np
import scipy
from scipy.special import expit, softmax
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import binom, norm

Z = norm.ppf(.975)


def intervals(k, n):
    p = k / n
    w = Z * np.sqrt(p * (1-p) / n)
    d = 1 + Z**2/n
    c = (p + Z**2/(2*n))/d
    r = Z*np.sqrt(p*(1-p)/n + Z**2/(4*n*n))/d
    return {'wald': (p-w,p+w), 'wilson': (c-r,c+r)}


def exact_coverage():
    rows = []
    for n in (10,30,100,500,1000):
        k = np.arange(n+1)
        for p in (.01,.05,.1,.5,.9,.99):
            mass = binom.pmf(k,n,p)
            for method,(lo,hi) in intervals(k,n).items():
                rows.append(dict(n=n,p=p,method=method,coverage=float(mass@((lo<=p)&(p<=hi))),width=float(mass@(hi-lo))))
    return rows


def logits(kind, w, x):
    if kind == 'logistic':
        return w[0] + x @ w[1:]
    if kind == 'bnn':
        return w[0] + np.tanh(x @ w[1:5].reshape(2,2) + w[5:7]) @ w[7:9]
    # Single-head scalar-token self-attention, mean pooling, residual, binary head.
    q,k,v = x*w[0],x*w[1],x*w[2]
    a = softmax(q[:,:,None]*k[:,None,:],axis=-1)
    h = x + np.einsum('nij,nj->ni',a,v)
    return w[4] + w[3]*h.mean(axis=1)


def objective(kind,w,x,y,prior):
    z = logits(kind,w,x)
    return np.sum(np.logaddexp(0,z)-y*z) + .5*prior*(w@w)


def jac(f,w,h=1e-5):
    eye=np.eye(len(w))*h
    return np.stack([(f(w+e)-f(w-e))/(2*h) for e in eye],axis=-1)


def hessian(f,w,h=2e-4):
    a=jac(lambda v:jac(f,v),w,h)
    return (a+a.T)/2


def metrics(p,y):
    p=np.clip(p,1e-10,1-1e-10)
    bins=np.minimum((p*10).astype(int),9)
    ece=sum(np.mean(bins==i)*abs(p[bins==i].mean()-y[bins==i].mean()) for i in range(10) if np.any(bins==i))
    return dict(nll=float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))),brier=float(np.mean((p-y)**2)),ece=float(ece),accuracy=float(np.mean((p>=.5)==y)))


def training_trace(f,w,curvature,n,steps=25):
    losses=[float(f(w))]
    for _ in range(steps):
        g=jac(f,w)
        if curvature:
            top=np.linalg.eigvalsh(hessian(f,w))[-1]
            rate=1/max(top,1.)
        else:
            rate=4/n
        w=w-rate*g
        losses.append(float(f(w)))
    return dict(initial=losses[0],final=losses[-1],increases=int(np.sum(np.diff(losses)>1e-8)),losses=losses)


TRUE={'logistic':np.array([.2,1.1,-.8]),'bnn':np.array([.2,1.,-.7,.6,.8,.2,-.3,1.1,-.9]),'transformer':np.array([.8,1.1,.7,1.2,-.2])}


def trial(kind,n,seed):
    rng=np.random.default_rng(seed)
    truth=TRUE[kind]
    d=3 if kind=='transformer' else 2
    def data(size):
        x=rng.normal(size=(size,d)); p=expit(logits(kind,truth,x))
        return x,rng.binomial(1,p),p
    x,y,_=data(n); xc,yc,_=data(200); xt,yt,pt=data(400)
    prior=0. if kind=='logistic' else 1.
    f=lambda w:objective(kind,w,x,y,prior)
    initial=rng.normal(0,.3,len(truth))
    fit=minimize(f,initial,jac=lambda w:jac(f,w),method='BFGS',options={'gtol':1e-5,'maxiter':300})
    w=fit.x; H=hessian(f,w); eig,Q=np.linalg.eigh(H)
    grad=float(np.linalg.norm(jac(f,w)))
    row=dict(model=kind,n=n,seed=seed,prior_precision=prior,optimizer_success=bool(fit.success),gradient_norm=grad,eigenvalues=eig.tolist(),condition=float(eig[-1]/eig[0]) if eig[0]>0 else None,point=metrics(expit(logits(kind,w,xt)),yt))
    temp=minimize_scalar(lambda logt: objective_temperature(logits(kind,w,xc),yc,np.exp(logt)),bounds=(-3,3),method='bounded')
    row['temperature']=float(np.exp(temp.x));row['scaled']=metrics(expit(logits(kind,w,xt)/row['temperature']),yt)
    row['gd']=training_trace(f,initial.copy(),False,n); row['curvature_gd']=training_trace(f,initial.copy(),True,n)
    row['valid_laplace']=bool(eig[0]>1e-6 and grad<1e-3)
    if row['valid_laplace']:
        # Shared standard normals make the diagonal/damping ablations paired.
        eps=rng.normal(size=(600,len(w)))
        for name,cov in [('full',(Q/eig)@Q.T),('damped',(Q/(eig+1.))@Q.T),('diagonal',np.diag(1/np.diag(H)))]:
            draws=w+eps@np.linalg.cholesky(cov).T
            probs=np.array([expit(logits(kind,v,xt)) for v in draws]); lo,hi=np.quantile(probs,[.025,.975],axis=0)
            out=dict(metrics=metrics(probs.mean(axis=0),yt),probability_coverage=float(np.mean((lo<=pt)&(pt<=hi))),width=float(np.mean(hi-lo)),parameter_sd=np.sqrt(np.diag(cov)).tolist())
            if kind=='logistic':
                out['parameter_coverage']=((np.abs(w-truth)<=Z*np.sqrt(np.diag(cov)))).astype(int).tolist()
            row[name]=out
    return row


def objective_temperature(z,y,t):
    z=z/t
    return np.mean(np.logaddexp(0,z)-y*z)


def derivative_check():
    rng=np.random.default_rng(123); x=np.c_[np.ones(20),rng.normal(size=(20,2))]; y=rng.integers(0,2,20); w=np.array([.2,.3,-.1]); p=expit(x@w)
    f=lambda v:np.sum(np.logaddexp(0,x@v)-y*(x@v))
    g=x.T@(p-y); H=x.T@((p*(1-p))[:,None]*x)
    ge=float(np.max(np.abs(jac(f,w)-g))); he=float(np.max(np.abs(hessian(f,w)-H)))
    assert ge<1e-7 and he<1e-5,(ge,he)
    return dict(gradient_max_error=ge,hessian_max_error=he)


if __name__=='__main__':
    result=dict(environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),derivatives=derivative_check(),binomial=exact_coverage(),trials=[trial(kind,n,seed) for kind in TRUE for n in (40,200) for seed in range(12)])
    with open('results.json','w') as f: json.dump(result,f,indent=2,allow_nan=False)
    print('Completed',len(result['trials']),'trials; derivatives:',result['derivatives'])
