"""Controlled extensions; run from repository root. CPU only."""
from pathlib import Path
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from projects import regression, autodiff, hessian

OUT=Path(__file__).resolve().parent


def scaling(seed, standardized):
    rng=np.random.default_rng(seed)
    X=rng.normal(size=(256,2))*[1.,30.]
    y=X@np.array([2.,-.1])+rng.normal(0,.1,256)
    X=X/X.std(axis=0) if standardized else X
    H=X.T@X/len(y); opt=np.linalg.lstsq(X,y,rcond=None)[0]
    lr=1/np.linalg.eigvalsh(H)[-1] # same spectral learning-rate rule
    w=np.zeros(2); trace=[]; best=regression.loss_grad(X,y,opt)[0]
    for _ in range(300):
        l,g=regression.loss_grad(X,y,w); trace.append(max(l-best,1e-16)); w-=lr*g
    return trace, np.linalg.cond(H)


def adam(seed, corrected):
    rng=np.random.default_rng(seed); w=np.zeros(2); m=np.zeros(2); v=np.zeros(2); values=[]
    for t in range(1,301):
        g=np.array([1.,20.])*(w-[2.,-1.])+rng.normal(0,.1,2)
        m=.9*m+.1*g; v=.999*v+.001*g*g
        mh=m/(1-.9**t) if corrected else m
        vh=v/(1-.999**t) if corrected else v
        w-=.02*mh/(np.sqrt(vh)+1e-8)
        values.append(.5*np.sum(np.array([1.,20.])*(w-[2.,-1.])**2))
    return values


def adam_reference():
    # Algorithm 1: identical prescribed gradients, independent library implementation.
    p=torch.tensor([.2,-.3],dtype=torch.float64,requires_grad=True)
    opt=torch.optim.Adam([p],lr=.02,betas=(.9,.999),eps=1e-8)
    w=p.detach().numpy().copy(); m=np.zeros(2); v=np.zeros(2); errs=[]
    for t,g in enumerate(np.random.default_rng(42).normal(size=(100,2)),1):
        p.grad=torch.tensor(g,dtype=torch.float64); opt.step()
        m=.9*m+.1*g; v=.999*v+.001*g*g
        w-=.02*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        errs.append(float(np.max(np.abs(p.detach().numpy()-w))))
    assert max(errs)<1e-12
    return max(errs)


def diff_errors():
    eps=10.**np.arange(-12,-1); rng=np.random.default_rng(42); points=rng.normal(size=(100,2))
    ad=[]; fd=[]
    for a,b in points:
        x,y=autodiff.Value(a),autodiff.Value(b); autodiff.fn(x,y).backward()
        h=np.tanh(a*b+a); exact=(1-h*h)*(b+1)+2*(a-b)
        ad.append(abs(x.grad-exact))
        def f(x): return np.tanh(x*b+x)+(x-b)**2
        fd.append([abs((f(a+e)-f(a-e))/(2*e)-exact) for e in eps])
    return eps,np.median(fd,axis=0),max(ad)


def jac(depth,seed,skip,scaled):
    rng=np.random.default_rng(seed); h=rng.normal(size=16); J=np.eye(16); c=1/np.sqrt(depth) if scaled else 1.
    for _ in range(depth):
        W=rng.normal(size=(16,16))*.7/4; a=np.tanh(W@h); D=(1-a*a)[:,None]*W
        J=((np.eye(16) if skip else 0)+c*D)@J
        h=(h if skip else 0)+c*a
    return float(np.linalg.norm(J,2))


def newton(seed, use_newton):
    x=np.linspace(-2,2,81); y=1.5*np.tanh(1.2*x); w=np.random.default_rng(seed).uniform(.05,.4,2); trace=[]
    for _ in range(100):
        l,g,H=hessian.loss_grad_hessian(w,x,y); trace.append(max(l,1e-16))
        if use_newton:
            shift=max(0.,.01-np.linalg.eigvalsh(H)[0]); p=-np.linalg.solve(H+shift*np.eye(2),g)
        else: p=-g
        alpha=1.
        while alpha>1e-12 and hessian.loss_grad_hessian(w+alpha*p,x,y)[0]>l+1e-4*alpha*g@p: alpha*=.5
        if alpha<=1e-12: break
        w+=alpha*p
    return trace+[trace[-1]]*(100-len(trace))


def summarize(ax,curves,label):
    curves=np.array(curves); med=np.median(curves,axis=0); lo,hi=np.quantile(curves,[.25,.75],axis=0)
    ax.semilogy(med,label=label); ax.fill_between(np.arange(len(med)),lo,hi,alpha=.15)
    return {'median_final':float(med[-1]),'all_seed_final':curves[:,-1].tolist()}


def main():
    fig,axes=plt.subplots(2,3,figsize=(15,8)); ax=axes.ravel(); results={}
    results['scaling']={}
    for flag in [False,True]:
        runs=[scaling(s,flag) for s in range(10)]; label='standardized' if flag else 'raw'
        results['scaling'][label]=summarize(ax[0],[r[0] for r in runs],label)
        results['scaling'][label]['median_condition']=float(np.median([r[1] for r in runs]))
    ax[0].set(title='Feature scaling',ylabel='objective gap')
    results['adam']={str(flag):summarize(ax[1],[adam(s,flag) for s in range(10)],f'correction={flag}') for flag in [False,True]}
    results['adam']['reference_max_error']=adam_reference(); ax[1].set(title='Adam bias correction',ylabel='loss')
    eps,fd,ad=diff_errors(); ax[2].loglog(eps,fd,'o-',label='finite difference'); ax[2].axhline(max(ad,1e-16),label='max AD error'); ax[2].set(title='Derivative errors',xlabel='epsilon',ylabel='absolute error'); results['autodiff']={'eps':eps.tolist(),'median_fd_error':fd.tolist(),'max_ad_error':float(ad)}
    depths=[5,10,20,40,80]; results['jacobian']={}
    for skip in [False,True]:
        for scaled in [False,True]:
            label=f'skip={skip}, scaled={scaled}'; vals=np.array([[jac(d,s,skip,scaled) for s in range(10)] for d in depths]); med=np.median(vals,axis=1); ax[3].semilogy(depths,med,'o-',label=label); results['jacobian'][label]={'depths':depths,'median_norm':med.tolist(),'all_seeds':vals.tolist()}
    ax[3].set(title='2×2 Jacobian ablation',xlabel='depth',ylabel='spectral norm')
    results['newton']={str(flag):summarize(ax[4],[newton(s,flag) for s in range(10)],'damped Newton' if flag else 'GD') for flag in [False,True]}; ax[4].set(title='Curvature-aware optimization',ylabel='loss')
    for axis in ax[:5]: axis.legend(fontsize=8); axis.grid(alpha=.2)
    ax[5].axis('off'); ax[5].text(.05,.65,'10 paired seeds per comparison\n100 inputs for derivative checks\nAdam verified against PyTorch',fontsize=12)
    fig.tight_layout(); fig.savefig(OUT/'comparison.png',dpi=130); plt.close(fig)
    (OUT/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    print('All extension studies completed.')


if __name__=='__main__': main()
