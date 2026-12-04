import numpy as np
import torch
import csv
from pathlib import Path
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent/'results'; OUT.mkdir(exist_ok=True)
def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def scalar():
    rng=np.random.default_rng(20261204); rows=[]
    for n in [5,10,20,50,100,200]:
        v=1/n
        for d in [0,.1,.25,.5,1,2]:
            x=rng.normal(0,np.sqrt(v),100000); a=10/(n+10); b=v/(v+np.maximum((x-d)**2-v,0)); o=v/(v+d*d)
            for method,z,theory in [('MLE',x,v),('MAP',(1-a)*x+a*d,(1-a)**2*v+a*a*d*d),('Adaptive',(1-b)*x+b*d,np.nan),('Oracle',(1-o)*x+o*d,v*d*d/(v+d*d))]:
                se=z*z; rows.append(dict(n=n,delta=d,method=method,bias=z.mean(),variance=z.var(),mse=se.mean(),mcse=se.std(ddof=1)/np.sqrt(len(z)),theory=theory,ratio=se.mean()/v))
    save('scalar.csv',rows)
    for method in ['MLE','MAP','Adaptive','Oracle']:
        r=[a['ratio'] for a in rows if a['method']==method]; print(method,'mean_ratio',np.mean(r),'worst_ratio',max(r))
        r=[a for a in rows if a['n']==10 and a['method']==method]; plt.plot([a['delta'] for a in r],[a['mse'] for a in r],marker='o',label=method)
    plt.xlabel('Prior error'); plt.ylabel('MSE (n=10)'); plt.legend(); plt.tight_layout(); plt.savefig(OUT/'scalar.png'); plt.close()
def neural():
    torch.set_num_threads(1); dtype=torch.float64; grid=torch.linspace(-1,1,401,dtype=dtype); truth=torch.sin(3*grid)
    def f(w,x): return torch.tanh(x[:,None]*w[:4]+w[4:8])@w[8:12]+w[12]
    rows=[]; preds={}
    for seed in range(12):
        for n in [16,64]:
            g=torch.Generator().manual_seed(1000+seed*100+n)
            x=2*torch.rand(n,generator=g,dtype=dtype)-1; y=torch.sin(3*x)+.25*torch.randn(n,generator=g,dtype=dtype)
            xv=2*torch.rand(32,generator=g,dtype=dtype)-1; yv=torch.sin(3*xv)+.25*torch.randn(32,generator=g,dtype=dtype)
            init=.3*torch.randn(13,generator=g,dtype=dtype)
            for lam in [0,.0001,.001,.01,.1]:
                w=init.clone().requires_grad_(); opt=torch.optim.Adam([w],lr=.03)
                def loss(z): return .5*((f(z,x)-y)**2).mean()
                for _ in range(250):
                    opt.zero_grad(); (loss(w)+.5*lam*(w@w)).backward(); opt.step()
                H=torch.autograd.functional.hessian(loss,w); eig=torch.linalg.eigvalsh(H).detach().numpy()
                J=torch.autograd.functional.jacobian(lambda z:f(z,x),w)
                res=(f(w,x)-y).detach(); Hr=torch.autograd.functional.hessian(lambda z:(res*f(z,x)).mean(),w)
                err=float((H-J.T@J/n-Hr).abs().max()); assert err<1e-9
                Hreg=torch.autograd.functional.hessian(lambda z:loss(z)+.5*lam*(z@z),w)
                assert torch.allclose(Hreg,H+lam*torch.eye(13,dtype=dtype),atol=1e-9)
                grad=float(torch.linalg.vector_norm(torch.autograd.functional.jacobian(loss,w)+lam*w).detach())
                with torch.no_grad():
                    p=f(w,grid); risk=float(((p-truth)**2).mean()); val=float(((f(w,xv)-yv)**2).mean())
                rows.append(dict(seed=seed,n=n,lam=lam,val=val,risk=risk,rho=max(abs(eig)),neg=np.mean(eig<-1e-8),grad=grad,hessian_error=err)); preds.setdefault((n,lam),[]).append(p.numpy())
    save('neural.csv',rows); vr=[]
    for (n,lam),p in preds.items():
        p=np.asarray(p); var=p.var(axis=0).mean(); bias=((p.mean(axis=0)-truth.numpy())**2).mean()
        vr.append(dict(n=n,lam=lam,predictive_variance=var,bias_squared=bias,risk=var+bias,mean_rho=np.mean([r['rho'] for r in rows if r['n']==n and r['lam']==lam])))
    save('prediction_variance.csv',vr)
    def features(r,extra):
        z=[1,r['val'],np.log10(r['lam']+1e-5),np.log2(r['n'])]; return z+[np.log(r['rho']+1e-12),r['neg']] if extra else z
    sel=[]
    for seed in range(12):
        train=[r for r in rows if r['seed']!=seed]; test=[r for r in rows if r['seed']==seed]
        coef=[np.linalg.lstsq([features(r,e) for r in train],[r['risk'] for r in train],rcond=None)[0] for e in [False,True]]
        for n in [16,64]:
            cand=[r for r in test if r['n']==n]; best=min(r['risk'] for r in cand)
            for method,score in [('Validation',lambda r:r['val']),('Baseline',lambda r:np.dot(features(r,False),coef[0])),('Spectral',lambda r:np.dot(features(r,True),coef[1]))]:
                r=min(cand,key=score); sel.append(dict(seed=seed,n=n,method=method,lam=r['lam'],risk=r['risk'],regret=r['risk']-best))
    save('selection.csv',sel)
    for method in ['Validation','Baseline','Spectral']:
        r=[a for a in sel if a['method']==method]; print(method,'risk',np.mean([a['risk'] for a in r]),'regret',np.mean([a['regret'] for a in r]))
    diff=np.array([np.mean([r['regret'] for r in sel if r['seed']==s and r['method']=='Spectral'])-np.mean([r['regret'] for r in sel if r['seed']==s and r['method']=='Baseline']) for s in range(12)])
    print('spectral-baseline paired mean',diff.mean(),'SE (descriptive)',diff.std(ddof=1)/np.sqrt(12)); print('max Hessian error',max(r['hessian_error'] for r in rows),'max objective grad',max(r['grad'] for r in rows))
    for n in [16,64]:
        r=[a for a in vr if a['n']==n]; plt.scatter([a['mean_rho'] for a in r],[a['predictive_variance'] for a in r],label=f'n={n}')
    plt.xlabel('Mean Hessian spectral radius'); plt.ylabel('Predictive variance'); plt.legend(); plt.tight_layout(); plt.savefig(OUT/'curvature.png'); plt.close()
if __name__=='__main__':
    scalar(); neural()
