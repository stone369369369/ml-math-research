"""Five paired-seed experiments on feature dependence, calibration and curvature."""
import csv
import json
from pathlib import Path
import numpy as np
from probability.numpy_models import sigmoid

SEEDS = tuple(range(20))
ROOT = Path(__file__).resolve().parent


def entropy(p):
    if p in (0, 1):
        return 0.
    return -p*np.log(p)-(1-p)*np.log1p(-p)


def cmi(e):
    return entropy(.25+.5*e)-entropy(e)


def data(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, 6000)
    x = (rng.random((6000, 6)) < (.25+.5*y[:, None])).astype(float)
    return x,y,rng.random(x.shape)


def fit(x,y,alpha=1):
    c=np.eye(2)[y]; n=c.sum(0)
    return (c.T@x+alpha)/(n[:,None]+2*alpha), np.log((n[1]+1)/(n[0]+1))


def evidence(x,theta):
    return x*(np.log(theta[1])-np.log(theta[0]))+(1-x)*(np.log1p(-theta[1])-np.log1p(-theta[0]))


def metrics(z,y):
    p=sigmoid(z); pred=z>=0; conf=np.maximum(p,1-p); ok=pred==y
    # Stable BCE even for large absolute logits.
    nll=np.logaddexp(0,(1-2*y)*z).mean()
    bins=np.minimum((10*conf).astype(int),9)
    ece=sum(mask.mean()*abs(ok[mask].mean()-conf[mask].mean()) for i in range(10) if (mask:=bins==i).any())
    return dict(accuracy=ok.mean(),nll=nll,brier=((p-y)**2).mean(),ece=ece,confidence=conf.mean())


def objective(r,y,w,b=0.,lam=0.):
    z=r@w+b; p=sigmoid(z)
    loss=np.logaddexp(0,(1-2*y)*z).mean()+lam*(w@w)/2
    g=r.T@(p-y)/len(y)+lam*w
    h=r.T@((p*(1-p))[:,None]*r)/len(y)+lam*np.eye(len(w))
    return loss,g,h


def newton(r,y,b=0.,lam=.01):
    w=np.zeros(r.shape[1])
    for _ in range(60):
        loss,g,h=objective(r,y,w,b,lam)
        if np.linalg.norm(g)<1e-9: break
        direction=np.linalg.solve(h,g); step=1.
        while step>1e-8:
            candidate=w-step*direction
            if objective(r,y,candidate,b,lam)[0]<=loss-1e-4*step*(g@direction):
                w=candidate; break
            step *= .5
        else: break
    return w


def temperature(z,y):
    candidates=np.geomspace(.125,16,321)
    return min(candidates,key=lambda t:np.logaddexp(0,(1-2*y)*z/t).mean())


def spectrum(h):
    eig=np.linalg.eigvalsh(h); tol=1e-10*max(1.,eig[-1])
    rank=int((eig>tol).sum())
    return dict(min_eigenvalue=max(0.,eig[0]),max_eigenvalue=eig[-1],rank=rank,
                dimension=len(eig),condition=None if rank<len(eig) else eig[-1]/eig[0])


def experiments():
    rows=[]
    def add(exp,seed,setting,method,**kw):
        rows.append(dict(experiment=exp,seed=seed,setting=setting,method=method,**kw))
    for seed in SEEDS:
        x,y,noise=data(seed); tr=slice(0,1000); va=slice(1000,3000); te=slice(3000,None)
        for m in (1,2,4,8,16):
            a=np.tile(x,(1,m)); t,b=fit(a[tr],y[tr]); z=evidence(a[te],t).sum(1)+b
            add(1,seed,m,'NB',**metrics(z,y[te]))
        for e in (0.,.05,.1,.2,.3,.4,.5):
            a=np.c_[x,np.logical_xor(x,noise<e).astype(float)]; t,b=fit(a[tr],y[tr]); r=evidence(a[te],t)
            add(2,seed,e,'NB',cmi=cmi(e),**metrics(b+r.sum(1),y[te]))
            # At zero weights and zero intercept, D=I/4: isolate feature geometry.
            for lam in (0.,.001,.01,.1):
                _,_,h=objective(r,y[te],np.zeros(r.shape[1]),0.,lam)
                add(5,seed,e,str(lam),**spectrum(h))
        for n in (20,100,1000):
            for name,a in [('independent',x),('duplicate',np.tile(x,(1,4))),('correlated',np.c_[x,np.logical_xor(x,noise<.1)])]:
                t,b=fit(a[:n],y[:n]); add(3,seed,n,name,**metrics(evidence(a[te],t).sum(1)+b,y[te]))
            # Exact binomial moment formulas and independent Monte Carlo verification.
            rng=np.random.default_rng(10000+seed+n); truth=.75; counts=rng.binomial(n,truth,1000)
            for alpha in (0,1,5):
                est=(counts+alpha)/(n+2*alpha); bias=alpha*(1-2*truth)/(n+2*alpha); var=n*truth*(1-truth)/(n+2*alpha)**2
                add(3,seed,n,f'alpha={alpha}',bias=est.mean()-truth,variance=est.var(),mse=((est-truth)**2).mean(),theory_bias=bias,theory_variance=var,theory_mse=bias*bias+var)
        for name,a in [('independent',x),('duplicate',np.tile(x,(1,4))),('correlated',np.c_[x,np.logical_xor(x,noise<.1)])]:
            t,b=fit(a[tr],y[tr]); rv,rt=evidence(a[va],t),evidence(a[te],t); yv,yt=y[va],y[te]
            zval=b+rv.sum(1); ztest=b+rt.sum(1); temp=temperature(zval,yv)
            w=newton(rv,yv,b,.01)
            add(4,seed,name,'NB',**metrics(ztest,yt))
            add(4,seed,name,'temperature',temperature=temp,**metrics(ztest/temp,yt))
            add(4,seed,name,'weighted',weight_norm=np.linalg.norm(w),**metrics(b+rt@w,yt))
            # Known construction allows an oracle control: use only original features.
            add(4,seed,name,'oracle_original',**metrics(b+rt[:,:6].sum(1),yt))
    return rows


def summarize(rows):
    groups={}
    for r in rows: groups.setdefault((r['experiment'],r['setting'],r['method']),[]).append(r)
    summary=[]
    for (exp,setting,method),rs in groups.items():
        rec=dict(experiment=exp,setting=setting,method=method,seeds=len(rs))
        for key in rs[0]:
            if key in ('experiment','setting','method','seed'): continue
            values=[r[key] for r in rs if r[key] is not None]
            rec[key]=float(np.mean(values)) if values else None
            rec[key+'_sd']=float(np.std(values,ddof=1)) if len(values)>1 else None
        summary.append(rec)
    return summary


def plot(summary,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,3,figsize=(13,8))
    def line(ax,rows,key,label,xkey='setting'):
        ax.errorbar([r[xkey] for r in rows],[r[key] for r in rows],yerr=[r[key+'_sd'] for r in rows],marker='o',label=label)
    line(axs[0,0],[r for r in summary if r['experiment']==1],'nll','NB'); axs[0,0].set_xscale('log',base=2); axs[0,0].set(xlabel='Feature multiplicity',ylabel='NLL')
    line(axs[0,1],[r for r in summary if r['experiment']==2],'ece','NB','cmi'); axs[0,1].set(xlabel='Conditional mutual information (nats)',ylabel='ECE')
    for name in ('alpha=0','alpha=1','alpha=5'):
        line(axs[0,2],[r for r in summary if r['experiment']==3 and r['method']==name],'mse',name)
    axs[0,2].set_xscale('log'); axs[0,2].set_yscale('log'); axs[0,2].set(xlabel='Bernoulli observations',ylabel='Parameter MSE'); axs[0,2].legend()
    for name in ('independent','duplicate','correlated'):
        line(axs[1,0],[r for r in summary if r['experiment']==3 and r['method']==name],'nll',name)
    axs[1,0].set_xscale('log'); axs[1,0].set(xlabel='Training samples',ylabel='NLL'); axs[1,0].legend()
    for j,name in enumerate(('NB','temperature','weighted','oracle_original')):
        a=[r for r in summary if r['experiment']==4 and r['method']==name]; axs[1,1].bar(np.arange(3)+.19*j,[r['nll'] for r in a],width=.19,label=name)
    axs[1,1].set_xticks(np.arange(3)+.285,['independent','duplicate','correlated'],rotation=15); axs[1,1].set_ylabel('Test NLL'); axs[1,1].legend(fontsize=8)
    for lam in ('0.0','0.001','0.01','0.1'):
        line(axs[1,2],[r for r in summary if r['experiment']==5 and r['method']==lam],'min_eigenvalue',lam)
    axs[1,2].set(xlabel='Noise flip probability',ylabel='Smallest Hessian eigenvalue'); axs[1,2].legend(title='ridge')
    for ax in axs.flat: ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(path,metadata={'Date':None}); plt.close(fig)
    path.write_text('\n'.join(s.rstrip() for s in path.read_text().splitlines())+'\n')


def main():
    rows=experiments(); summary=summarize(rows)
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (ROOT/'raw.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,keys,lineterminator='\n'); writer.writeheader(); writer.writerows(rows)
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    plot(summary,ROOT/'comparison.svg')
    for r in summary:
        print(r['experiment'],r['setting'],r['method'],{k:round(v,5) if v is not None else None for k,v in r.items() if k in ('nll','ece','accuracy','mse','theory_mse','min_eigenvalue','condition','temperature')})


if __name__=='__main__': main()
