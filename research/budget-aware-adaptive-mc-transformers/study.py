"""Budgeted Bayesian predictive integration. CPU-only, no dataset download."""
from pathlib import Path
import argparse, csv, heapq, json, platform
import numpy as np
from scipy.optimize import minimize
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def entropy(p):
    return -(p * np.log(np.clip(p, 1e-300, 1))).sum(axis=-1)

def layernorm(x):
    return (x-x.mean(-1, keepdims=True))/np.sqrt(x.var(-1, keepdims=True)+1e-5)

def encoder(images, seed=4):
    """Frozen, random ViT-style encoder: 16 patches, 2 heads, residual MLP.
    Flattened token readout, deliberately not a pretrained/full Bayesian ViT.
    """
    rng = np.random.default_rng(seed); d=12; heads=2
    patches = images.reshape(-1,4,2,4,2).transpose(0,1,3,2,4).reshape(-1,16,4)
    def weight(a,b): return rng.normal(size=(a,b))/np.sqrt(a)
    x = patches @ weight(4,d) + rng.normal(0,.3,(16,d))
    u = layernorm(x)
    q,k,v = [(u @ weight(d,d)).reshape(-1,16,heads,d//heads).transpose(0,2,1,3) for _ in range(3)]
    a = softmax(q @ k.transpose(0,1,3,2)/np.sqrt(d//heads)) @ v
    x = x + a.transpose(0,2,1,3).reshape(-1,16,d) @ weight(d,d)
    x = x + np.maximum(layernorm(x) @ weight(d,2*d),0) @ weight(2*d,d)
    return np.c_[layernorm(x).reshape(len(x),-1)/np.sqrt(16*d), np.ones(len(x))]

def fit_head(x,y, prior=1.):
    """MAP multinomial linear head; diagonal of exact Hessian of summed NLL + prior."""
    n,d=x.shape; K=10; Y=np.eye(K)[y]
    def obj(flat):
        w=flat.reshape(d,K); z=x@w; p=softmax(z)
        loss=-np.log(np.clip(p[np.arange(n),y],1e-300,1)).sum()+prior*np.sum(w*w)/2
        return loss, (x.T@(p-Y)+prior*w).ravel()
    fit=minimize(obj,np.zeros(d*K),jac=True,method='L-BFGS-B',options={'maxiter':500,'gtol':1e-7,'ftol':1e-12})
    w=fit.x.reshape(d,K); p=softmax(x@w)
    h=(x*x).T@(p*(1-p))+prior
    return w,1/h,{'success':bool(fit.success),'iterations':int(fit.nit),'gradient_max':float(np.max(np.abs(fit.jac))),'objective':float(fit.fun)}

def allocate(v, total, minimum=1):
    """Exact equal-cost integer solution of min sum(v_i/n_i), n_i>=minimum."""
    v=np.asarray(v,float); q=len(v)
    if q<1 or np.any(~np.isfinite(v)) or np.any(v<0) or minimum<1 or total<q*minimum:
        raise ValueError('infeasible/invalid variance or budget')
    n=np.full(q,minimum,dtype=int)
    heap=[(-a/(minimum*(minimum+1)),i) for i,a in enumerate(v)]
    heapq.heapify(heap)
    for _ in range(total-q*minimum):
        _,i=heapq.heappop(heap); n[i]+=1
        heapq.heappush(heap,(-v[i]/(n[i]*(n[i]+1)),i))
    return n

def uniform(q,total):
    if total<q: raise ValueError('infeasible budget')
    return np.full(q,total//q)+ (np.arange(q)<total%q)

def draws(rng,mu,sd,n):
    return softmax(mu+sd*rng.normal(size=(n,len(mu))))

def reference(mu,sd,seed=999,n=32768):
    rng=np.random.default_rng(seed); means=[]; vars=[]; ent=[]
    for a,b in zip(mu,sd):
        p=draws(rng,a,b,n); means.append(p.mean(0)); vars.append(p.var(0,ddof=1).sum()); ent.append(entropy(p).mean())
    return np.array(means),np.array(vars),np.array(ent)

def metrics(p, y):
    conf=p.max(1); correct=(p.argmax(1)==y); ece=0.
    for j in range(10):
        mask=(conf>=j/10)&((conf<(j+1)/10) if j<9 else (conf<=1))
        if mask.any(): ece+=mask.mean()*abs(correct[mask].mean()-conf[mask].mean())
    return {'accuracy':float(correct.mean()),'nll':float(-np.log(np.clip(p[np.arange(len(y)),y],1e-300,1)).mean()),'brier':float(np.sum((p-np.eye(p.shape[1])[y])**2,axis=1).mean()),'ece':float(ece)}

def run_once(mu,sd,ref,rv,re,labels,total,pilot,method,seed):
    Q=len(mu); rng=np.random.default_rng(seed); used=0
    if method in ('adaptive','split_uniform','entropy'):
        pi=[draws(rng,a,b,pilot) for a,b in zip(mu,sd)]; used=Q*pilot
        v=np.array([p.var(0,ddof=1).sum() for p in pi]); v=.9*v+.1*v.mean()+1e-12
        if method=='adaptive': n=allocate(v,total-used)
        elif method=='entropy': n=allocate(np.array([entropy(p.mean(0))**2 for p in pi]),total-used)
        else: n=uniform(Q,total-used)
    elif method=='oracle': n=allocate(rv,total)
    elif method=='delta':
        # J = diag(p)-pp^T; trace(J diag(sd^2) J^T) = sum_j sd_j^2 ||J[:,j]||^2.
        center=softmax(mu); jac=center[:,:,None]*(np.eye(center.shape[1])[None,:,:]-center[:,None,:])
        proxy=np.einsum('qij,qj->q',jac**2,sd**2)
        n=allocate(.9*proxy+.1*proxy.mean()+1e-12,total)
    else: n=uniform(Q,total)
    assert n.sum()+used==total
    # Independent estimation stage, shared random seed scheme across paired repeats.
    prod_rng=np.random.default_rng(seed+1000000)
    p=[]; eh=[]
    for a,b,k in zip(mu,sd,n):
        z=draws(prod_rng,a,b,int(k)); p.append(z.mean(0)); eh.append(entropy(z).mean())
    p=np.array(p); eh=np.array(eh)
    return {'mc_mse':float(np.mean(np.sum((p-ref)**2,axis=1))), 'conditional_risk':float(np.mean(rv/n)), 'mi_mae':float(np.mean(np.abs((entropy(p)-eh)-(entropy(ref)-re)))), 'min_n':int(n.min()), 'max_n':int(n.max()),'budget':int(n.sum()+used),**metrics(p,labels)}

def toy():
    # Two-class probability vectors (T,1-T), T = mean +/- amplitude with equal probability.
    # Exact covariance trace = 2 * amplitude**2. Total budgets include the pilot.
    amp=np.array([.01,.02,.05,.10,.18,.22]); mean=np.full(len(amp),.5); v=2*amp**2
    rows=[]
    for budget in (24,64):
      B=budget*len(v)
      for trial in range(200):
        rng=np.random.default_rng(3000+trial); m=4
        pilot=mean[:,None]+amp[:,None]*rng.choice([-1,1],size=(len(v),m))
        est=2*pilot.var(axis=1,ddof=1); est=.9*est+.1*est.mean()+1e-12
        for name,n in [('uniform',uniform(len(v),B)),('adaptive',allocate(est,B-m*len(v))),('oracle',allocate(v,B))]:
          rng2=np.random.default_rng(8000+trial)
          p=np.array([a+b*rng2.choice([-1,1],size=k).mean() for a,b,k in zip(mean,amp,n)])
          rows.append({'mean_budget':budget,'trial':trial,'method':name,'mc_mse':float(np.mean(2*(p-mean)**2)),'conditional_risk':float(np.mean(v/n))})
    return rows

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    a=argparse.ArgumentParser(); a.add_argument('--repeats',type=int,default=30); a.add_argument('--reference-draws',type=int,default=32768); args=a.parse_args()
    out=ROOT/'results'; out.mkdir(exist_ok=True)
    data=load_digits(); images=data.images/16.; y=data.target
    tr,te=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=42)
    # Stratified 180-query subset selected before inspecting results.
    te,_=train_test_split(te,train_size=180,stratify=y[te],random_state=43)
    x=encoder(images); w,var,fit=fit_head(x[tr],y[tr]); mu=x[te]@w; sd=np.sqrt((x[te]**2)@var)
    ref,rv,re=reference(mu,sd,n=args.reference_draws)
    rows=[]
    for b in (16,32,64):
      for t in range(args.repeats):
        for method in ('uniform','split_uniform','adaptive','entropy','delta','oracle'):
          rows.append({'mean_budget':b,'trial':t,'method':method,**run_once(mu,sd,ref,rv,re,y[te],b*len(te),4,method,202600+t)})
    write_csv(out/'digits_trials.csv',rows); write_csv(out/'toy_trials.csv',toy())
    summary=[]
    for b in (16,32,64):
      base=np.array([r['mc_mse'] for r in rows if r['mean_budget']==b and r['method']=='uniform'])
      for name in ('uniform','split_uniform','adaptive','entropy','delta','oracle'):
        subset=[r for r in rows if r['mean_budget']==b and r['method']==name]; err=np.array([r['mc_mse'] for r in subset]); diff=err-base
        summary.append({'mean_budget':b,'method':name,**{k:float(np.mean([r[k] for r in subset])) for k in ('mc_mse','conditional_risk','mi_mae','accuracy','nll','brier','ece')},'paired_difference':float(diff.mean()),'paired_mc_se':float(diff.std(ddof=1)/np.sqrt(len(diff))) if len(diff)>1 else 0.})
    write_csv(out/'digits_summary.csv',summary)
    sensitivity=[]
    for m in (2,4,8):
      for t in range(args.repeats):
        sensitivity.append({'pilot':m,'trial':t,**run_once(mu,sd,ref,rv,re,y[te],32*len(te),m,'adaptive',202600+t)})
    write_csv(out/'pilot_sensitivity.csv',sensitivity)
    meta={'train_n':len(tr),'queries':len(te),'reference_draws_per_query':args.reference_draws,'repeats':args.repeats,'fit':fit,'reference_metrics':metrics(ref,y[te]),'variance_trace_quantiles':np.quantile(rv,[0,.1,.5,.9,1]).tolist(),'reference_expected_mse':float(rv.mean()/args.reference_draws),'python':platform.python_version(),'numpy':np.__version__}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(10,4.2)); colors={'uniform':'#334155','split_uniform':'#94a3b8','adaptive':'#007e88','entropy':'#b45309','delta':'#15803d','oracle':'#7c3aed'}
    for name,c in colors.items():
      s=[r for r in summary if r['method']==name]
      axes[0].plot([r['mean_budget'] for r in s],[r['mc_mse'] for r in s],marker='o',label=name,color=c)
      axes[1].plot([r['mean_budget'] for r in s],[r['mi_mae'] for r in s],marker='o',label=name,color=c)
    for ax,title,yl in zip(axes,['Predictive integration error','Mutual-information error'],['Mean squared L2 error','Mean absolute error (nats)']):
      ax.set(xlabel='Total draws per query (pilot included)',ylabel=yl,title=title,xticks=[16,32,64]); ax.grid(alpha=.25); ax.spines[['top','right']].set_visible(False)
    axes[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(out/'budget_tradeoff.svg'); plt.close(fig)
    print(json.dumps(meta,indent=2)); print((out/'digits_summary.csv').read_text())

if __name__=='__main__': main()
