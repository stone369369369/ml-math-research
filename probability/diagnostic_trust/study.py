"""Complete-epoch vision Transformer study with explicit optimizer ablations."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from probability.adaptive_krylov.study import DeepVision,adam_direction,put,armijo,read_records
from probability.lanczos_transformer.study import flat,hvp_operator
from probability.uncertainty_curvature.study import single_probe,data,batch,evaluate,csv_write,summary,save

ROOT=Path(__file__).resolve().parent
METHODS=('adamw','adamw_high','armijo_only','shampoo_graft','kfac_graft','trust_fixed','trust_diagnostic')
SEEDS=(91,92,93)


def inv_power(a,power,damping=.01):
    a=(a+a.T)/2; eig,U=torch.linalg.eigh(a); scale=max(float(eig.mean()),1e-12); eig=eig.clamp_min(0)+damping*scale+1e-12
    return (U*eig.pow(power))@U.T


class MatrixPreconditioner:
    """Shampoo matrix factors or K-FAC-style empirical token factors; Adam norm graft."""
    def __init__(self,model,method):
        self.method=method; self.state={}; self.handles=[]; self.activations={}; self.enabled=False; self.batch_size=1
        if method=='kfac_graft':
            for mod in model.modules():
                if isinstance(mod,nn.Linear): self.handles.append(mod.register_forward_hook(self.hook))

    def hook(self,mod,args,out):
        if not self.enabled or not out.requires_grad: return
        a=args[0].detach().reshape(-1,args[0].shape[-1]); ac=a.T@a/len(a)
        def backward(g):
            z=g.detach().reshape(-1,g.shape[-1])*self.batch_size; self.activations[id(mod.weight)]=(ac,z.T@z/len(z))
        out.register_hook(backward)

    def direction(self,params,grad,adam,theta,step):
        out=[]; i=0
        for p in params:
            n=p.numel(); g=grad[i:i+n].reshape_as(p); raw=adam[i:i+n].reshape_as(p); w=theta[i:i+n].reshape_as(p); i+=n
            if p.ndim!=2 or (self.method=='kfac_graft' and id(p) not in self.activations): out.append(raw.flatten()); continue
            if self.method=='shampoo_graft': L,R=g@g.T,g.T@g; power=-.25; rho=1.
            else:
                R,L=self.activations[id(p)]; power=-1.; rho=.95
            s=self.state.get(id(p))
            if s is None: s=[L.clone(),R.clone(),None,None]; self.state[id(p)]=s
            elif self.method=='shampoo_graft': s[0].add_(L); s[1].add_(R)
            else: s[0].mul_(rho).add_(L,alpha=1-rho); s[1].mul_(rho).add_(R,alpha=1-rho)
            if s[2] is None or step%20==0: s[2]=inv_power(s[0],power); s[3]=inv_power(s[1],power)
            z=s[2]@g@s[3]; target=raw-.01*w; norm=z.norm(); z=z*(target.norm()/norm.clamp_min(1e-15)) if norm>1e-15 else target
            out.append((z+.01*w).flatten())
        return torch.cat(out)

    def close(self):
        for h in self.handles: h.remove()


def quadratic_prediction(dot,curvature,alpha): return alpha*dot-.5*alpha*alpha*curvature


def trust_step(params,theta,g,d,loss0,objective,radius,rayleigh,max_trials=4):
    dot=float(g@d); fallback=dot<=0
    if fallback: d=g; dot=float(g@g)
    norm=float(d.norm()); k=rayleigh*norm**2; trials=0; last_error=0.; last_rho=0.; model_fallback=0
    for _ in range(max_trials):
        alpha=min(.012,radius/max(norm,1e-12))
        # One-dimensional minimizer of the approximate quadratic inside the radius.
        if k>0: alpha=min(alpha,dot/k)
        pred=quadratic_prediction(dot,k,alpha)
        if pred<=1e-14: pred=alpha*dot; model_fallback+=1
        put(params,theta-alpha*d); trials+=1
        with torch.no_grad(): after=float(objective())
        actual=loss0-after; last_rho=actual/max(pred,1e-14); last_error=abs(actual-pred)/max(abs(pred),1e-14)
        if np.isfinite(after) and actual>=0 and last_rho>=.1:
            if last_rho<.25: radius*=.5
            elif last_rho>.75 and alpha*norm>=.8*radius: radius=min(4.,radius*2)
            return dict(accepted=True,alpha=alpha,radius=max(radius,1e-6),rho=last_rho,error=last_error,predicted=pred,actual=actual,trials=trials,fallback=fallback,model_fallback=model_fallback)
        radius=max(1e-6,radius*.5)
    put(params,theta)
    return dict(accepted=False,alpha=0.,radius=radius,rho=last_rho,error=last_error,predicted=pred,actual=actual,trials=trials,fallback=fallback,model_fallback=model_fallback)


def interval_update(interval,error):
    if error>.5: return max(5,interval//2)
    if error<.1: return min(40,interval*2)
    return interval


def diagnostic(model,params,xb,yb,d):
    """Exact directional curvature on current minibatch; spectrum on its first 32 examples."""
    n,op=hvp_operator(F.cross_entropy(model(xb),yb),params); unit=d/d.norm().clamp_min(1e-12); rayleigh=float(unit@op(unit)); del op
    n,op=hvp_operator(F.cross_entropy(model(xb[:32]),yb[:32]),params); calls=0
    def mv(v):
        nonlocal calls
        calls+=1; return op(v)
    # deterministic Rademacher direction avoids leaking optimizer/batch RNG state
    rng=torch.Generator().manual_seed(77); q=(2*torch.randint(0,2,(n,),generator=rng)-1).double()/np.sqrt(n)
    a=single_probe(mv,q,6); del op,mv
    return rayleigh,a,calls+1


def run(ds,arrays,seed,method,epochs,depth,batch_size):
    x,y,xt,yt=arrays; rng=np.random.default_rng(seed); perm=rng.permutation(len(x)); train=perm[6000:]; val=perm[:2000]
    torch.manual_seed(seed); model=DeepVision(depth).double(); params=tuple(model.parameters()); theta=flat([p.detach() for p in params]); m=torch.zeros_like(theta); v=m.clone(); pre=MatrixPreconditioner(model,method) if method in ('shampoo_graft','kfac_graft') else None
    trust=method.startswith('trust'); radius=1.; rayleigh=0.; next_diag=0; interval=20; interval_used=20; last_diag=0; calls=trials=rejects=0; diagnostics=0.; rows=[]; step=0; start=time.perf_counter(); errors=[]; rhos=[]; rates=[]; model_fallbacks=0; fallbacks=0
    for epoch in range(epochs):
        order=rng.permutation(train)
        for offset in range(0,len(order),batch_size):
            ids=order[offset:offset+batch_size]; xb=batch(x,ids); yb=y[ids]
            if pre: pre.enabled=True; pre.batch_size=len(ids); pre.activations={}
            loss=F.cross_entropy(model(xb),yb); g=flat(torch.autograd.grad(loss,params)).detach(); theta=flat([p.detach() for p in params]); m,v,inv,d=adam_direction(g,theta,m,v,step+1)
            if pre: pre.enabled=False; d=pre.direction(params,g,d,theta,step)
            if method=='armijo_only':
                result=armijo(params,theta,g,d,float(loss.detach()),lambda:F.cross_entropy(model(xb),yb),.012); trials+=result['trials']; rejects+=not result['accepted']; fallbacks+=result['fallback']; rates.append(result['eta'])
            elif not trust:
                eta=.012 if method=='adamw_high' else .003; put(params,theta-eta*d); rates.append(eta)
            else:
                fresh=step>=next_diag
                if fresh:
                    t=time.perf_counter(); chosen=d if float(g@d)>0 else g; rayleigh,spec,ncalls=diagnostic(model,params,xb,yb,chosen); diagnostics+=time.perf_counter()-t; calls+=ncalls; last_diag=step; interval_used=interval; next_diag=step+interval
                result=trust_step(params,theta,g,d,float(loss.detach()),lambda:F.cross_entropy(model(xb),yb),radius,rayleigh); radius=result['radius']; trials+=result['trials']; rejects+=not result['accepted']; fallbacks+=result['fallback']; model_fallbacks+=result['model_fallback']; errors.append(result['error']); rhos.append(result['rho']); rates.append(result['alpha'])
                if fresh:
                    rows.append(dict(dataset=ds,seed=seed,method=method,kind='diagnostic',step=step,epoch=epoch+1,interval=interval_used,rayleigh=rayleigh,ritz_max=spec['top'],ritz_min=spec['bottom'],ritz_residual=spec['residual'],hvp_calls=ncalls,**result))
                if method=='trust_diagnostic':
                    # Change future probe frequency, not the learning rate, based on observed model errors.
                    if fresh: interval=interval_update(interval,result['error']); next_diag=step+interval
                    elif result['error']>.5 and step-last_diag>=5: interval=max(5,interval//2); next_diag=min(next_diag,step+1)
            step+=1
        rows.append(dict(dataset=ds,seed=seed,method=method,kind='validation',epoch=epoch+1,step=step,**evaluate(model,x,y,val)))
    if pre: pre.close()
    elapsed=time.perf_counter()-start; rows.append(dict(dataset=ds,seed=seed,method=method,kind='test',step=step,epoch=epochs,parameters=len(theta),depth=depth,examples=epochs*len(train),seconds=elapsed,diagnostic_seconds=diagnostics,hvp_calls=calls,line_trials=trials,rejected_steps=rejects,gradient_fallbacks=fallbacks,model_fallbacks=model_fallbacks,mean_lr=float(np.mean(rates)),mean_prediction_error=float(np.mean(errors)) if errors else None,mean_ratio=float(np.mean(rhos)) if rhos else None,**evaluate(model,xt,yt,np.arange(len(xt)))))
    return rows


def plot(s,raw):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,3,figsize=(13,8)); labels=list(METHODS)
    for row,ds in enumerate(('mnist','fashion')):
        rs=[next(r for r in s if r['dataset']==ds and r['method']==m) for m in labels]
        for axis,key in zip(ax[row],('accuracy','nll','seconds')):
            axis.bar(labels,[r[key] for r in rs],yerr=[r[key+'_sd'] for r in rs]); axis.tick_params(axis='x',rotation=30); axis.set(title=ds,ylabel=key); axis.grid(alpha=.2)
    fig.tight_layout(); save(fig,ROOT/'comparison.svg'); plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(14,4))
    for method in ('trust_fixed','trust_diagnostic'):
        rs=[r for r in raw if r['kind']=='diagnostic' and r['method']==method]; ax[0].scatter([r['ritz_max'] for r in rs],[r['error'] for r in rs],alpha=.5,label=method); ax[1].scatter([r['predicted'] for r in rs],[r['actual'] for r in rs],alpha=.5,label=method); ax[2].scatter([r['ritz_max'] for r in rs],[r['actual'] for r in rs],alpha=.5,label=method)
    ax[0].set(xlabel='Largest Ritz estimate (32 examples)',ylabel='Relative prediction error'); ax[1].set(xlabel='Predicted reduction',ylabel='Actual reduction'); ax[2].set(xlabel='Largest Ritz estimate (32 examples)',ylabel='Actual reduction')
    for a in ax: a.legend(); a.grid(alpha=.2)
    fig.tight_layout(); save(fig,ROOT/'diagnostics.svg'); plt.close(fig)


def group(task):
    ds,seed,path,epochs,depth,batch_size,methods=task; torch.set_num_threads(1); arrays=data(path,ds,False); rows=[]
    for method in methods:
        r=run(ds,arrays,seed,method,epochs,depth,batch_size); rows.extend(r); print(r[-1],flush=True)
    return rows


def correlations(rows):
    out=[]
    for ds in ('mnist','fashion'):
        for method in ('trust_fixed','trust_diagnostic'):
            r=[x for x in rows if x['kind']=='diagnostic' and x['dataset']==ds and x['method']==method]
            if len(r)<2: continue
            a=dict(dataset=ds,method=method,checkpoints=len(r))
            for x,y in (('ritz_max','error'),('ritz_max','actual'),('predicted','actual')):
                v,w=np.array([z[x] for z in r]),np.array([z[y] for z in r]); a[x+'_vs_'+y]=float(np.corrcoef(v,w)[0,1]) if v.std()>0 and w.std()>0 else None
            out.append(a)
    return out


def main():
    from concurrent.futures import ProcessPoolExecutor
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,required=True); p.add_argument('--download',action='store_true'); p.add_argument('--epochs',type=int,default=1); p.add_argument('--depth',type=int,default=4); p.add_argument('--batch-size',type=int,default=256); p.add_argument('--workers',type=int,default=1); p.add_argument('--append-controls',action='store_true'); a=p.parse_args(); torch.set_num_threads(1); rows=[]
    methods=METHODS
    if a.append_controls:
        old=json.loads((ROOT/'summary.json').read_text())
        if (old['epochs'],old['depth'],old['batch_size'],old['workers'])!=(a.epochs,a.depth,a.batch_size,a.workers): raise ValueError('Prior experiment protocol differs')
        methods=('adamw_high','armijo_only'); rows=[r for r in read_records(ROOT/'raw.csv') if r['method'] not in methods]
    if a.download:
        for ds in ('mnist','fashion'): data(a.data_dir,ds,True)
    tasks=[(ds,seed,a.data_dir,a.epochs,a.depth,a.batch_size,methods) for ds in ('mnist','fashion') for seed in SEEDS]
    if a.workers==1:
        for task in tasks: rows.extend(group(task))
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for result in pool.map(group,tasks): rows.extend(result)
    s=summary([r for r in rows if r['kind']=='test'],('dataset','method','kind')); csv_write(ROOT/'raw.csv',rows); (ROOT/'summary.json').write_text(json.dumps(dict(epochs=a.epochs,depth=a.depth,batch_size=a.batch_size,workers=a.workers,results=s,diagnostic_correlations=correlations(rows)),indent=2,allow_nan=False)+'\n'); plot(s,rows)


if __name__=='__main__': main()
