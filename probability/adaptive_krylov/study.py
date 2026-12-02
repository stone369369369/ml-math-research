"""Adaptive Krylov allocation and AdamW-direction line search on two benchmarks."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from probability.lanczos_transformer.study import flat,hvp_operator
from probability.uncertainty_curvature.study import single_probe,aggregate,data,batch,evaluate,csv_write,summary,save

ROOT=Path(__file__).resolve().parent
METHODS=('adamw','adamw_high','armijo_only','fixed_krylov','adaptive_krylov')
SEEDS=(81,82,83)


class Counter:
    def __init__(self,mv): self.mv=mv; self.calls=0
    def __call__(self,v): self.calls+=1; return self.mv(v)


def estimate(mv,n,seed,adaptive,budget=54,tol=.03):
    """All recomputed products, including direct Ritz residuals, count against budget."""
    op=Counter(mv); gen=torch.Generator().manual_seed(seed)
    qs=[(2*torch.randint(0,2,(n,),generator=gen)-1).double()/np.sqrt(n) for _ in range(4)]
    depth=4 if adaptive else 16; count=2 if adaptive else 3
    if budget<count*(depth+1): raise ValueError('Budget too small for initial stage')
    ps=[single_probe(op,q,depth) for q in qs[:count]]; stages=1
    while True:
        a=aggregate(ps); scale=max(abs(a['top']),1e-8); rr=a['residual_max']/scale; spread=a['spread']/scale
        if not adaptive or (rr<=tol and spread<=tol): break
        if rr>tol and op.calls+count*(depth+5)<=budget and depth<16:
            depth+=4; ps=[single_probe(op,q,depth) for q in qs[:count]]
        elif count<4 and op.calls+depth+1<=budget:
            ps.append(single_probe(op,qs[count],depth)); count+=1
        else: break
        stages+=1
    return dict(**a,calls=op.calls,depth=depth,probes=count,stages=stages,relative_residual=rr,relative_spread=spread,resolved=bool(rr<=tol and spread<=tol))


class Block(nn.Module):
    def __init__(self,d=16,heads=4):
        super().__init__(); self.heads=heads; self.qkv=nn.Linear(d,3*d); self.proj=nn.Linear(d,d); self.n1=nn.LayerNorm(d); self.n2=nn.LayerNorm(d); self.ff=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
    def forward(self,x):
        b,t,d=x.shape; h=self.heads; k=d//h; q,key,v=self.qkv(x).reshape(b,t,3,h,k).permute(2,0,3,1,4)
        a=torch.softmax(q@key.transpose(-1,-2)/k**.5,dim=-1); u=self.n1(x+self.proj((a@v).transpose(1,2).reshape(b,t,d))); return self.n2(u+self.ff(u))


class DeepVision(nn.Module):
    def __init__(self,depth):
        super().__init__(); self.patch=nn.Linear(49,16); self.pos=nn.Parameter(torch.randn(16,16)*.1); self.blocks=nn.Sequential(*[Block() for _ in range(depth)]); self.head=nn.Linear(256,10)
    def forward(self,x):
        x=x.reshape(-1,4,7,4,7).permute(0,1,3,2,4).reshape(-1,16,49); return self.head(self.blocks(self.patch(x)+self.pos).flatten(1))


@torch.no_grad()
def put(params,vector):
    offset=0
    for p in params:
        p.copy_(vector[offset:offset+p.numel()].reshape_as(p)); offset+=p.numel()


def adam_direction(g,theta,m,v,t,decay=.01):
    m=.9*m+.1*g; v=.999*v+.001*g.square(); inv=1/((v/(1-.999**t)).sqrt()+1e-8)
    return m,v,inv,m/(1-.9**t)*inv+decay*theta


def armijo(params,theta,g,d,loss0,objective,initial,max_trials=8,c=1e-4):
    """Armijo on the same deterministic minibatch loss; restore on rejection."""
    dot=float(g@d); fallback=dot<=0 or not np.isfinite(dot)
    if fallback: d=g; dot=float(g@g)
    eta=initial
    for j in range(max_trials):
        put(params,theta-eta*d)
        with torch.no_grad(): loss=float(objective())
        if np.isfinite(loss) and loss<=loss0-c*eta*dot:
            return dict(eta=eta,trials=j+1,accepted=True,fallback=fallback,loss_after=loss)
        eta*=.5
    put(params,theta)
    return dict(eta=0.,trials=max_trials,accepted=False,fallback=fallback,loss_after=loss0)


def candidate(result):
    # Spectral estimate guides the first trial only; unresolved estimates use the base step.
    return min(.012,1.5/max(result['proxy'],1e-8)) if result['resolved'] else .003


def benchmark():
    from probability.transformer_geometry.study import TinyTransformer,variant,full_hessian
    torch.manual_seed(29); m=TinyTransformer().double(); x=torch.randint(0,2,(16,6)); y=torch.randint(0,2,(16,)).double(); x,p=variant(x,'base'); H=full_hessian(m,x,p,y); n,mv=hvp_operator(F.binary_cross_entropy_with_logits(m(x,p),y),m.parameters()); rows=[]
    # A controlled diagonal preconditioner gives a known transformed spectrum.
    scale=torch.linspace(.5,2.,n,dtype=torch.float64).sqrt(); exact=float(torch.linalg.eigvalsh(scale[:,None]*H*scale[None,:])[-1]); op=lambda v:scale*mv(scale*v)
    for seed in range(12):
        for method in ('fixed_krylov','adaptive_krylov'):
            a=estimate(op,n,seed,method=='adaptive_krylov'); rows.append(dict(seed=seed,method=method,exact=exact,error=abs(exact-a['top']),**a))
    return rows


def run(dataset,arrays,seed,depth,method,steps):
    x,y,xt,yt=arrays; rng=np.random.default_rng(seed); perm=rng.permutation(len(x)); train=perm[6000:]; val=perm[:2000]; probe=rng.choice(train,32,replace=False)
    torch.manual_seed(seed); model=DeepVision(depth).double(); params=tuple(model.parameters()); theta=flat([p.detach() for p in params]); m=torch.zeros_like(theta); v=m.clone()
    rows=[]; starts=.003 if method=='adamw' else .012; count=trials=rejects=fallbacks=0; diagnostic=0.; start=time.perf_counter(); accepted_eta=[]; probecount=0
    for step in range(steps):
        ids=rng.choice(train,64,replace=False); xb=batch(x,ids); yb=y[ids]; loss=F.cross_entropy(model(xb),yb); g=flat(torch.autograd.grad(loss,params)).detach(); theta=flat([p.detach() for p in params]); m,v,inv,d=adam_direction(g,theta,m,v,step+1)
        if method in ('fixed_krylov','adaptive_krylov') and step in (0,steps//2):
            t=time.perf_counter(); n,mv=hvp_operator(F.cross_entropy(model(batch(x,probe)),y[probe]),params); scale=inv.sqrt(); transformed=lambda q:scale*mv(scale*q)
            result=estimate(transformed,n,seed+2000+step,method=='adaptive_krylov'); del transformed,mv; diagnostic+=time.perf_counter()-t; count+=result['calls']; probecount+=1; starts=candidate(result)
            result=dict(result); result['krylov_depth']=result.pop('depth')
            rows.append(dict(dataset=dataset,depth=depth,seed=seed,method=method,step=step,kind='spectrum',start_lr=starts,**result))
        if method in ('adamw','adamw_high'):
            eta=.003 if method=='adamw' else .012
            put(params,theta-eta*d); accepted_eta.append(eta)
        else:
            a=armijo(params,theta,g,d,float(loss.detach()),lambda:F.cross_entropy(model(xb),yb),starts); trials+=a['trials']; rejects+=not a['accepted']; fallbacks+=a['fallback']; accepted_eta.append(a['eta'])
        if step+1 in (steps//2,steps):
            rows.append(dict(dataset=dataset,depth=depth,seed=seed,method=method,step=step+1,kind='validation',**evaluate(model,x,y,val)))
    elapsed=time.perf_counter()-start
    rows.append(dict(dataset=dataset,depth=depth,seed=seed,method=method,step='test',kind='test',parameters=len(theta),hvp_calls=count,line_trials=trials,rejected_steps=rejects,fallback_steps=fallbacks,mean_lr=float(np.mean(accepted_eta)),seconds=elapsed,diagnostic_seconds=diagnostic,spectral_checkpoints=probecount,**evaluate(model,xt,yt,np.arange(len(xt)))))
    return rows


def plot(bench,results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,4)); labels=[r['method'] for r in bench]; ax[0].bar(labels,[r['calls'] for r in bench]); ax[0].set_ylabel('HVP count'); ax[1].bar(labels,[r['error'] for r in bench]); ax[1].set_ylabel('Absolute largest Ritz error'); ax[1].set_yscale('log'); fig.tight_layout(); save(fig,ROOT/'exact_budget.svg'); plt.close(fig)
    fig,ax=plt.subplots(2,3,figsize=(13,8)); methods=list(METHODS)
    for row,ds in enumerate(('mnist','fashion')):
        for depth,j in ((1,0),(3,1)):
            rr=[next(r for r in results if r['dataset']==ds and r['depth']==depth and r['method']==m) for m in methods]
            for axis,key in zip(ax[row],('accuracy','nll','seconds')):
                axis.bar(np.arange(len(methods))+.35*j,[r[key] for r in rr],width=.35,label=f'{depth} blocks',yerr=[r[key+'_sd'] for r in rr]); axis.set_xticks(np.arange(len(methods))+.175,methods,rotation=25); axis.set(title=ds,ylabel=key); axis.legend(fontsize=8)
    fig.tight_layout(); save(fig,ROOT/'comparison.svg'); plt.close(fig)


def read_records(path):
    import csv
    def parse(v):
        if v in ('True','False'): return v=='True'
        try: return json.loads(v)
        except (ValueError,TypeError): return v
    with path.open() as f: return [{k:parse(v) for k,v in r.items() if v!=''} for r in csv.DictReader(f)]


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,required=True); p.add_argument('--download',action='store_true'); p.add_argument('--steps',type=int,default=80); p.add_argument('--append-high',action='store_true'); a=p.parse_args(); torch.set_num_threads(1)
    bench=benchmark(); rows=read_records(ROOT/'training_raw.csv') if a.append_high else []
    if a.append_high:
        if json.loads((ROOT/'summary.json').read_text())['steps']!=a.steps: raise ValueError('Update budgets differ')
        rows=[r for r in rows if r['method']!='adamw_high']
    for ds in ('mnist','fashion'):
        arrays=data(a.data_dir,ds,a.download)
        for depth in (1,3):
            for seed in SEEDS:
                for method in (('adamw_high',) if a.append_high else METHODS):
                    r=run(ds,arrays,seed,depth,method,a.steps); rows.extend(r); print(r[-1],flush=True)
    bs=summary(bench,('method',)); ts=summary([r for r in rows if r['kind']=='test'],('dataset','depth','method','kind','step'))
    csv_write(ROOT/'budget_raw.csv',bench); csv_write(ROOT/'training_raw.csv',rows); (ROOT/'summary.json').write_text(json.dumps(dict(steps=a.steps,benchmark=bs,training=ts),indent=2,allow_nan=False)+'\n'); plot(bs,ts)
    print(json.dumps(dict(benchmark=bs,training=ts),indent=2))


if __name__=='__main__': main()
