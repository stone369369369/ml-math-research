"""HVP, Lanczos/SLQ, and a real-data training pilot."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
SEEDS=(11,22,33)


def flat(tensors): return torch.cat([t.reshape(-1) for t in tensors])


def hvp_operator(loss,params):
    params=tuple(params)
    g=flat(torch.autograd.grad(loss,params,create_graph=True))
    def mv(v):
        return flat(torch.autograd.grad(g@v,params,retain_graph=True)).detach()
    return len(g),mv


def lanczos(mv,q,steps):
    """Symmetric Lanczos with twice-applied full reorthogonalization."""
    q=q/q.norm(); vectors=[]; alphas=[]; betas=[]; prev=torch.zeros_like(q); beta=0.
    for j in range(steps):
        vectors.append(q); v=mv(q)-beta*prev; alpha=q@v; v=v-alpha*q
        Q=torch.stack(vectors,dim=1)
        for _ in range(2): v=v-Q@(Q.T@v)
        alphas.append(alpha); b=v.norm()
        if j==steps-1 or b.item()<1e-12: break
        betas.append(b); prev,q,beta=q,v/b,b
    T=torch.diag(torch.stack(alphas))
    if betas:
        d=torch.stack(betas); T=T+torch.diag(d,1)+torch.diag(d,-1)
    values,U=torch.linalg.eigh(T); Q=torch.stack(vectors,dim=1)
    return values,U[0].square(),Q,U


def slq(mv,n,steps,probes,seed,dtype=torch.float64):
    rng=torch.Generator().manual_seed(seed); nodes=[]; weights=[]; rayleigh=[]
    for _ in range(probes):
        q=(2*torch.randint(0,2,(n,),generator=rng)-1).to(dtype); q=q/q.norm()
        vals,w,_,_=lanczos(mv,q,steps)
        nodes.extend(vals.tolist()); weights.extend((w/probes).tolist()); rayleigh.append(float(q@mv(q)))
    nodes=np.array(nodes); weights=np.array(weights)
    return dict(nodes=nodes.tolist(),weights=weights.tolist(),largest=float(nodes.max()),smallest=float(nodes.min()),trace=float(n*np.dot(nodes,weights)),hutchinson=float(n*np.mean(rayleigh)),negative_mass=float(weights[nodes< -1e-8].sum()))


class MultiHead(nn.Module):
    def __init__(self,d=16,heads=4,pool='flat'):
        super().__init__(); self.d=d; self.heads=heads; self.pool=pool
        self.patch=nn.Linear(4,d); self.pos=nn.Parameter(torch.randn(16,d)*.1)
        self.qkv=nn.Linear(d,3*d); self.proj=nn.Linear(d,d)
        self.norm1=nn.LayerNorm(d); self.norm2=nn.LayerNorm(d)
        self.ff=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d)); self.out=nn.Linear(d if pool=='mean' else 16*d,10)

    def forward(self,x):
        # Non-overlapping 2x2 image patches; manual attention supports double backward.
        x=x.reshape(-1,4,2,4,2).permute(0,1,3,2,4).reshape(-1,16,4)
        x=self.patch(x)+self.pos; b,t,d=x.shape; h=self.heads; k=d//h
        q,vk,v=self.qkv(x).reshape(b,t,3,h,k).permute(2,0,3,1,4)
        a=torch.softmax(q@vk.transpose(-1,-2)/k**.5,dim=-1)
        u=self.norm1(x+self.proj((a@v).transpose(1,2).reshape(b,t,d)))
        h=self.norm2(u+self.ff(u)); return self.out(h.mean(1) if self.pool=='mean' else h.flatten(1))


def dataset(seed):
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    data=load_digits(); x=data.images/16.; y=data.target
    tr,rest=train_test_split(np.arange(len(y)),test_size=.4,stratify=y,random_state=seed)
    va,te=train_test_split(rest,test_size=.5,stratify=y[rest],random_state=seed)
    return [(torch.tensor(x[i],dtype=torch.float64),torch.tensor(y[i])) for i in (tr,va,te)]


@torch.no_grad()
def evaluate(model,split):
    x,y=split; z=model(x); p=z.softmax(-1); conf,pred=p.max(-1); ok=pred==y; bins=torch.clamp((conf*10).long(),max=9)
    ece=sum(float(mask.double().mean()*(ok[mask].double().mean()-conf[mask].mean()).abs()) for i in range(10) if (mask:=bins==i).any())
    return dict(nll=float(F.cross_entropy(z,y)),accuracy=float(ok.double().mean()),ece=ece)


def run(seed,method,pool='flat'):
    (x,y),val,test=dataset(seed); torch.manual_seed(seed); model=MultiHead(pool=pool).double(); npar=sum(p.numel() for p in model.parameters())
    ceiling=.4 if pool=='mean' else .05; low=.05 if pool=='mean' else .005
    opt=torch.optim.SGD(model.parameters(),lr=ceiling); rng=np.random.default_rng(seed+100); probe=rng.choice(len(x),64,replace=False); rows=[]; densities=[]; lr=ceiling
    for step in range(201):
        if step%50==0:
            n,mv=hvp_operator(F.cross_entropy(model(x[probe]),y[probe]),model.parameters())
            comp=slq(mv,n,16,3,seed+200+step); del mv
            # Proposed local curvature cap; estimated Ritz max is not a certified upper bound.
            if method=='curvature_cap': lr=min(ceiling,1/max(comp['largest'],1e-6))
            elif method=='conservative': lr=low
            else: lr=ceiling
            for group in opt.param_groups: group['lr']=lr
            rows.append(dict(seed=seed,method=method,step=step,parameters=npar,lr=lr,largest=comp['largest'],smallest=comp['smallest'],trace=comp['trace'],negative_mass=comp['negative_mass'],lr_times_ritz=lr*comp['largest'],**evaluate(model,val)))
            densities.append(dict(seed=seed,method=method,step=step,nodes=comp['nodes'],weights=comp['weights']))
        if step==200: break
        batch=rng.integers(0,len(x),64); opt.zero_grad(); loss=F.cross_entropy(model(x[batch]),y[batch]); loss.backward(); opt.step()
    rows.append(dict(seed=seed,method=method,step='test',parameters=npar,**evaluate(model,test)))
    return rows,densities


def exact_check():
    from probability.transformer_geometry.study import TinyTransformer,variant,full_hessian
    torch.manual_seed(5); m=TinyTransformer().double(); x=torch.randint(0,2,(8,6)); y=torch.randint(0,2,(8,)).double(); x,pos=variant(x,'base')
    H=full_hessian(m,x,pos,y); eig=torch.linalg.eigvalsh(H); n,mv=hvp_operator(F.binary_cross_entropy_with_logits(m(x,pos),y),m.parameters()); v=torch.randn(n,dtype=torch.float64)
    err=float((mv(v)-H@v).norm()/(H@v).norm()); checks=[]
    for depth in (4,8,16,32):
        result=slq(mv,n,depth,6,123)
        checks.append(dict(depth=depth,largest=result['largest'],smallest=result['smallest'],trace=result['trace'],hutchinson=result['hutchinson']))
    return dict(parameters=n,hvp_relative_error=err,exact_min=float(eig[0]),exact_max=float(eig[-1]),exact_trace=float(eig.sum()),checks=checks)


def main():
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--mean-pool',action='store_true'); args=parser.parse_args()
    pool='mean' if args.mean_pool else 'flat'; seeds=SEEDS if args.mean_pool else (44,55,66)
    output=ROOT/'pilot_mean' if args.mean_pool else ROOT; output.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    torch.set_num_threads(1); check=exact_check(); rows=[]; densities=[]
    for seed in seeds:
        for method in ('fixed','conservative','curvature_cap'):
            r,d=run(seed,method,pool); rows.extend(r); densities.extend(d); print(seed,method,r[-1],flush=True)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (output/'raw.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,keys,lineterminator='\n'); writer.writeheader(); writer.writerows(rows)
    (output/'exact_check.json').write_text(json.dumps(check,indent=2)+'\n'); (output/'slq_nodes.json').write_text(json.dumps(densities,indent=2)+'\n')
    summary=[]
    for method in ('fixed','conservative','curvature_cap'):
        for step in (0,50,100,150,200,'test'):
            rs=[r for r in rows if r['method']==method and r['step']==step]; entry=dict(method=method,step=step)
            for k in rs[0]:
                if k in ('method','step','seed'): continue
                values=[r[k] for r in rs]; entry[k]=float(np.mean(values)); entry[k+'_sd']=float(np.std(values,ddof=1))
            summary.append(entry)
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    for ax,key in zip(axes.flat,('nll','accuracy','ece','largest','smallest','lr_times_ritz')):
        for method in ('fixed','conservative','curvature_cap'):
            r=[r for r in summary if r['method']==method and isinstance(r['step'],int)]; ax.errorbar([v['step'] for v in r],[v[key] for v in r],yerr=[v[key+'_sd'] for v in r],marker='o',label=method)
        ax.set(xlabel='SGD updates',ylabel=key); ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.tight_layout(); path=output/'dynamics.svg'; fig.savefig(path,metadata={'Date':None}); plt.close(fig); path.write_text('\n'.join(l.rstrip() for l in path.read_text().splitlines())+'\n')
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
    for ax,method in zip(axes,('fixed','conservative','curvature_cap')):
        rs=[r for r in densities if r['method']==method and r['seed']==seeds[0]]; bound=max(abs(v) for r in rs for v in r['nodes']); grid=np.linspace(-bound,bound,400); bandwidth=max(bound/80,.02)
        for r in (rs[0],rs[-1]):
            v=np.array(r['nodes']); w=np.array(r['weights']); density=np.exp(-.5*((grid[:,None]-v)/bandwidth)**2)@w/(bandwidth*np.sqrt(2*np.pi)); ax.plot(grid,density,label=f"step {r['step']}")
        ax.set(title=method,xlabel='Eigenvalue'); ax.legend(); ax.grid(alpha=.2)
    axes[0].set_ylabel('Smoothed SLQ density'); fig.tight_layout(); path=output/'density.svg'; fig.savefig(path,metadata={'Date':None}); plt.close(fig); path.write_text('\n'.join(l.rstrip() for l in path.read_text().splitlines())+'\n')
    print(json.dumps(check,indent=2)); print(*[r for r in summary if r['step']=='test'],sep='\n')


if __name__=='__main__': main()
