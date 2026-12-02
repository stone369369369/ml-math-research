"""Reproducible sequence-classification pilots with exact small-model Hessians."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.func import functional_call, hessian
from probability.dependence.study import metrics, temperature

ROOT=Path(__file__).resolve().parent
SEEDS=(11,22,33,44,55)


class TinyTransformer(nn.Module):
    """One bidirectional attention head, residuals, MLP, and mean pooling."""
    def __init__(self,d=4):
        super().__init__()
        self.token=nn.Embedding(2,d)
        self.position=nn.Embedding(6,d)
        self.q=nn.Linear(d,d,bias=False)
        self.k=nn.Linear(d,d,bias=False)
        self.v=nn.Linear(d,d,bias=False)
        self.ff1=nn.Linear(d,2*d)
        self.ff2=nn.Linear(2*d,d)
        self.head=nn.Linear(d,1)

    def representation(self,x,pos):
        h=self.token(x)+self.position(pos)
        q,k,v=self.q(h),self.k(h),self.v(h)
        a=torch.softmax(q@k.transpose(-1,-2)/q.shape[-1]**.5,dim=-1)
        u=F.layer_norm(h+a@v,(h.shape[-1],))
        h=F.layer_norm(u+self.ff2(torch.tanh(self.ff1(u))),(u.shape[-1],))
        return h.mean(1),a

    def forward(self,x,pos):
        return self.head(self.representation(x,pos)[0]).flatten()


def generate(seed):
    rng=np.random.default_rng(seed)
    y=rng.integers(0,2,1800)
    # Unequal feature informativeness makes selective replication meaningful.
    strengths=np.array([.12,.18,.22,.25,.30,.33])
    x=(rng.random((len(y),6))<(.5+(2*y[:,None]-1)*strengths)).astype(np.int64)
    return torch.tensor(x),torch.tensor(y,dtype=torch.float64)


def variant(x,kind,m=1):
    pos=torch.arange(6)
    if kind=='uniform': pos=pos.repeat(m)
    elif kind=='selective': pos=torch.cat((pos,torch.zeros(m-1,dtype=torch.long)))
    elif kind!='base': raise ValueError(kind)
    return x[:,pos],pos


def analytic_readout_hessian(h,z):
    # Include the intercept, and freeze every upstream feature.
    r=torch.cat((h,torch.ones((len(h),1),dtype=h.dtype)),dim=1)
    p=z.sigmoid(); return r.T@((p*(1-p))[:,None]*r)/len(h)


def stats(eig):
    e=np.asarray(eig); tol=1e-8*max(1.,np.abs(e).max()); positive=e[e>tol]
    return dict(min_eigenvalue=float(e[0]),max_eigenvalue=float(e[-1]),negative=int((e< -tol).sum()),zero=int((np.abs(e)<=tol).sum()),dimension=len(e),positive_condition=None if len(positive)==0 else float(positive[-1]/positive[0]))


def full_hessian(model,x,pos,y):
    params=dict(model.named_parameters()); names=list(params); shapes=[p.shape for p in params.values()]; sizes=[p.numel() for p in params.values()]
    flat=torch.cat([p.detach().flatten() for p in params.values()])
    def loss(w):
        p={name:part.reshape(shape) for name,part,shape in zip(names,w.split(sizes),shapes)}
        return F.binary_cross_entropy_with_logits(functional_call(model,p,(x,pos)),y)
    h=hessian(loss)(flat).detach(); return (h+h.T)/2


@torch.no_grad()
def attention_metrics(model,x,pos):
    h,a=model.representation(x,pos)
    # Aggregate each key's attention into original position identity.
    c=F.one_hot(pos,6).to(a.dtype); group=a@c
    entropy=-(group*group.clamp_min(1e-30).log()).sum(-1).mean()
    raw=-(a*a.clamp_min(1e-30).log()).sum(-1).mean()
    singular=torch.linalg.svdvals(h-h.mean(0)); mass=singular.square(); mass=mass/mass.sum().clamp_min(1e-30)
    effective_rank=torch.exp(-(mass*mass.clamp_min(1e-30).log()).sum())
    first_mass=group[...,0].mean()
    return h,dict(group_entropy=float(entropy),raw_entropy=float(raw),effective_rank=float(effective_rank),first_key_mass=float(first_mass))


def train(model,x,y,kind,seed):
    opt=torch.optim.Adam(model.parameters(),lr=.025); rng=np.random.default_rng(1000+seed); trajectory=[]
    for step in range(121):
        if step%20==0:
            with torch.no_grad():
                xb,pos=variant(x[600:1000],kind,4); z=model(xb,pos)
                trajectory.append((step,*[float(metrics(z.numpy(),y[600:1000].numpy())[k]) for k in ('nll','accuracy')]))
        if step==120: break
        idx=rng.integers(0,600,64); xb,pos=variant(x[idx],kind,4)
        opt.zero_grad(); loss=F.binary_cross_entropy_with_logits(model(xb,pos),y[idx]); loss.backward(); opt.step()
    return trajectory


def experiments():
    rows=[]
    spectra=[]
    def add(exp,seed,setting,method,**kw): rows.append(dict(experiment=exp,seed=seed,setting=setting,method=method,**kw))
    for seed in SEEDS:
        x,y=generate(seed)
        for kind in ('base','selective'):
            torch.manual_seed(seed); model=TinyTransformer().double()
            xi,pos=variant(x[600:632],kind,4)
            initial=full_hessian(model,xi,pos,y[600:632]); eig=torch.linalg.eigvalsh(initial).numpy(); add(5,seed,kind,'init',**stats(eig)); spectra.append(dict(seed=seed,kind=kind,stage='init',eigenvalues=eig.tolist()))
            curve=train(model,x,y,kind,seed)
            for step,nll,acc in curve: add(4,seed,step,kind,nll=nll,accuracy=acc)
            end=full_hessian(model,xi,pos,y[600:632]); eig=torch.linalg.eigvalsh(end).numpy(); add(5,seed,kind,'trained',**stats(eig)); spectra.append(dict(seed=seed,kind=kind,stage='trained',eigenvalues=eig.tolist()))
            xt,pt=variant(x[1000:],kind,4)
            with torch.no_grad():
                z=model(xt,pt).numpy()
            add(4,seed,'test',kind,**metrics(z,y[1000:].numpy()))
            if kind!='base': continue
            # Fixed model: change only token multiplicity, not parameters.
            for family in ('uniform','selective'):
                for m in (1,2,4,8):
                    xt,pt=variant(x[1000:],family,m)
                    with torch.no_grad(): z=model(xt,pt)
                    _,a=attention_metrics(model,xt,pt)
                    add(1,seed,m,family,**metrics(z.numpy(),y[1000:].numpy()),**a)
            # Repeat the frozen evidence vector at readout. Bias stays fixed.
            with torch.no_grad():
                hv,_=model.representation(x[600:1000],torch.arange(6)); ht,_=model.representation(x[1000:],torch.arange(6)); w=model.head.weight.flatten(); b=model.head.bias.item()
                sv=hv@w; st=ht@w
                for m in (1,2,4,8):
                    zv=(m*sv+b).numpy(); zt=(m*st+b).numpy(); temp=temperature(zv,y[600:1000].numpy())
                    add(2,seed,m,'raw',**metrics(zt,y[1000:].numpy()))
                    add(2,seed,m,'temperature',temperature=temp,**metrics(zt/temp,y[1000:].numpy()))
                    add(2,seed,m,'normalized',**metrics((st+b).numpy(),y[1000:].numpy()))
                    # Equal predictions by distributing original weight across copies.
                    hdup=ht.repeat(1,m); z=st+b; H=analytic_readout_hessian(hdup,z)
                    for lam in (0.,.01,.1):
                        eig=torch.linalg.eigvalsh(H+lam*torch.eye(len(H),dtype=H.dtype)).numpy()
                        add(3,seed,m,str(lam),**stats(eig))
    return rows,spectra


def summarize(rows):
    groups={}
    for r in rows: groups.setdefault((r['experiment'],r['setting'],r['method']),[]).append(r)
    result=[]
    for (exp,setting,method),rs in groups.items():
        a=dict(experiment=exp,setting=setting,method=method,seeds=len(rs))
        for k in rs[0]:
            if k in ('experiment','setting','method','seed'): continue
            v=[r[k] for r in rs if r[k] is not None]; a[k]=float(np.mean(v)) if v else None; a[k+'_sd']=float(np.std(v,ddof=1)) if len(v)>1 else None
        result.append(a)
    return result


def plot(s,spectra):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,3,figsize=(13,8))
    def line(axis,exp,methods,key):
        for method in methods:
            rs=[r for r in s if r['experiment']==exp and r['method']==method and isinstance(r['setting'],int)]
            axis.errorbar([r['setting'] for r in rs],[r[key] for r in rs],yerr=[r[key+'_sd'] for r in rs],marker='o',label=method)
        axis.set_ylabel(key.replace('_',' ')); axis.legend(fontsize=8); axis.grid(alpha=.2)
    line(ax[0,0],1,['uniform','selective'],'nll'); ax[0,0].set_xlabel('token multiplicity')
    line(ax[0,1],1,['uniform','selective'],'first_key_mass'); ax[0,1].set_xlabel('token multiplicity')
    line(ax[0,2],2,['raw','temperature','normalized'],'ece'); ax[0,2].set_xlabel('readout multiplicity')
    line(ax[1,0],3,['0.0','0.01','0.1'],'min_eigenvalue'); ax[1,0].set_xlabel('readout multiplicity')
    line(ax[1,1],4,['base','selective'],'nll'); ax[1,1].set_xlabel('optimizer steps')
    for j,method in enumerate(('init','trained')):
        rs=[next(r for r in s if r['experiment']==5 and r['setting']==k and r['method']==method) for k in ('base','selective')]
        ax[1,2].bar(np.arange(2)+.35*j,[r['negative'] for r in rs],width=.35,label=method)
    ax[1,2].set_xticks([.175,1.175],['base','selective']); ax[1,2].set_ylabel('negative eigenvalue count'); ax[1,2].legend(); fig.tight_layout()
    path=ROOT/'comparison.svg'; fig.savefig(path,metadata={'Date':None}); plt.close(fig); path.write_text('\n'.join(l.rstrip() for l in path.read_text().splitlines())+'\n')
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for axis,kind in zip(axes,('base','selective')):
        for stage in ('init','trained'):
            eig=np.array([r['eigenvalues'] for r in spectra if r['kind']==kind and r['stage']==stage]); mean=eig.mean(0); sd=eig.std(0,ddof=1); idx=np.arange(len(mean))
            axis.plot(idx,mean,label=stage); axis.fill_between(idx,mean-sd,mean+sd,alpha=.15)
        axis.axhline(0,color='black',linewidth=.7); axis.set_yscale('symlog',linthresh=1e-4); axis.set(title=kind,xlabel='Ordered eigenvalue index'); axis.legend(); axis.grid(alpha=.2)
    axes[0].set_ylabel('Signed Hessian eigenvalue'); fig.tight_layout(); path=ROOT/'spectra.svg'; fig.savefig(path,metadata={'Date':None}); plt.close(fig); path.write_text('\n'.join(l.rstrip() for l in path.read_text().splitlines())+'\n')


def main():
    torch.set_num_threads(1)
    rows,spectra=experiments(); s=summarize(rows); keys=list(dict.fromkeys(k for r in rows for k in r))
    with (ROOT/'raw.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,keys,lineterminator='\n'); writer.writeheader(); writer.writerows(rows)
    (ROOT/'summary.json').write_text(json.dumps(s,indent=2,allow_nan=False)+'\n'); (ROOT/'spectra.json').write_text(json.dumps(spectra,indent=2,allow_nan=False)+'\n'); plot(s,spectra)
    for r in s: print(r['experiment'],r['setting'],r['method'],{k:round(v,5) for k,v in r.items() if k in ('nll','accuracy','ece','first_key_mass','min_eigenvalue','negative','zero','temperature')})


if __name__=='__main__': main()
