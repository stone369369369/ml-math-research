"""Probe uncertainty, residual diagnostics and two real vision benchmarks."""
import argparse
import csv
import gzip
import json
import struct
import time
from pathlib import Path
from urllib.request import urlretrieve
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from probability.lanczos_transformer.study import hvp_operator,lanczos,MultiHead

ROOT=Path(__file__).resolve().parent
FILES=('train-images-idx3-ubyte.gz','train-labels-idx1-ubyte.gz','t10k-images-idx3-ubyte.gz','t10k-labels-idx1-ubyte.gz')
SOURCES={'mnist':'https://storage.googleapis.com/cvdf-datasets/mnist','fashion':'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion'}
METHODS=('sgd','adamw','ritz_cap','residual_spread_cap')
SEEDS=(71,72,73)


def read_idx(path):
    with gzip.open(path,'rb') as f:
        magic,count=struct.unpack('>II',f.read(8))
        if magic==2051:
            rows,cols=struct.unpack('>II',f.read(8)); shape=(count,rows,cols)
        elif magic==2049: shape=(count,)
        else: raise ValueError('Invalid IDX magic')
        a=np.frombuffer(f.read(),dtype=np.uint8)
        if a.size!=np.prod(shape): raise ValueError('Invalid IDX length')
        return torch.from_numpy(a.copy().reshape(shape))


def data(root,dataset,download):
    folder=root/dataset
    if download:
        folder.mkdir(parents=True,exist_ok=True)
        for filename in FILES:
            if not (folder/filename).exists(): urlretrieve(SOURCES[dataset]+'/'+filename,folder/filename)
    x,y,xt,yt=[read_idx(folder/f) for f in FILES]
    if len(x)!=60000 or len(xt)!=10000 or len(y)!=len(x) or len(yt)!=len(xt): raise ValueError('Unexpected data size')
    return x,y.long(),xt,yt.long()


class VisionTransformer(MultiHead):
    def __init__(self):
        super().__init__(d=16,heads=4,pool='flat'); self.patch=nn.Linear(49,16)

    def forward(self,x):
        x=x.reshape(-1,4,7,4,7).permute(0,1,3,2,4).reshape(-1,16,49)
        x=self.patch(x)+self.pos; b,t,d=x.shape; h=self.heads; k=d//h
        q,key,v=self.qkv(x).reshape(b,t,3,h,k).permute(2,0,3,1,4)
        a=torch.softmax(q@key.transpose(-1,-2)/k**.5,dim=-1)
        u=self.norm1(x+self.proj((a@v).transpose(1,2).reshape(b,t,d)))
        return self.out(self.norm2(u+self.ff(u)).flatten(1))


def single_probe(mv,q,depth):
    eig,weights,Q,U=lanczos(mv,q,depth)
    v=Q@U[:,-1]; v=v/v.norm(); r=(mv(v)-eig[-1]*v).norm()
    return dict(top=float(eig[-1]),bottom=float(eig[0]),residual=float(r),trace=float(len(q)*(eig@weights)))


def aggregate(probes):
    top=np.array([p['top'] for p in probes]); residual=np.array([p['residual'] for p in probes]); trace=np.array([p['trace'] for p in probes]); spread=top.std(ddof=1) if len(top)>1 else 0.
    return dict(top=float(top.max()),bottom=min(p['bottom'] for p in probes),residual_max=float(residual.max()),spread=float(spread),trace=float(trace.mean()),trace_se=float(trace.std(ddof=1)/np.sqrt(len(trace))) if len(trace)>1 else None,proxy=float(np.max(top+residual)+spread))


def probes(mv,n,depth,count,seed):
    gen=torch.Generator().manual_seed(seed)
    return [single_probe(mv,(2*torch.randint(0,2,(n,),generator=gen)-1).double()/np.sqrt(n),depth) for _ in range(count)]


def cap(top,ceiling=.05): return min(ceiling,1/max(top,1e-6))


def exact_study():
    from probability.transformer_geometry.study import TinyTransformer,variant,full_hessian
    torch.manual_seed(17); model=TinyTransformer().double(); x=torch.randint(0,2,(16,6)); y=torch.randint(0,2,(16,)).double(); x,pos=variant(x,'base'); H=full_hessian(model,x,pos,y); eig=torch.linalg.eigvalsh(H); exact=float(eig[-1]); trace=float(eig.sum()); n,mv=hvp_operator(F.binary_cross_entropy_with_logits(model(x,pos),y),model.parameters()); rows=[]
    for depth in (4,8,16):
        for seed in range(12):
            ps=probes(mv,n,depth,8,1000+seed)
            for count in (1,3,8):
                a=aggregate(ps[:count]); rows.append(dict(depth=depth,probes=count,seed=seed,exact_top=exact,exact_trace=trace,top_error=abs(exact-a['top']),trace_error=abs(trace-a['trace']),proxy_covers=int(a['proxy']>=exact-1e-12),**a))
    return rows


def batch(x,ids): return x[ids].double()/255.


@torch.no_grad()
def evaluate(model,x,y,ids):
    z=torch.cat([model(batch(x,i)) for i in np.array_split(ids,max(1,(len(ids)+255)//256))]); y=y[ids]; p=z.softmax(-1); conf,pred=p.max(-1); ok=pred==y; bins=torch.clamp((conf*10).long(),max=9)
    ece=sum(float(mask.double().mean()*(ok[mask].double().mean()-conf[mask].mean()).abs()) for i in range(10) if (mask:=bins==i).any())
    return dict(nll=float(F.cross_entropy(z,y)),accuracy=float(ok.double().mean()),ece=ece)


def run(dataset,arrays,seed,method,steps):
    x,y,xt,yt=arrays; rng=np.random.default_rng(seed); perm=rng.permutation(len(x)); train=perm[6000:]; val=perm[:2000]; probe=rng.choice(train,32,replace=False)
    torch.manual_seed(seed); model=VisionTransformer().double(); pcount=sum(p.numel() for p in model.parameters()); opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01) if method=='adamw' else torch.optim.SGD(model.parameters(),lr=.05)
    rows=[]; start=time.perf_counter(); diagnostics=0.; lr=opt.param_groups[0]['lr']
    for step in range(steps+1):
        if step in (0,steps//2,steps):
            t=time.perf_counter(); n,mv=hvp_operator(F.cross_entropy(model(batch(x,probe)),y[probe]),model.parameters()); ps=probes(mv,n,8,3,5000+seed+step); a=aggregate(ps); del mv; diagnostics+=time.perf_counter()-t
            if method=='ritz_cap': lr=cap(a['top'])
            elif method=='residual_spread_cap': lr=cap(a['proxy'])
            for group in opt.param_groups: group['lr']=lr
            rows.append(dict(dataset=dataset,seed=seed,method=method,step=step,parameters=pcount,lr=lr,probe_count=3,depth=8,diagnostics_seconds=diagnostics,**a,**evaluate(model,x,y,val)))
        if step==steps: break
        ids=rng.choice(train,64,replace=False); opt.zero_grad(); loss=F.cross_entropy(model(batch(x,ids)),y[ids]); loss.backward(); opt.step()
    rows.append(dict(dataset=dataset,seed=seed,method=method,step='test',parameters=pcount,elapsed_seconds=time.perf_counter()-start,diagnostics_seconds=diagnostics,**evaluate(model,xt,yt,np.arange(len(xt)))))
    return rows


def summary(rows,keys):
    groups={}
    for r in rows: groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    out=[]
    for group,rs in groups.items():
        a=dict(zip(keys,group)); a['runs']=len(rs)
        for k in rs[0]:
            if k in keys or k=='seed': continue
            v=[r[k] for r in rs if r[k] is not None]; a[k]=float(np.mean(v)) if v else None; a[k+'_sd']=float(np.std(v,ddof=1)) if len(v)>1 else None
        out.append(a)
    return out


def csv_write(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fields,lineterminator='\n'); w.writeheader(); w.writerows(rows)


def plots(exact,train,root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for depth in (4,8,16):
        rs=[r for r in exact if r['depth']==depth]; xs=[r['probes'] for r in rs]
        for ax,k in zip(axes,('top_error','trace_error','proxy_covers')): ax.plot(xs,[r[k] for r in rs],marker='o',label=f'depth {depth}'); ax.set(xlabel='Random probes',ylabel=k); ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); save(fig,root/'probe_uncertainty.svg'); plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    for row,d in enumerate(('mnist','fashion')):
        for method in METHODS:
            rs=[r for r in train if r['dataset']==d and r['method']==method and isinstance(r['step'],int)]
            for ax,k in zip(axes[row],('nll','accuracy','top')): ax.plot([r['step'] for r in rs],[r[k] for r in rs],marker='o',label=method); ax.set(title=d,xlabel='updates',ylabel=k); ax.legend(fontsize=7); ax.grid(alpha=.2)
    fig.tight_layout(); save(fig,root/'training.svg'); plt.close(fig)


def save(fig,path):
    fig.savefig(path,metadata={'Date':None}); path.write_text('\n'.join(l.rstrip() for l in path.read_text().splitlines())+'\n')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,required=True); p.add_argument('--download',action='store_true'); p.add_argument('--steps',type=int,default=120); a=p.parse_args(); torch.set_num_threads(1)
    exact=exact_study(); es=summary(exact,('depth','probes')); rows=[]
    for d in ('mnist','fashion'):
        arrays=data(a.data_dir,d,a.download)
        for seed in SEEDS:
            for method in METHODS:
                rs=run(d,arrays,seed,method,a.steps); rows.extend(rs); print(rs[-1],flush=True)
    ts=summary(rows,('dataset','method','step')); csv_write(ROOT/'probe_raw.csv',exact); csv_write(ROOT/'training_raw.csv',rows)
    (ROOT/'summary.json').write_text(json.dumps(dict(probes=es,training=ts,steps=a.steps),indent=2,allow_nan=False)+'\n'); plots(es,ts,ROOT)
    print(*[r for r in ts if r['step']=='test'],sep='\n')


if __name__=='__main__': main()
