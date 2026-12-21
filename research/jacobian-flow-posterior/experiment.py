"""Exact-density, two-dimensional variational inference benchmark; CPU only."""
import argparse
import csv
import json
import math
import platform
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from numpy_checks import run as numpy_checks

ROOT = Path(__file__).resolve().parent
LOG2PI = math.log(2*math.pi)


def std_logp(z):
    return -.5*(z.square()+LOG2PI).sum(-1)


class Target:
    """Normalized targets with direct IID sampling, not MCMC reference estimates."""
    def __init__(self, name):
        self.name = name

    def log_prob(self, z):
        x, y = z.unbind(-1)
        if self.name == 'gaussian':
            return -.5*(x.square()+((y-.85*x)/math.sqrt(1-.85**2)).square()+2*LOG2PI)-.5*math.log(1-.85**2)
        if self.name == 'banana':
            f = .8*(x.square()-1)+.5*x
            return -.5*(x.square()+((y-f)/.5).square()+2*LOG2PI)-math.log(.5)
        if self.name == 'mixture':
            centers = z.new_tensor([-3.,3.])
            dx = (x[..., None]-centers)/.8
            dy = (y[..., None]-.30*(x[..., None]-centers))/.6
            return torch.logsumexp(-.5*(dx.square()+dy.square()+2*LOG2PI)-math.log(.8*.6)-math.log(2),dim=-1)
        raise ValueError(self.name)

    def sample(self, n, gen, dtype=torch.float64):
        e = torch.randn(n,2,generator=gen,dtype=dtype)
        x, v = e.unbind(-1)
        if self.name == 'gaussian':
            y = .85*x+math.sqrt(1-.85**2)*v
        elif self.name == 'banana':
            y = .8*(x.square()-1)+.5*x+.5*v
        elif self.name == 'mixture':
            sign = 2*torch.randint(0,2,(n,),generator=gen)-1
            x = 3*sign+.8*x
            y = .3*(x-3*sign)+.6*v
        else:
            raise ValueError(self.name)
        return torch.stack([x,y],dim=-1)


class Coupling(nn.Module):
    """An affine coupling with alternating transformed coordinate and bounded s."""
    def __init__(self, swap, cap, width=24):
        super().__init__()
        self.swap, self.cap = swap, cap
        self.net = nn.Sequential(nn.Linear(1,width),nn.Tanh(),nn.Linear(width,width),
                                 nn.Tanh(),nn.Linear(width,2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def st(self, u):
        raw,t = self.net(u[...,None]).unbind(-1)
        return self.cap*torch.tanh(raw), t

    def forward(self,z):
        u,v = z.flip(-1).unbind(-1) if self.swap else z.unbind(-1)
        s,t = self.st(u)
        out = torch.stack((u,v*torch.exp(s)+t),-1)
        return (out.flip(-1) if self.swap else out),s

    def inverse(self,z):
        u,v = z.flip(-1).unbind(-1) if self.swap else z.unbind(-1)
        s,t = self.st(u)
        out = torch.stack((u,(v-t)*torch.exp(-s)),-1)
        return (out.flip(-1) if self.swap else out),-s


class Variational(nn.Module):
    """All families have a learned Gaussian affine base; flow uses diagonal base."""
    def __init__(self, depth=0, cap=1., full=False):
        super().__init__()
        self.mu = nn.Parameter(torch.zeros(2))
        self.logscale = nn.Parameter(torch.zeros(2))
        self.offdiag = nn.Parameter(torch.zeros(())) if full else None
        self.layers = nn.ModuleList([Coupling(i%2==1,cap) for i in range(depth)])

    def forward(self, e):
        a,b = e.unbind(-1)
        d = self.logscale.exp()
        z = torch.stack((a*d[0], b*d[1]+(a*self.offdiag if self.offdiag is not None else 0)), -1)+self.mu
        ld = self.logscale.sum().expand(e.shape[:-1])
        for layer in self.layers:
            z,delta = layer(z)
            ld = ld+delta
        return z,ld

    def inverse(self, z):
        ld = z.new_zeros(z.shape[:-1])
        for layer in reversed(self.layers):
            z,delta = layer.inverse(z)
            ld = ld+delta
        a,b = (z-self.mu).unbind(-1)
        d = self.logscale.exp()
        a = a/d[0]
        b = (b-(a*self.offdiag if self.offdiag is not None else 0))/d[1]
        return torch.stack((a,b),-1),ld-self.logscale.sum()

    def log_prob(self, z):
        e,ld = self.inverse(z)
        return std_logp(e)+ld


def verification():
    torch.manual_seed(5)
    flow = Variational(4,1.).double()
    with torch.no_grad():
        for p in flow.parameters():
            p.add_(.1*torch.randn_like(p))
    e = torch.randn(16,2,dtype=torch.float64)
    z,ld = flow(e)
    e2,ild = flow.inverse(z)
    dense = torch.stack([torch.linalg.slogdet(torch.autograd.functional.jacobian(
        lambda v:flow(v)[0], v))[1] for v in e])
    target = Target('banana')
    def obj():
        z,ld = flow(e)
        return (std_logp(e)-ld-target.log_prob(z)).mean()
    value = obj()
    value.backward()
    parameter = flow.layers[0].net[-1].bias
    ad = parameter.grad[0].item()
    h = 1e-5
    with torch.no_grad():
        original = parameter[0].item()
        parameter[0] = original+h
        plus = obj().item()
        parameter[0] = original-h
        minus = obj().item()
        parameter[0] = original
    result = dict(inverse_max_abs=(e-e2).abs().max().item(),
                  logdet_cancel_max_abs=(ld+ild).abs().max().item(),
                  dense_logdet_max_abs=(ld-dense).abs().max().item(),
                  density_agreement_max_abs=(flow.log_prob(z)-(std_logp(e)-ld)).abs().max().item(),
                  parameter_gradient_autodiff=ad, parameter_gradient_finite_difference=(plus-minus)/(2*h))
    result["parameter_gradient_error"]=abs(ad-result["parameter_gradient_finite_difference"])
    assert max(v for k,v in result.items() if k.endswith('abs') or k.endswith('error'))<1e-7
    return result


@torch.no_grad()
def evaluate(model,target,eps,truth):
    z,ld = model(eps)
    q = std_logp(eps)-ld
    p = target.log_prob(z)
    r = q-p
    f = target.log_prob(truth)-model.log_prob(truth)
    covq = torch.cov(z.T)
    covp = torch.cov(truth.T)
    return dict(reverse_kl=r.mean().item(),reverse_kl_mcse=(r.std()/math.sqrt(len(r))).item(),
                forward_kl=f.mean().item(),forward_kl_mcse=(f.std()/math.sqrt(len(f))).item(),
                mean_error=(z.mean(0)-truth.mean(0)).norm().item(),
                covariance_error=(covq-covp).norm().item(),
                left_mass=(z[:,0]<0).double().mean().item(),
                logdet_abs_p95=ld.abs().quantile(.95).item())


def run(args):
    torch.set_num_threads(1)
    out=ROOT/'results'
    out.mkdir(exist_ok=True)
    torch.set_default_dtype(torch.float64)
    checks = {"numpy":numpy_checks(),"torch":verification()}
    print(json.dumps(checks,indent=2),flush=True)
    (out/'verification.json').write_text(json.dumps(checks,indent=2)+'\n')
    configs=[('diag',0,1.,False),('full',0,1.,True),('flow2-cap1',2,1.,False),
             ('flow4-cap1',4,1.,False),('flow4-cap3',4,3.,False),('flow8-cap1',8,1.,False)]
    rows, final_samples, reference = [], {}, {}
    checkpoints=sorted(set([0,args.steps//4,args.steps//2,args.steps]))
    for name in ['gaussian','banana','mixture']:
        target=Target(name)
        for seed in args.seeds:
            eval_gen=torch.Generator().manual_seed(8000+seed)
            eps=torch.randn(args.eval_samples,2,generator=eval_gen)
            truth=target.sample(args.eval_samples,eval_gen)
            if seed==args.seeds[0]:
                reference[name]=truth[:2000].numpy()
            for label,depth,cap,full in configs:
                torch.manual_seed(seed)
                # Independent training stream, identical base noise by seed across families.
                train_gen=torch.Generator().manual_seed(4000+seed)
                model=Variational(depth,cap,full).double()
                opt=torch.optim.Adam(model.parameters(),lr=args.lr)
                seconds=0.
                for step in range(args.steps+1):
                    if step in checkpoints:
                        with torch.no_grad():
                            metrics=evaluate(model,target,eps,truth)
                        rows.append(dict(target=name,seed=seed,method=label,step=step,
                                    train_seconds=seconds,params=sum(p.numel() for p in model.parameters()),**metrics))
                    if step==args.steps:
                        break
                    start=time.perf_counter()
                    e=torch.randn(args.batch,2,generator=train_gen)
                    z,ld=model(e)
                    loss=(std_logp(e)-ld-target.log_prob(z)).mean()
                    if not torch.isfinite(loss):
                        raise RuntimeError(f'Non-finite loss: {name} {seed} {label} {step}')
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    seconds+=time.perf_counter()-start
                if seed==args.seeds[0]:
                    with torch.no_grad():
                        final_samples[(name,label)]=model(eps[:2000])[0].numpy()
                print(f'{name:8s} seed={seed} {label:12s} KL={rows[-1]["reverse_kl"]:.4f} sec={seconds:.2f}',flush=True)
    with (out/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    summary=[]
    for name in ['gaussian','banana','mixture']:
        for label,*_ in configs:
            group=[r for r in rows if r['target']==name and r['method']==label and r['step']==args.steps]
            record={'target':name,'method':label,'n_seeds':len(group),'params':group[0]['params']}
            for k in ('reverse_kl','forward_kl','train_seconds','mean_error','covariance_error','left_mass','logdet_abs_p95','reverse_kl_mcse','forward_kl_mcse'):
                values=np.array([r[k] for r in group])
                record[k+'_mean']=float(values.mean())
                record[k+'_sd']=float(values.std(ddof=1)) if len(values)>1 else None
            summary.append(record)
    meta=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
              device='CPU',threads=1,dtype='float64',platform=platform.platform(),**vars(args),checkpoints=checkpoints)
    (out/'summary.json').write_text(json.dumps({'config':meta,'summary':summary},indent=2)+'\n')
    make_figures(rows,reference,final_samples,configs,args)


def make_figures(rows,reference,samples,configs,args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=ROOT/'figures';folder.mkdir(exist_ok=True)
    targets=list(reference)
    names=['full','flow2-cap1','flow4-cap1','flow4-cap3','flow8-cap1']
    fig,axes=plt.subplots(3,6,figsize=(14,7),layout='constrained')
    for i,t in enumerate(targets):
        ref=reference[t]
        limits=[np.quantile(ref[:,k],[.001,.999]) for k in range(2)]
        for j,label in enumerate(['Reference']+names):
            ax=axes[i,j];z=ref if j==0 else samples[(t,label)]
            ax.scatter(z[:,0],z[:,1],s=2,alpha=.25,color='#277b98' if j==0 else '#cc683f',rasterized=True)
            ax.set(xlim=limits[0],ylim=limits[1],title=label if i==0 else '',ylabel=t if j==0 else '')
            if j>0: ax.tick_params(labelleft=False)
    fig.suptitle(f'Posterior samples on shared axes (seed {args.seeds[0]}; tails may be clipped)')
    fig.savefig(folder/'posterior_samples.png',dpi=115);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    for ax,t in zip(axes,targets):
        for label,*_ in configs:
            group=[r for r in rows if r['target']==t and r['method']==label]
            steps=sorted({r['step'] for r in group})
            means=[np.mean([r['reverse_kl'] for r in group if r['step']==s]) for s in steps]
            ax.plot(steps,means,marker='o',label=label)
        ax.set(title=t,xlabel='Optimizer updates',ylabel='Estimated reverse KL (nats)',yscale='symlog',ylim=None)
        ax.axhline(0,color='gray',lw=.7)
    axes[-1].legend(fontsize=7)
    fig.suptitle('Equal-update convergence; mean across seeds (symlog scale)')
    fig.savefig(folder/'convergence.png',dpi=125);plt.close(fig)
    cost_figure(rows, configs, args)


def cost_figure(rows, configs, args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter
    folder=ROOT/'figures'
    targets=['gaussian','banana','mixture']
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,t in zip(axes,targets):
        for label,*_ in configs:
            group=[r for r in rows if r['target']==t and r['method']==label and r['step']==args.steps]
            sec=np.array([r['train_seconds'] for r in group]);err=np.array([r['reverse_kl'] for r in group])
            ax.scatter(sec.mean(),err.mean(),label=label,s=40)
            if len(sec)>1: ax.errorbar(sec.mean(),err.mean(),xerr=sec.std(ddof=1),yerr=err.std(ddof=1),fmt='none',alpha=.5)
        ax.set(title=t,xlabel='Training seconds (CPU)',ylabel='Estimated reverse KL (nats)')
        ax.set_yscale('symlog',linthresh=.03)
        ax.yaxis.set_major_locator(FixedLocator([0,.03,.1,.3,1.,3.]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f'{v:g}'))
        ax.tick_params(axis='both',labelsize=9)
        ax.axhline(0,color='gray',lw=.7)
    axes[-1].legend(fontsize=7)
    fig.suptitle('Accuracy–cost trade-off (mean and one sample SD)')
    fig.savefig(folder/'cost_accuracy.png',dpi=125);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=350)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--eval-samples',type=int,default=8192)
    p.add_argument('--lr',type=float,default=.005)
    p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33])
    run(p.parse_args())
