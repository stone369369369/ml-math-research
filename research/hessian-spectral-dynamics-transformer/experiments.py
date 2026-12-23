"""Reproducible CPU pilot: Hessian spectral dynamics and learning-rate stability."""
import argparse, csv, json, time, sys
from pathlib import Path
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.special import expit
from scipy.stats import rankdata
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FIG = ROOT / "figures"
OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)

def save(name, rows):
    with (OUT / (name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def scalar(x): return float(x.detach()) if isinstance(x,torch.Tensor) else float(x)
def flat(ts): return torch.cat([t.reshape(-1) for t in ts])
def hvp_operator(loss, params):
    """Build gradient graph once; apply its Jacobian to arbitrary detached vectors."""
    grads=torch.autograd.grad(loss, params, create_graph=True)
    g=flat(grads)
    def apply(v):
        return flat(torch.autograd.grad((g*v).sum(), params, retain_graph=True)).detach()
    return g.detach(), apply

def lanczos(apply, n, k, seed):
    """Symmetric Lanczos with double reorthogonalization; extremal Ritz diagnostics."""
    rng=torch.Generator().manual_seed(seed)
    q=torch.randn(n,generator=rng); q=q/q.norm()
    basis=[]; alphas=[]; betas=[]; prev=torch.zeros_like(q); beta=0.
    for i in range(min(k,n)):
        basis.append(q)
        z=apply(q)-beta*prev
        a=torch.dot(q,z); z=z-a*q
        Q=torch.stack(basis,dim=1)
        for _ in range(2): z=z-Q@(Q.T@z)
        b=z.norm()
        alphas.append(a)
        if i==min(k,n)-1 or b<1e-12: break
        betas.append(b); prev,q=q,z/b; beta=b
    T=torch.diag(torch.stack(alphas))
    if betas:
        es=torch.stack(betas); T+=torch.diag(es,1)+torch.diag(es,-1)
    ev,U=torch.linalg.eigh(T)
    # beta_m |last component| is the projected residual indicator
    return dict(lmin=scalar(ev[0]),lmax=scalar(ev[-1]),
                res_min=scalar(b*U[-1,0].abs()),res_max=scalar(b*U[-1,-1].abs()),
                k=len(alphas),ritz=ev.tolist())

def quadratic():
    A=np.array([[5.,4.],[4.,5.]])
    vals,Q=np.linalg.eigh(A); start=np.array([1.,2.])
    a=torch.tensor(start,requires_grad=True); At=torch.tensor(A)
    _,apply=hvp_operator(.5*a@At@a,(a,))
    v=torch.tensor([.4,-.3]); assert np.allclose(apply(v).numpy(),A@v.numpy())
    est=lanczos(apply,2,2,0); assert np.allclose([est["lmin"],est["lmax"]],vals)
    rows=[]
    for eta in [.1,2/9,.25]:
        x=start.copy()
        for t in range(31):
            exact=Q@((1-eta*vals)**t*(Q.T@start))
            flow=Q@(np.exp(-t*eta*vals)*(Q.T@start))
            rows.append(dict(eta=eta,step=t,ratio=eta*vals[-1],
                             loss=.5*x@A@x,exponential_flow_loss=.5*flow@A@flow,
                             error_norm=np.linalg.norm(x-exact),x1=x[0],x2=x[1]))
            x-=eta*A@x
    save("quadratic",rows); return rows

def logistic():
    rng=np.random.default_rng(17)
    X=rng.normal(size=(240,3)); X[:,1]=2*X[:,1]
    y=rng.binomial(1,expit(X@np.array([1.,-.8,.5])))
    reg=.05; w0=np.array([.6,-.2,.4])
    def grad(w):return X.T@(expit(X@w)-y)/len(y)+reg*w
    def hess(w):
        p=expit(X@w);return X.T@((p*(1-p))[:,None]*X)/len(y)+reg*np.eye(3)
    def loss(w):return np.mean(np.logaddexp(0,X@w)-y*(X@w))+reg*(w@w)/2
    H=hess(w0); g=grad(w0)
    wt=torch.tensor(w0,requires_grad=True); Xt=torch.tensor(X); yt=torch.tensor(y,dtype=torch.float64)
    tl=F.binary_cross_entropy_with_logits(Xt@wt,yt)+reg*(wt@wt)/2
    tg,apply=hvp_operator(tl,(wt,))
    A=torch.stack([apply(v) for v in torch.eye(3)],dim=1).numpy()
    assert np.allclose(A,H,atol=1e-12) and np.allclose(tg.numpy(),g)
    vals,Q=np.linalg.eigh(H)
    ts=np.array([0,.1,.25,.5,1,2,4,8.])
    sol=solve_ivp(lambda t,w:-grad(w),(0,8),w0,t_eval=ts,rtol=1e-10,atol=1e-12)
    rows=[]
    for t,w in zip(ts,sol.y.T):
        wl=w0-Q@(((-np.expm1(-t*vals))/vals)*(Q.T@g))
        eig=np.linalg.eigvalsh(hess(w))
        rows.append(dict(time=t,true_loss=loss(w),linearized_loss=loss(wl),
          param_error=np.linalg.norm(w-wl),lmin=eig[0],lmax=eig[-1]))
    save("logistic",rows)
    return rows, {"numpy_torch_hessian_max_error":float(np.max(np.abs(A-H))),
                  "numpy_torch_gradient_max_error":float(np.max(np.abs(tg.numpy()-g)))}

def mlp():
    # Exact two-parameter saddle: 1/2(v tanh(w)-1)^2, at w=v=0.
    d=torch.zeros(2,requires_grad=True)
    _,op=hvp_operator(.5*(d[1]*torch.tanh(d[0])-1)**2,(d,))
    H=torch.stack([op(v) for v in torch.eye(2)],dim=1)
    assert torch.allclose(H,torch.tensor([[0.,-1.],[-1.,0.]]))
    torch.manual_seed(19); X=torch.tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])
    y=torch.tensor([0.,1.,1.,0.])
    model=nn.Sequential(nn.Linear(2,4),nn.Tanh(),nn.Linear(4,1))
    ps=tuple(model.parameters()); n=sum(p.numel() for p in ps)
    opt=torch.optim.SGD(ps,lr=.5)
    rows=[]
    for t in range(101):
        loss=F.binary_cross_entropy_with_logits(model(X).flatten(),y)
        if t%10==0:
            g,op=hvp_operator(loss,ps)
            H=torch.stack([op(v) for v in torch.eye(n)],dim=1)
            eig=torch.linalg.eigvalsh(H)
            e=lanczos(op,n,n,99)
            assert np.allclose([scalar(eig[0]),scalar(eig[-1])],[e["lmin"],e["lmax"]],atol=1e-8)
            rows.append(dict(step=t,loss=scalar(loss),gnorm=scalar(g.norm()),
                 lmin=scalar(eig[0]),lmax=scalar(eig[-1]),negative_count=int((eig<-1e-9).sum())))
        if t<100:
            opt.zero_grad();loss.backward();opt.step()
    save("mlp",rows);return rows

class TinyTransformer(nn.Module):
    """One bidirectional Transformer encoder block; explicit differentiable attention."""
    def __init__(self,d=8,heads=2):
        super().__init__();self.d=d;self.heads=heads
        self.embed=nn.Linear(3,d);self.pos=nn.Parameter(torch.randn(4,d)*.1)
        self.qkv=nn.Linear(d,3*d);self.proj=nn.Linear(d,d)
        self.norm1=nn.LayerNorm(d);self.norm2=nn.LayerNorm(d)
        self.ff=nn.Sequential(nn.Linear(d,16),nn.Tanh(),nn.Linear(16,d))
        self.readout=nn.Linear(d,1)
    def forward(self,x):
        h=self.embed(x)+self.pos; b,t,d=h.shape
        q,k,v=self.qkv(h).reshape(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4)
        a=torch.softmax(q@k.transpose(-1,-2)/(d//self.heads)**.5,dim=-1)
        z=(a@v).transpose(1,2).reshape(b,t,d)
        h=self.norm1(h+self.proj(z)); h=self.norm2(h+self.ff(h))
        return self.readout(h[:,0,:]).flatten()

def data(seed,n):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(n,4,3))
    y=(x[:,0,0]+.7*x[:,2,1]+.25*x[:,0,0]*x[:,2,1]>0).astype(float)
    return torch.tensor(x),torch.tensor(y)

def objective(model,X,y):return F.binary_cross_entropy_with_logits(model(X),y)
def assign(ps,vector):
    with torch.no_grad():
        off=0
        for p in ps:
            p.copy_(vector[off:off+p.numel()].reshape(p.shape));off+=p.numel()

def hvp_check():
    torch.manual_seed(12); m=TinyTransformer(); ps=tuple(m.parameters())
    X,y=data(12,24); w=flat(ps).detach().clone(); n=len(w)
    v=torch.randn(n);v/=v.norm()
    _,op=hvp_operator(objective(m,X,y),ps)
    actual=op(v); del op
    eps=1e-4
    assign(ps,w+eps*v); gp=flat(torch.autograd.grad(objective(m,X,y),ps)).detach()
    assign(ps,w-eps*v); gm=flat(torch.autograd.grad(objective(m,X,y),ps)).detach()
    assign(ps,w)
    approx=(gp-gm)/(2*eps)
    rel=scalar((actual-approx).norm()/(actual.norm()+1e-16))
    assert rel<1e-5,rel
    return dict(transformer_parameters=n,transformer_hvp_relative_error=rel)

CONFIGS={
 "GD-low":dict(lr=.10,kind="gd"),
 "GD-high":dict(lr=1.5,kind="gd"),
 "SGD":dict(lr=.10,kind="sgd"),
 "AdamW":dict(lr=.01,kind="adamw"),
 "Adaptive":dict(kind="adaptive",k=10,refresh=5,gamma=1.5),
 "Adaptive-k3":dict(kind="adaptive",k=3,refresh=5,gamma=1.5),
 "Adaptive-stale":dict(kind="adaptive",k=10,refresh=20,gamma=1.5),
 "Adaptive-frozen":dict(kind="adaptive",k=10,refresh=10000,gamma=1.5),
}
def run_one(seed,name,conf,steps):
    X,y=data(seed*100+1,128); Xt,yt=data(seed*100+2,256)
    torch.manual_seed(seed); m=TinyTransformer(); ps=tuple(m.parameters()); n=sum(p.numel() for p in ps)
    batch_rng=torch.Generator().manual_seed(seed+1000)
    optimizer=torch.optim.AdamW(ps,lr=.01,weight_decay=.01) if conf["kind"]=="adamw" else torch.optim.SGD(ps,lr=.1)
    rows=[]; specs=[]; lr=conf.get("lr",.1); train_hvps=0; monitor_hvps=0; cached=float("nan")
    total_start=time.perf_counter(); overhead=0.
    for t in range(steps):
        monitor=t%5==0
        refresh=conf["kind"]=="adaptive" and t%conf["refresh"]==0
        # Independent 10-step monitor for every method; shared only when it matches the controller's estimate.
        diag=None; estimator=None
        if monitor or refresh:
            start=time.perf_counter()
            loss=objective(m,X,y); g,op=hvp_operator(loss,ps)
            probe_seed=100000+seed*100+t
            if monitor:
                diag=lanczos(op,n,10,probe_seed)
                monitor_hvps+=diag["k"]
                specs.extend(dict(seed=seed,method=name,step=t,ritz_index=j,ritz_value=v)
                    for j,v in enumerate(diag["ritz"]))
            if refresh:
                estimator=diag if monitor and conf["k"]==10 else lanczos(op,n,conf["k"],probe_seed)
                train_hvps+=estimator["k"]
                cached=estimator["lmax"]
                lr=min(1.5,conf["gamma"]/max(cached,1e-8))
            del op,loss,g
            overhead+=time.perf_counter()-start
        with torch.no_grad():
            before=scalar(objective(m,X,y))
        optimizer.param_groups[0]["lr"]=lr
        optimizer.zero_grad()
        if conf["kind"] in ("sgd","adamw"):
            idx=torch.randperm(len(X),generator=batch_rng)[:32]
            loss=objective(m,X[idx],y[idx])
        else:loss=objective(m,X,y)
        loss.backward();gn=scalar(flat([p.grad for p in ps]).norm());optimizer.step()
        with torch.no_grad():
            after=scalar(objective(m,X,y))
            test_loss=scalar(objective(m,Xt,yt));acc=scalar(((m(Xt)>0)==yt.bool()).double().mean())
        rows.append(dict(seed=seed,method=name,step=t,lr=lr,loss_before=before,loss_after=after,
          test_loss=test_loss,test_accuracy=acc,gradient_norm=gn,
          loss_increase=int(after-before>1e-6),
          spike=int(after-before>max(.01,.05*before)),
          lmin=diag["lmin"] if diag else "",lmax=diag["lmax"] if diag else "",
          ritz_res_max=diag["res_max"] if diag else "",
          ratio=lr*diag["lmax"] if diag else "",controller_estimate=cached if conf["kind"]=="adaptive" else ""))
        if not np.isfinite(after): raise RuntimeError("Nonfinite loss; record divergence explicitly.")
    summary=dict(seed=seed,method=name,final_train_loss=after,final_test_loss=test_loss,
                 final_test_accuracy=acc,spikes=sum(r["spike"] for r in rows),
                 loss_increases=sum(r["loss_increase"] for r in rows),
                 controller_hvps=train_hvps,monitor_hvps=monitor_hvps,
                 elapsed_seconds=time.perf_counter()-total_start,diagnostic_seconds=overhead)
    return rows,specs,summary

def auc(scores,labels):
    s=np.asarray(scores);y=np.asarray(labels).astype(bool);a=y.sum();b=len(y)-a
    if not a or not b:return None
    return float((rankdata(s)[y].sum()-a*(a+1)/2)/(a*b))

def prediction(rows):
    # Restrict theoretical threshold to plain full-batch GD; include all GD variants,
    # report fixed-only separately because adaptive selection affects observed distribution.
    out=[]
    for subset,names in [("fixed_GD",["GD-low","GD-high"]),
                         ("all_full_batch_GD",[n for n in CONFIGS if n not in ("SGD","AdamW")])]:
        rr=[r for r in rows if r["method"] in names and r["ratio"]!=""]
        y=np.array([r["loss_increase"] for r in rr]);s=np.array([r["ratio"] for r in rr]);p=s>2
        out.append(dict(subset=subset,n=len(rr),positive=int(y.sum()),TP=int(np.sum(p&(y==1))),
            FP=int(np.sum(p&(y==0))),TN=int(np.sum(~p&(y==0))),FN=int(np.sum(~p&(y==1))),
            auc=auc(s,y),spike_auc=auc(s,[r["spike"] for r in rr])))
    return out

def plots(q,l,m,rows,summ):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig,ax=plt.subplots(1,3,figsize=(13,4))
    for eta in sorted({r["eta"] for r in q}):
        v=[r for r in q if r["eta"]==eta]
        ax[0].semilogy([r["step"] for r in v],[r["loss"] for r in v],label=f"eta={eta:.4f}")
    ax[0].set(xlabel="GD step",ylabel="Loss",title="Quadratic stability");ax[0].legend()
    ax[1].plot([r["time"] for r in l],[r["param_error"] for r in l],"o-")
    ax[1].set(xlabel="Flow time",ylabel="Parameter error",title="Logistic: frozen-H linearization")
    for key in ("lmin","lmax"):
        ax[2].plot([r["step"] for r in m],[r[key] for r in m],label=key)
    ax[2].axhline(0,c="k",lw=.7);ax[2].set(xlabel="GD step",ylabel="Eigenvalue",title="XOR MLP Hessian extremes");ax[2].legend()
    fig.tight_layout();fig.savefig(FIG/"stages_1_3.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(12,9))
    for name in CONFIGS:
        r=[v for v in rows if v["method"]==name]
        ts=sorted({v["step"] for v in r}); tdiag=ts[::5]
        mean=lambda key,t:[np.mean([v[key] for v in r if v["step"]==i]) for i in t]
        ax[0,0].plot(ts,mean("loss_after",ts),label=name)
        ax[0,1].plot(ts,mean("test_accuracy",ts),label=name)
        ax[1,0].plot(tdiag,mean("lmax",tdiag),label=name)
        ax[1,1].plot(tdiag,mean("ratio",tdiag),label=name)
    for a,title,ylabel in zip(ax.flat,["Train loss","Held-out accuracy","Top Ritz value","Learning rate × top Ritz value"],["BCE","Accuracy","Estimated max eigenvalue","Ratio"]):
        a.set(xlabel="Update",ylabel=ylabel,title=title)
    ax[1,1].axhline(2,c="k",ls="--",label="GD quadratic threshold")
    ax[0,0].legend(fontsize=8,ncol=2);fig.tight_layout();fig.savefig(FIG/"transformer_dynamics.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,4))
    for name in CONFIGS:
        if name in ("SGD","AdamW"):continue
        r=[v for v in rows if v["method"]==name and v["ratio"]!=""]
        ax[0].scatter([v["ratio"] for v in r],[v["loss_after"]-v["loss_before"] for v in r],s=10,alpha=.5,label=name)
    ax[0].axvline(2,c="k",ls="--");ax[0].axhline(0,c="k",lw=.7)
    ax[0].set(xlabel="eta × top Ritz value",ylabel="Next loss change",title="Local risk diagnostic (full-batch GD)")
    ax[0].legend(fontsize=7)
    names=list(CONFIGS); means=[np.mean([r["final_test_loss"] for r in summ if r["method"]==n]) for n in names]
    stds=[np.std([r["final_test_loss"] for r in summ if r["method"]==n],ddof=1) for n in names]
    ax[1].barh(names,means,xerr=stds,color="#2874A6",alpha=.85);ax[1].invert_yaxis();ax[1].set(xlabel="Final held-out BCE (mean ± sample SD)",title="Optimizer / ablation comparison")
    fig.tight_layout();fig.savefig(FIG/"comparison.png",dpi=160);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument("--steps",type=int,default=100);p.add_argument("--seeds",type=int,nargs="+",default=[7,21,42]);args=p.parse_args()
    q=quadratic();l,ver=logistic();m=mlp();ver.update(hvp_check())
    rows=[];spectra=[];summ=[]
    for seed in args.seeds:
        for name,conf in CONFIGS.items():
            r,s,a=run_one(seed,name,conf,args.steps); rows+=r;spectra+=s;summ.append(a)
            print(seed,name,"test_loss",round(a["final_test_loss"],4),"acc",round(a["final_test_accuracy"],3),flush=True)
    pred=prediction(rows);save("transformer_steps",rows);save("ritz_values",spectra);save("run_summary",summ);save("diagnostic_prediction",pred)
    agg=[]
    for name in CONFIGS:
        subset=[r for r in summ if r["method"]==name]; result={"method":name}
        for key in ("final_train_loss","final_test_loss","final_test_accuracy","spikes","loss_increases","controller_hvps","elapsed_seconds"):
            values=[r[key] for r in subset];result[key+"_mean"]=float(np.mean(values));result[key+"_sd"]=float(np.std(values,ddof=1)) if len(values)>1 else 0.
        agg.append(result)
    save("aggregate",agg)
    (OUT/"metadata.json").write_text(json.dumps(dict(seeds=args.seeds,steps=args.steps,config=CONFIGS,
        python=sys.version,torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,verification=ver,device="CPU",dtype="float64",train_n=128,test_n=256),indent=2))
    plots(q,l,m,rows,summ)

if __name__=="__main__":main()
