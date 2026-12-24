"""Reproducible CPU experiments: initialization Jacobians and digits training."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import csv
import json
import platform
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

OUT = Path(__file__).resolve().parent / "results"
ACTS = ("sigmoid", "relu", "softplus")
DEPTHS = (1, 5, 10, 20, 40)
SEEDS = tuple(range(20))
N = 32

def activate(z, kind):
    sig = lambda x: np.exp(-np.logaddexp(0., -x))
    if kind == "sigmoid":
        a = sig(z)
        return a, a * (1-a)
    if kind == "relu":
        return np.maximum(z, 0.), (z > 0.).astype(float)
    if kind == "softplus":
        return np.logaddexp(0., z), sig(z)
    raise ValueError(kind)

def propagate(seed, kind, gain=1., bias=0., orthogonal=False):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=N)
    v = rng.normal(size=N); v /= np.linalg.norm(v)
    J = np.eye(N)
    rows = []
    for depth in range(1, max(DEPTHS)+1):
        raw = rng.normal(size=(N,N))
        if orthogonal:
            Q, R = np.linalg.qr(raw)
            W = gain * Q * np.sign(np.diag(R))
        else:
            W = gain * raw / np.sqrt(N)
        z = W@a + bias
        a, d = activate(z, kind)
        J = (d[:,None]*W)@J
        if depth in DEPTHS:
            sv = np.linalg.svd(J, compute_uv=False)
            rows.append(dict(seed=seed, activation=kind, gain=gain, bias=bias,
                             weight="orthogonal" if orthogonal else "gaussian",depth=depth,
                             vjp_norm=float(np.linalg.norm(J.T@v)),
                             rms_sv=float(np.linalg.norm(sv)/np.sqrt(N)),
                             max_sv=float(sv[0]), relative_rank=int(np.sum(sv>sv[0]*1e-8)) if sv[0]>0 else 0,
                             small_derivative_fraction=float(np.mean(d<.01)),
                             zero_derivative_fraction=float(np.mean(d==0)),
                             rms_activation=float(np.sqrt(np.mean(a*a)))))
    return rows

def forward(x, weights, biases, kind):
    acts=[x]; ds=[]
    for W,b in zip(weights[:-1],biases[:-1]):
        a,d=activate(acts[-1]@W+b,kind)
        acts.append(a); ds.append(d)
    logits=acts[-1]@weights[-1]+biases[-1]
    logp=logits-np.logaddexp.reduce(logits,axis=1,keepdims=True)
    return acts,ds,logp

def gradient(x,y,weights,biases,kind):
    acts,ds,logp=forward(x,weights,biases,kind)
    delta=np.exp(logp); delta[np.arange(len(y)),y]-=1; delta/=len(y)
    gw=[None]*len(weights); gb=[None]*len(weights)
    for i in range(len(weights)-1,-1,-1):
        gw[i]=acts[i].T@delta; gb[i]=delta.sum(axis=0)
        if i: delta=(delta@weights[i].T)*ds[i-1]
    return -logp[np.arange(len(y)),y].mean(),gw,gb

def train(seed,kind,depth,gain,xtr,ytr,xte,yte):
    rng=np.random.default_rng(seed)
    shapes=[64]*(depth+1)+[10]
    weights=[rng.normal(size=(i,j))*(gain if l<depth else 1.)/np.sqrt(i)
             for l,(i,j) in enumerate(zip(shapes[:-1],shapes[1:]))]
    biases=[np.zeros(j) for j in shapes[1:]]
    rows=[]
    for epoch in range(31):
        if epoch in (0,1,5,10,20,30):
            loss,gw,_=gradient(xtr,ytr,weights,biases,kind)
            _,_,lp=forward(xte,weights,biases,kind)
            rows.append(dict(seed=seed,activation=kind,depth=depth,gain=gain,epoch=epoch,
                             train_loss=float(loss),test_loss=float(-lp[np.arange(len(yte)),yte].mean()),
                             test_accuracy=float(np.mean(lp.argmax(axis=1)==yte)),
                             first_weight_grad=float(np.linalg.norm(gw[0])),
                             last_weight_grad=float(np.linalg.norm(gw[-1]))))
        if epoch==30: break
        order=rng.permutation(len(ytr))
        for idx in np.array_split(order,int(np.ceil(len(order)/128))):
            _,gw,gb=gradient(xtr[idx],ytr[idx],weights,biases,kind)
            for W,b,dW,db in zip(weights,biases,gw,gb):
                W-=.05*dW; b-=.05*db
    return rows

def save_csv(name, rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def stats(values):
    a=np.array(values)
    return dict(mean=float(a.mean()),sd=float(a.std(ddof=1)),median=float(np.median(a)),
                q25=float(np.quantile(a,.25)),q75=float(np.quantile(a,.75)),n=len(a))

def main():
    OUT.mkdir(exist_ok=True)
    # One-factor ablations relative to common gain=1, bias=0, Gaussian baseline.
    configs=[(a,g,0.,False) for a in ACTS for g in (1.,np.sqrt(2),2.)]
    configs += [(a,1.,b,False) for a in ACTS for b in (-2.,2.)]
    configs += [(a,1.,0.,True) for a in ACTS]
    rows=[r for a,g,b,o in configs for seed in SEEDS for r in propagate(seed,a,g,b,o)]
    assert all(np.isfinite(r["vjp_norm"]) for r in rows)
    save_csv("propagation.csv",rows)
    summary=[]
    for a,g,b,o in configs:
        for dep in DEPTHS:
            match=[r for r in rows if (r["activation"],r["gain"],r["bias"],r["weight"],r["depth"])==(a,g,b,"orthogonal" if o else "gaussian",dep)]
            summary.append(dict(activation=a,gain=float(g),bias=b,weight="orthogonal" if o else "gaussian",depth=dep,
               **{k:stats([r[k] for r in match]) for k in ("vjp_norm","rms_sv","max_sv","relative_rank","small_derivative_fraction","zero_derivative_fraction","rms_activation")}))
    X,y=load_digits(return_X_y=True)
    xtr,xte,ytr,yte=train_test_split(X/16.,y,test_size=.25,random_state=2026,stratify=y)
    mu=xtr.mean(axis=0); sd=xtr.std(axis=0); sd=np.where(sd<1e-8,1.,sd)
    xtr=(xtr-mu)/sd; xte=(xte-mu)/sd
    conditions=[(a,d,1.) for a in ACTS for d in (4,12)]+[("relu",d,np.sqrt(2)) for d in (4,12)]
    training=[r for a,d,g in conditions for seed in range(5) for r in train(seed,a,d,g,xtr,ytr,xte,yte)]
    assert all(np.isfinite(r["train_loss"]) for r in training)
    save_csv("training.csv",training)
    ts=[]
    for a,d,g in conditions:
        for epoch in (0,1,5,10,20,30):
            match=[r for r in training if (r["activation"],r["depth"],r["gain"],r["epoch"])==(a,d,g,epoch)]
            ts.append(dict(activation=a,depth=d,gain=float(g),epoch=epoch,**{k:stats([r[k] for r in match]) for k in ("test_accuracy","train_loss","test_loss","first_weight_grad","last_weight_grad")}))
    out=dict(environment=dict(python=platform.python_version(),numpy=np.__version__,matplotlib=matplotlib.__version__,sklearn=sklearn.__version__),
             rows=len(rows),training_rows=len(training),train_n=len(ytr),test_n=len(yte),propagation=summary,training=ts)
    (OUT/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    # Publication-readable figures from computed aggregates, not illustrative data.
    fig,axs=plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    for a in ACTS:
        rs=[r for r in summary if r["activation"]==a and r["gain"]==1 and r["bias"]==0 and r["weight"]=="gaussian"]
        for ax,k in zip(axs,("vjp_norm","rms_sv")):
            ax.plot(DEPTHS,[max(r[k]["median"],1e-35) for r in rs],marker="o",label=a)
            ax.fill_between(DEPTHS,[max(r[k]["q25"],1e-35) for r in rs],[max(r[k]["q75"],1e-35) for r in rs],alpha=.15)
            ax.set_yscale("log"); ax.set_xlabel("Hidden layers"); ax.grid(alpha=.25); ax.legend()
    axs[0].set_ylabel("Vector–Jacobian product norm"); axs[1].set_ylabel("RMS singular value")
    fig.suptitle("Initialization signal propagation: median and interquartile range (20 seeds)")
    fig.savefig(OUT/"propagation.svg"); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4.2),layout="constrained",sharey=True)
    for ax,d in zip(axs,(4,12)):
        for a,dep,g in conditions:
            if dep!=d: continue
            rs=[r for r in ts if (r["activation"],r["depth"],r["gain"])==(a,d,g)]
            ep=[r["epoch"] for r in rs]; m=np.array([r["test_accuracy"]["mean"] for r in rs]); s=np.array([r["test_accuracy"]["sd"] for r in rs])
            ax.plot(ep,m,marker="o",label=f"{a}, gain={g:.2f}"); ax.fill_between(ep,np.maximum(0,m-s),np.minimum(1,m+s),alpha=.12)
        ax.set_title(f"{d} hidden layers"); ax.set_xlabel("Epoch"); ax.grid(alpha=.25); ax.legend(fontsize=8)
    axs[0].set_ylabel("Held-out accuracy"); fig.suptitle("Digits classification: mean ± sample SD (5 seeds)")
    fig.savefig(OUT/"training.svg"); plt.close(fig)
    print(f"Completed {len(configs)*len(SEEDS)} propagation trajectories, {len(conditions)*5} training runs.")
    print(json.dumps(out["environment"]))

if __name__=="__main__":
    main()
