"""Reproducible activation comparison; NumPy analytic backpropagation and HVP."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
import csv, itertools, json, platform, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
ACTS = ("sigmoid", "relu", "softplus")
SEEDS = (11, 23, 37, 53, 71)
STEPS = 100
LR = 0.1
CHECKPOINTS = (0, 10, 50, 100)
THRESHOLD = 0.01

def sigmoid(z):
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1/(1+e), e/(1+e))

def activation(z, name):
    s = sigmoid(z)
    e = np.exp(-np.abs(z))
    d = e/(1+e)**2
    if name == "sigmoid":
        return s, d, d*(1-2*s)
    if name == "softplus":
        return np.logaddexp(0., z), s, d
    return np.maximum(z, 0), (z > 0).astype(float), np.zeros_like(z)

def init(d, width, depth, seed, gain=1., bias=0.):
    rng = np.random.default_rng(seed)
    sizes = [d] + [width]*depth + [1]
    return [(rng.standard_normal((a,b))*((gain if i<depth else 1.)/np.sqrt(a)),
             np.full(b, bias if i<depth else 0.))
            for i,(a,b) in enumerate(zip(sizes[:-1],sizes[1:]))]

def forward(params, x, name):
    a=[x]; zs=[]; ds=[]; dds=[]
    for w,b in params[:-1]:
        z=a[-1]@w+b
        h,d,dd=activation(z,name)
        a.append(h); zs.append(z); ds.append(d); dds.append(dd)
    logit=a[-1]@params[-1][0]+params[-1][1]
    return a,zs,ds,dds,logit

def loss(logit,y):
    return np.mean(np.logaddexp(0., np.where(y==1,-logit,logit)))

def grad(params,x,y,name):
    a,zs,ds,_,z=forward(params,x,name)
    # stable signed derivative: avoids subtracting a rounded probability from 1
    delta=np.where(y==1,-sigmoid(-z),sigmoid(z))/len(x)
    gs=[]
    for i in reversed(range(len(params))):
        gs.append((a[i].T@delta,delta.sum(axis=0)))
        if i: delta=(delta@params[i][0].T)*ds[i-1]
    return list(reversed(gs)), (a,zs,ds,z)

def hvp(params,v,x,y,name):
    a,zs,ds,dds,z=forward(params,x,name)
    ra=[np.zeros_like(x)]; rz=[]
    for i,((w,b),(vw,vb)) in enumerate(zip(params,v)):
        r=ra[i]@w+a[i]@vw+vb
        rz.append(r)
        if i<len(params)-1: ra.append(ds[i]*r)
    delta=np.where(y==1,-sigmoid(-z),sigmoid(z))/len(x)
    e=np.exp(-np.abs(z))
    rdelta=(e/(1+e)**2)*rz[-1]/len(x)
    out=[]
    for i in reversed(range(len(params))):
        out.append((ra[i].T@delta+a[i].T@rdelta,rdelta.sum(axis=0)))
        if i:
            w=params[i][0]; vw=v[i][0]
            upstream=delta@w.T
            rdelta=(rdelta@w.T+delta@vw.T)*ds[i-1]+upstream*dds[i-1]*rz[i-1]
            delta=upstream*ds[i-1]
    return list(reversed(out))

def flat(p):
    return np.concatenate([v.ravel() for pair in p for v in pair])

def unflat(v,p):
    i=0; out=[]
    for w,b in p:
        out.append((v[i:i+w.size].reshape(w.shape),v[i+w.size:i+w.size+b.size].reshape(b.shape)))
        i+=w.size+b.size
    assert i==len(v)
    return out

def add(p,v,scale):
    return [(w+scale*a,b+scale*c) for (w,b),(a,c) in zip(p,v)]

def data(kind,seed):
    if kind=="synthetic":
        rng=np.random.default_rng(seed)
        x=rng.normal(size=(384,8))
        score=x[:,0]*x[:,1]+0.7*x[:,2]-0.5*x[:,3]+0.3*rng.normal(size=len(x))
        y=(score>0).astype(float)
        xt,xv,yt,yv=train_test_split(x,y,test_size=128,random_state=seed,stratify=y)
    else:
        d=load_digits()
        keep=np.isin(d.target,[3,8])
        x=d.data[keep]/16.; y=(d.target[keep]==8).astype(float)
        xt,xv,yt,yv=train_test_split(x,y,test_size=.25,random_state=seed,stratify=y)
    mu=xt.mean(0); sd=xt.std(0); sd=np.where(sd<1e-8,1.,sd)
    return (xt-mu)/sd,yt[:,None],(xv-mu)/sd,yv[:,None]

def write_csv(name,rows):
    with (OUT/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def scalar():
    rows=[]
    for name,z in itertools.product(ACTS,[-1000.,-20.,-4.,-2.,-1.,0.,1.,2.,4.,20.,1000.]):
        f,d,dd=activation(np.array(z),name)
        rows.append(dict(activation=name,z=z,value=float(f),first=float(d),second=None if name=="relu" and z==0 else float(dd)))
    write_csv("scalar.csv",rows)
    depth_rows=[]
    for name,z,k in itertools.product(ACTS,[-2.,0.,2.],[1,2,4,8,16,32]):
        _,d,_=activation(np.array(z),name)
        depth_rows.append(dict(activation=name,z=z,depth=k,derivative_product=float(d**k),classical_derivative=not(name=="relu" and z==0)))
    write_csv("depth.csv",depth_rows)
    # ReLU at kink: loss is BCE with y=0 and logit=ReLU(t).
    kink=[]
    for h in [1e-1,1e-2,1e-3,1e-4,1e-5]:
        for name in ACTS:
            def g(t):
                a,d,_=activation(np.array(t),name)
                return float(sigmoid(a)*d)
            kink.append(dict(activation=name,h=h,gradient_left=g(-h),gradient_right=g(h),central_gradient_difference=(g(h)-g(-h))/(2*h)))
    write_csv("kink.csv",kink)

def curvature():
    rows=[]
    x=np.array([[.2,-.7],[1.1,.4],[-.4,.8],[.9,-.2]])
    y=np.array([[0.],[1.],[1.],[0.]])
    for seed,name in itertools.product(SEEDS,ACTS):
        p=init(2,3,1,seed,1.,.3)
        for step in [0,20]:
            if step:
                for _ in range(step): p=add(p,grad(p,x,y,name)[0],-LR)
            d=len(flat(p)); eye=np.eye(d)
            H=np.column_stack([flat(hvp(p,unflat(e,p),x,y,name)) for e in eye])
            # Central differences independently approximate each gradient column.
            eps=1e-5
            Hfd=np.column_stack([(flat(grad(add(p,unflat(e,p),eps),x,y,name)[0])-flat(grad(add(p,unflat(e,p),-eps),x,y,name)[0]))/(2*eps) for e in eye])
            sym=np.max(np.abs(H-H.T))
            eig=np.linalg.eigvalsh((H+H.T)/2)
            margin=min(np.min(np.abs(z)) for z in forward(p,x,name)[1])
            rows.append(dict(seed=seed,activation=name,step=step,parameters=d,min_abs_preactivation=margin,min_eigenvalue=eig[0],max_eigenvalue=eig[-1],negative_eigenvalues=int(np.sum(eig<-1e-8)),symmetry_max_error=sym,fd_max_error=np.max(np.abs(H-Hfd))))
    write_csv("curvature.csv",rows)
    return rows

def train():
    rows=[]; failures=[]
    for kind,seed in itertools.product(("synthetic","digits_3_vs_8"),SEEDS):
        x,y,xt,yt=data(kind,seed)
        for depth,gain,bias,name in itertools.product((2,8),(1.,np.sqrt(2)),(0.,-2.),ACTS):
            p=init(x.shape[1],24,depth,seed,gain,bias)
            for step in range(STEPS+1):
                gs,(_,zs,ds,z)=grad(p,x,y,name)
                l=loss(z,y)
                if not(np.isfinite(l) and np.isfinite(flat(gs)).all() and np.isfinite(flat(p)).all()):
                    failures.append(dict(dataset=kind,seed=seed,depth=depth,gain=float(gain),bias=bias,activation=name,failed_step=step))
                    break
                if step in CHECKPOINTS:
                    zt=forward(p,xt,name)[-1]
                    first=np.linalg.norm(gs[0][0]); last=np.linalg.norm(gs[-2][0])
                    rows.append(dict(dataset=kind,seed=seed,depth=depth,gain=float(gain),bias=bias,activation=name,step=step,train_loss=l,test_loss=loss(zt,yt),test_accuracy=np.mean((zt>=0)==yt),first_grad=first,last_hidden_grad=last,first_last_ratio=first/last if last>0 else None,small_slope_share=np.mean([np.mean(d<THRESHOLD) for d in ds]),zero_slope_share=np.mean([np.mean(d==0) for d in ds]),batch_inactive_unit_share=np.mean([np.mean(np.all(d==0,axis=0)) for d in ds]),preactivation_rms=np.sqrt(np.mean([np.mean(a*a) for a in zs]))))
                if step<STEPS: p=add(p,gs,-LR)
    write_csv("training.csv",rows)
    if failures: write_csv("failures.csv",failures)
    else: (OUT/"failures.csv").write_text("dataset,seed,depth,gain,bias,activation,failed_step\n")
    return rows,failures

def summarize(rows,failures,curv):
    final=[r for r in rows if r["step"]==STEPS]
    summary=[]
    for key in itertools.product(("synthetic","digits_3_vs_8"),(2,8),(1.,np.sqrt(2)),(0.,-2.),ACTS):
        group=[r for r in final if tuple(r[k] for k in ("dataset","depth","gain","bias","activation"))==key]
        base=dict(zip(("dataset","depth","gain","bias","activation"),key))
        base["completed"]=len(group); base["planned"]=len(SEEDS)
        for metric in ("test_accuracy","test_loss","first_grad","small_slope_share","batch_inactive_unit_share"):
            vals=[r[metric] for r in group]
            base[metric+"_mean"]=float(np.mean(vals)) if vals else None
            base[metric+"_sd"]=float(np.std(vals,ddof=1)) if len(vals)>1 else None
        summary.append(base)
    write_csv("summary.csv",summary)
    paired=[]
    for key in itertools.product(("synthetic","digits_3_vs_8"),(2,8),(1.,np.sqrt(2)),(0.,-2.)):
        group=[r for r in final if tuple(r[k] for k in ("dataset","depth","gain","bias"))==key]
        for a,b in itertools.combinations(ACTS,2):
            aa={r["seed"]:r for r in group if r["activation"]==a}; bb={r["seed"]:r for r in group if r["activation"]==b}
            ids=sorted(aa.keys()&bb.keys())
            diff=[aa[i]["test_accuracy"]-bb[i]["test_accuracy"] for i in ids]
            paired.append(dict(zip(("dataset","depth","gain","bias"),key))|dict(a=a,b=b,n_pairs=len(ids),accuracy_delta_mean=np.mean(diff) if diff else None,accuracy_delta_sd=np.std(diff,ddof=1) if len(diff)>1 else None))
    write_csv("paired.csv",paired)
    audit=dict(planned_runs=2*len(SEEDS)*2*2*2*3,completed_runs=len(final),failed_runs=len(failures),checkpoint_rows=len(rows),max_hessian_symmetry_error=max(r["symmetry_max_error"] for r in curv),max_hessian_fd_error=max(r["fd_max_error"] for r in curv),python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,matplotlib=matplotlib.__version__)
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    return summary

def plots(rows,summary,curv):
    z=np.linspace(-6,6,401)
    fig,ax=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    colors={"sigmoid":"#087f8c","relu":"#d97706","softplus":"#6654ce"}
    for name in ACTS:
        values=activation(z,name)
        for k,a in enumerate(ax):
            yy=values[k].copy()
            if name=="relu" and k>0: yy[np.isclose(z,0)]=np.nan
            a.plot(z,yy,label=name,color=colors[name])
    for a,t in zip(ax,("Activation","First derivative","Second derivative")):
        a.set(title=t,xlabel="Preactivation z");a.axvline(0,c=".7",lw=.8);a.grid(alpha=.2);a.legend()
    fig.savefig(OUT/"activation.svg");plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for i,kind in enumerate(("synthetic","digits_3_vs_8")):
        for j,metric in enumerate(("test_accuracy","first_grad")):
            a=ax[i,j]
            for name in ACTS:
                for depth,style in [(2,"-"),(8,"--")]:
                    means=[]
                    for step in CHECKPOINTS:
                        vals=[r[metric] for r in rows if r["dataset"]==kind and r["activation"]==name and r["depth"]==depth and r["bias"]==0 and r["gain"]==1 and r["step"]==step]
                        means.append(np.mean(vals) if vals else np.nan)
                    a.plot(CHECKPOINTS,means,style,marker="o",color=colors[name],label=f"{name}, d={depth}")
            if metric=="first_grad": a.set_yscale("symlog",linthresh=1e-10)
            a.set(title=f"{kind}: {metric}",xlabel="SGD step");a.grid(alpha=.2);a.legend(fontsize=7)
    fig.savefig(OUT/"training.svg");plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for a,metric in zip(ax,("min_eigenvalue","max_eigenvalue")):
        for j,name in enumerate(ACTS):
            for step,offset in [(0,-.12),(20,.12)]:
                vals=[r[metric] for r in curv if r["activation"]==name and r["step"]==step]
                a.scatter(np.full(len(vals),j+offset),vals,c=colors[name],marker="o" if step==0 else "x")
        a.axhline(0,c=".6",lw=.8);a.set_xticks(range(3),ACTS);a.set_title(metric+" (o init, x step 20)");a.grid(alpha=.2)
    fig.savefig(OUT/"curvature.svg");plt.close(fig)

def verify():
    rng=np.random.default_rng(12); x=rng.normal(size=(7,3)); y=(rng.random((7,1))>.5).astype(float)
    log=[]
    for name in ACTS:
        z=np.array([-3.,-1.,-.2,.2,1.,3.]); h=1e-5
        f,d,dd=activation(z,name)
        fd=(activation(z+h,name)[0]-activation(z-h,name)[0])/(2*h)
        fdd=(activation(z+h,name)[1]-activation(z-h,name)[1])/(2*h)
        assert np.max(np.abs(d-fd))<1e-8 and np.max(np.abs(dd-fdd))<1e-8
        p=init(3,4,2,7,1.,.2); vec=rng.normal(size=len(flat(p)));vec/=np.linalg.norm(vec);v=unflat(vec,p)
        g,_=grad(p,x,y,name)
        l=lambda p:loss(forward(p,x,name)[-1],y)
        err=abs((l(add(p,v,h))-l(add(p,v,-h)))/(2*h)-flat(g)@vec)
        hv_err=np.max(np.abs(flat(hvp(p,v,x,y,name))-(flat(grad(add(p,v,h),x,y,name)[0])-flat(grad(add(p,v,-h),x,y,name)[0]))/(2*h)))
        assert err<1e-8 and hv_err<1e-7
        log.append(f"{name}: scalar first error={max(abs(d-fd)):.3e}; second error={max(abs(dd-fdd)):.3e}; directional loss gradient error={err:.3e}; HVP error={hv_err:.3e}")
    (OUT/"tests.txt").write_text("\n".join(log)+"\nAll NumPy checks passed.\n")
    print("\n".join(log))

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    verify(); scalar(); c=curvature(); rows,fail=train(); summary=summarize(rows,fail,c); plots(rows,summary,c)
    print((OUT/"audit.json").read_text())
