"""Controlled numerical experiments. Run from any directory: python study.py."""
from pathlib import Path
import csv, json, platform, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "results"
SEEDS = [11, 23, 37, 53, 71]
METHODS = [(False, False), (True, False), (False, True), (True, True)]
SCENARIOS = {"clean": (0., 0.), "attention_shift": (100., 0.),
             "logit_shift": (0., 100.), "both_shifts": (100., 100.)}

def softmax(z, shifted=True, accum=None):
    a = np.asarray(z, dtype=accum)
    if shifted:
        a = a - np.max(a, axis=-1, keepdims=True)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        e = np.exp(a)
        return e / np.sum(e, axis=-1, keepdims=True, dtype=a.dtype)

def loss_grad(z, y, direct=True, probability_shift=True, accum=None):
    """Unreduced row loss and exact-formula logit gradient of selected graph."""
    a = np.asarray(z, dtype=accum)
    rows = np.arange(len(y))
    p = softmax(a, shifted=direct or probability_shift)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        if direct:
            s = a - a.max(axis=-1, keepdims=True)
            loss = np.log(np.exp(s).sum(axis=-1, dtype=a.dtype)) - s[rows, y]
            g = p.copy()
            g[rows, y] -= 1
        else:
            loss = -np.log(p[rows, y])
            d = np.zeros_like(p)
            d[rows, y] = -1 / p[rows, y]
            g = p * (d - (p*d).sum(axis=-1, keepdims=True))
    return loss, p, g

def csv_write(name, rows):
    with (OUT/name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def micro():
    rows = []
    for dtype in (np.float16, np.float32, np.float64):
        for kind in ("offset", "gap"):
            for level in (0, 10, 20, 50, 100, 500, 1000):
                for seed in SEEDS:
                    rng = np.random.default_rng(seed)
                    z = rng.normal(size=(128, 16))
                    y = rng.integers(0, 16, size=128)
                    if kind == "offset":
                        z += level
                    else:
                        z[np.arange(len(y)), y] -= level
                    ref_l, ref_p, ref_g = loss_grad(z, y)
                    q = z.astype(dtype)
                    # FP32 compute on already quantized inputs isolates accumulation from quantization.
                    for name, direct, shift, acc in (
                        ("naive_probability", False, False, None),
                        ("shifted_probability", False, True, None),
                        ("direct_shifted", True, True, None),
                        ("direct_fp32", True, True, np.float32)):
                        if name == "direct_fp32" and dtype != np.float16:
                            continue
                        l, p, g = loss_grad(q, y, direct, shift, acc)
                        valid = np.isfinite(l) & np.isfinite(g).all(-1) & np.isfinite(p).all(-1)
                        pv = np.isfinite(p).all(-1)
                        rows.append(dict(dtype=dtype.__name__, stress=kind, level=level, seed=seed,
                                         method=name, valid_rows=int(valid.sum()), total=len(y),
                                         finite_probability_rows=int(pv.sum()),
                                         mean_loss_abs_error=float(np.mean(np.abs(l[valid]-ref_l[valid]))) if valid.any() else None,
                                         mean_gradient_l2_error=float(np.linalg.norm(g[valid]-ref_g[valid], axis=1).mean()) if valid.any() else None,
                                         mean_probability_l1_error=float(np.abs(p[pv]-ref_p[pv]).sum(-1).mean()) if pv.any() else None))
    csv_write("micro.csv", rows)
    return rows

def dataset(seed, n=320, t=6, d=8):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n,t,d)).astype(np.float32)
    signal = x[:,:,0].mean(1)+0.7*x[:,:,1].mean(1)
    y = (signal > 0).astype(int)
    return x[:256], y[:256], x[256:], y[256:]

def initialize(seed, d=8, h=12):
    rng = np.random.default_rng(seed+1000)
    def w(a,b): return (rng.normal(size=(a,b))/np.sqrt(a)).astype(np.float32)
    return dict(Wq=w(d,d), Wk=w(d,d), Wv=w(d,d), Wo=w(d,d),
                W1=w(d,h), b1=np.zeros(h,np.float32), W2=w(h,d),
                b2=np.zeros(d,np.float32), Wc=w(d,2), bc=np.zeros(2,np.float32))

def outer_sum(a,b):
    return np.einsum("bti,btj->ij", a,b)

def forward_backward(x, y, w, stable_a, stable_l, offsets=(0.,0.), gradient=True):
    d=x.shape[-1]; scale=np.float32(1/np.sqrt(d))
    q=x@w["Wq"]; k=x@w["Wk"]; v=x@w["Wv"]
    s=(q@k.transpose(0,2,1))*scale + np.float32(offsets[0])
    a=softmax(s,stable_a)
    u=a@v; r=x+u@w["Wo"]
    f=np.tanh(r@w["W1"]+w["b1"])
    b=r+f@w["W2"]+w["b2"]
    h=b.mean(1)
    z=h@w["Wc"]+w["bc"]+np.float32(offsets[1])
    l,p,g=loss_grad(z,y,stable_l,False)
    if not np.isfinite(l).all() or not np.isfinite(g).all() or not np.isfinite(a).all():
        return None, None, None
    if not gradient:
        return float(l.mean()), float((p.argmax(1)==y).mean()), None
    g=g/len(y); grads={}
    grads["Wc"]=h.T@g; grads["bc"]=g.sum(0)
    db=np.broadcast_to((g@w["Wc"].T)[:,None,:]/x.shape[1], b.shape)
    grads["W2"]=outer_sum(f,db); grads["b2"]=db.sum((0,1))
    df=(db@w["W2"].T)*(1-f*f)
    grads["W1"]=outer_sum(r,df); grads["b1"]=df.sum((0,1))
    dr=db+df@w["W1"].T
    grads["Wo"]=outer_sum(u,dr); du=dr@w["Wo"].T
    da=du@v.transpose(0,2,1); dv=a.transpose(0,2,1)@du
    ds=a*(da-(da*a).sum(-1,keepdims=True))*scale
    dq=ds@k; dk=ds.transpose(0,2,1)@q
    grads["Wq"]=outer_sum(x,dq); grads["Wk"]=outer_sum(x,dk); grads["Wv"]=outer_sum(x,dv)
    return float(l.mean()), float((p.argmax(1)==y).mean()), grads

def training():
    rows=[]; traces=[]
    for seed in SEEDS:
        x,y,xt,yt=dataset(seed)
        for scenario,offsets in SCENARIOS.items():
            for sa,sl in METHODS:
                w=initialize(seed); steps=80; failed=None; initial=None
                name=f"A{int(sa)}_L{int(sl)}"
                for step in range(steps):
                    # identical injected shifts begin after 20 normal steps
                    off=offsets if step>=20 else (0.,0.)
                    loss,acc,g=forward_backward(x,y,w,sa,sl,off)
                    if loss is None or not all(np.isfinite(v).all() for v in g.values()):
                        failed=step; break
                    if initial is None: initial=loss
                    norm=float(np.sqrt(sum(np.sum(v.astype(np.float64)**2) for v in g.values())))
                    traces.append(dict(seed=seed,scenario=scenario,method=name,step=step,loss=loss,gradient_norm=norm))
                    for key in w: w[key]-=np.float32(.08)*g[key]
                # clean stable evaluation of last finite checkpoint; only completed runs compared.
                loss,acc,_=forward_backward(xt,yt,w,True,True,gradient=False)
                rows.append(dict(seed=seed,scenario=scenario,method=name,completed=int(failed is None),
                                 first_failure_step=failed,initial_train_loss=initial,
                                 checkpoint_test_loss=loss,checkpoint_test_accuracy=acc))
    csv_write("training.csv",rows); csv_write("traces.csv",traces)
    return rows

def attention_probe():
    rows=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed); q=rng.normal(size=(32,8,16)); k=rng.normal(size=q.shape); v=rng.normal(size=q.shape)
        for scale in (1.,10.,50.,100.):
            scores=(q@k.transpose(0,2,1))/4*scale
            ref=softmax(scores)@v
            for dtype in (np.float16,np.float32):
                for shift in (False,True):
                    a=softmax(scores.astype(dtype),shift)
                    out=a.astype(np.float64)@v
                    ok=np.isfinite(out).all(-1)
                    rows.append(dict(seed=seed,dtype=dtype.__name__,scale=scale,shifted=int(shift),
                                     finite_rows=int(ok.sum()),total=ok.size,
                                     output_rmse=float(np.sqrt(np.mean((out[ok]-ref[ok])**2))) if ok.any() else None))
    csv_write("attention.csv",rows)
    return rows

def report(micro, train, att):
    def aggregate(rows,key):
        return {str(k): [r for r in rows if key(r)==k] for k in sorted(set(map(key,rows)))}
    mt=[]
    for (dtype,stress,level,method) in sorted(set((r["dtype"],r["stress"],r["level"],r["method"]) for r in micro)):
        rr=[r for r in micro if (r["dtype"],r["stress"],r["level"],r["method"])==(dtype,stress,level,method)]
        n=sum(r["valid_rows"] for r in rr)
        mt.append(dict(dtype=dtype,stress=stress,level=level,method=method,valid_fraction=n/sum(r["total"] for r in rr),
                       loss_mae=sum(r["mean_loss_abs_error"]*r["valid_rows"] for r in rr if r["valid_rows"])/n if n else None))
    tt=[]
    for scenario in SCENARIOS:
        for sa,sl in METHODS:
            method=f"A{int(sa)}_L{int(sl)}"; rr=[r for r in train if r["scenario"]==scenario and r["method"]==method]
            ok=[r for r in rr if r["completed"]]
            tt.append(dict(scenario=scenario,method=method,completed=len(ok),total=len(rr),
                           mean_test_loss=float(np.mean([r["checkpoint_test_loss"] for r in ok])) if ok else None,
                           sd_test_loss=float(np.std([r["checkpoint_test_loss"] for r in ok],ddof=1)) if len(ok)>1 else None,
                           mean_accuracy=float(np.mean([r["checkpoint_test_accuracy"] for r in ok])) if ok else None))
    aa=[]
    for dtype,scale,shift in sorted(set((r["dtype"],r["scale"],r["shifted"]) for r in att)):
        rr=[r for r in att if (r["dtype"],r["scale"],r["shifted"])==(dtype,scale,shift)]
        aa.append(dict(dtype=dtype,scale=scale,shifted=shift,valid_fraction=sum(r["finite_rows"] for r in rr)/sum(r["total"] for r in rr)))
    summary=dict(runtime={"python":platform.python_version(),"numpy":np.__version__,"matplotlib":matplotlib.__version__},
                 seeds=SEEDS,micro=mt,training=tt,attention=aa)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    fig,axs=plt.subplots(1,3,figsize=(14,4.2),layout="constrained")
    for ax,stress in zip(axs[:2],("offset","gap")):
        for method in ("naive_probability","shifted_probability","direct_shifted","direct_fp32"):
            rr=[r for r in mt if r["dtype"]=="float16" and r["stress"]==stress and r["method"]==method]
            ax.plot([r["level"] for r in rr],[r["valid_fraction"] for r in rr],marker="o",label=method)
        ax.set(xlabel=stress+" magnitude",ylabel="Finite loss + gradient fraction",ylim=(-.05,1.05),xscale="symlog",title="FP16 "+stress+" stress")
        ax.grid(alpha=.25)
    axs[0].legend(fontsize=7)
    a=np.array([[next(r["completed"] for r in tt if r["scenario"]==s and r["method"]==f"A{int(sa)}_L{int(sl)}") for sa,sl in METHODS] for s in SCENARIOS])
    im=axs[2].imshow(a,vmin=0,vmax=5,cmap="viridis")
    axs[2].set_xticks(range(4),[f"A{int(sa)} L{int(sl)}" for sa,sl in METHODS],rotation=30)
    axs[2].set_yticks(range(4),list(SCENARIOS)); axs[2].set_title("Completed training runs (of 5)")
    for i in range(4):
        for j in range(4): axs[2].text(j,i,str(a[i,j]),ha="center",va="center",color="white" if a[i,j]<3 else "black")
    fig.savefig(OUT/"stability.svg"); plt.close(fig)
    print("micro groups",len(micro),"training runs", len(train),"attention groups",len(att))
    for r in tt: print(r)

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        report(micro(),training(),attention_probe())
