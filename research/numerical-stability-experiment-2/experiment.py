"""Paired floating-point experiments; NumPy CPU, no network or datasets."""
from pathlib import Path
import csv, json, platform
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "results"
DTYPES = [np.float16, np.float32, np.float64]
GRID = np.array([-1000,-750,-710,-100,-90,-50,-30,-20,-17,-12,-11,-10,-5,-1,-.01,0,.01,1,5,10,11,12,17,20,30,50,90,100,710,750,1000], dtype=np.float64)
SEEDS = [11, 22, 33, 44, 55]
OFFSETS = [-1000,-100,0,100,1000]
SCALES = [.1,1,50]

def softplus(z, method):
    if method == "direct": return np.log(1+np.exp(z))
    if method == "log1p_only": return np.log1p(np.exp(z))
    if method == "shift_only": return np.maximum(z,0)+np.log(1+np.exp(-np.abs(z)))
    if method == "stable": return np.maximum(z,0)+np.log1p(np.exp(-np.abs(z)))
    raise ValueError(method)

def sigmoid(z):
    t=np.exp(-np.abs(z))
    return np.where(z>=0, 1/(1+t), t/(1+t))

def bce(z,y,method):
    if method in ("direct", "stable_sigmoid"):
        p=1/(1+np.exp(-z)) if method=="direct" else sigmoid(z)
        return -y*np.log(p)-(1-y)*np.log(1-p)
    if method=="subtract": return softplus(z,"stable")-y*z
    if method=="stable": return softplus((1-2*y)*z,"stable")
    raise ValueError(method)

def bce_gradient(z,y,method):
    if method=="direct":
        p=1/(1+np.exp(-z))
        return (-y/p+(1-y)/(1-p))*p*(1-p)
    if method=="subtract": return sigmoid(z)-y
    if method=="stable":
        s=1-2*y
        return s*sigmoid(s*z)
    raise ValueError(method)

def softmax(z,method):
    if method=="direct":
        e=np.exp(z); return e/np.sum(e,axis=-1,keepdims=True,dtype=z.dtype)
    x=z-np.max(z,axis=-1,keepdims=True)
    e=np.exp(x)
    if method=="shifted": return e/np.sum(e,axis=-1,keepdims=True,dtype=z.dtype)
    if method=="wide_sum":
        return (e.astype(np.float64)/np.sum(e,axis=-1,keepdims=True,dtype=np.float64)).astype(z.dtype)
    raise ValueError(method)

def metrics(out, ref, original=None):
    a=np.asarray(out,dtype=np.float64); r=np.asarray(ref,dtype=np.float64)
    finite=bool(np.isfinite(a).all())
    d={"finite":int(finite),"absolute_error":None,"relative_error":None,"original_error":None,"quantization_error":None,"zero_lost":None}
    if finite:
        d["absolute_error"]=float(np.max(np.abs(a-r)))
        # Infinity-norm relative error; zero reference is marked unavailable.
        norm=float(np.max(np.abs(r)))
        if norm>0: d["relative_error"]=d["absolute_error"]/norm
        d["zero_lost"]=int(np.any((a==0)&(r!=0)))
        if original is not None:
            d["original_error"]=float(np.max(np.abs(a-original)))
    if original is not None: d["quantization_error"]=float(np.max(np.abs(r-original)))
    return d

def dump_csv(path, rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)

def scalar_cases():
    rows=[]
    for dtype in DTYPES:
        for z0 in GRID:
            z=np.array(z0,dtype=dtype); q=z.astype(np.float64)
            for method in ("direct","log1p_only","shift_only","stable"):
                out=softplus(z,method)
                rows.append(dict(function="softplus",dtype=dtype.__name__,method=method,z=float(z0),quantized=float(z),output=float(out),**metrics(out,softplus(q,"stable"),softplus(z0,"stable"))))
            for y0 in (0,1):
                y=np.array(y0,dtype=dtype); yr=float(y)
                for method in ("direct","stable_sigmoid","subtract","stable"):
                    out=bce(z,y,method)
                    rows.append(dict(function="bce",dtype=dtype.__name__,method=method,z=float(z0),quantized=float(z),y=y0,output=float(out),**metrics(out,bce(q,yr,"stable"),bce(z0,yr,"stable"))))
                for method in ("direct","subtract","stable"):
                    g=bce_gradient(z,y,method)
                    rows.append(dict(function="bce_gradient",dtype=dtype.__name__,method=method,z=float(z0),quantized=float(z),y=y0,output=float(g),**metrics(g,bce_gradient(q,yr,"stable"),bce_gradient(z0,yr,"stable"))))
    return rows

def vector_cases():
    rows=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        base=rng.normal(size=8); values=rng.normal(size=8)
        for scale in SCALES:
            for offset in OFFSETS:
                x0=scale*base+offset
                original=softmax(x0,"shifted")
                for dtype in DTYPES:
                    x=x0.astype(dtype); ref=softmax(x.astype(np.float64),"shifted")
                    for method in ("direct","shifted","wide_sum"):
                        p=softmax(x,method); d=metrics(p,ref,original)
                        # Attention output accumulated in float64 to isolate errors in weights.
                        att=float(p.astype(np.float64)@values)
                        rows.append(dict(function="softmax",dtype=dtype.__name__,method=method,seed=seed,scale=scale,offset=offset,logits=json.dumps(x.tolist()),probabilities=json.dumps(p.tolist()),**d,normalization_error=abs(float(p.astype(np.float64).sum())-1) if d["finite"] else None,attention_error=abs(att-float(ref@values)) if d["finite"] else None))
    return rows

def anchors():
    rows=[]
    for dtype in DTYPES:
        z=np.array(1000,dtype=dtype)
        x=np.array([1000,1001,1002],dtype=dtype)
        for label, a, b in [
            ("softplus(1000)",softplus(z,"direct"),softplus(z,"stable")),
            ("softmax([1000,1001,1002])",softmax(x,"direct"),softmax(x,"shifted")),
            ("bce(1000,0)",bce(z,np.array(0,dtype=dtype),"direct"),bce(z,np.array(0,dtype=dtype),"stable")),
            ("bce(-1000,1)",bce(-z,np.array(1,dtype=dtype),"direct"),bce(-z,np.array(1,dtype=dtype),"stable"))]:
            rows.append(dict(dtype=dtype.__name__,case=label,direct=str(a),stable=str(b)))
    return rows

def training():
    """Factorial forward/gradient ablation. Abort on first invalid loss/gradient."""
    rows=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        X=rng.normal(size=(256,4)).astype(np.float32)
        teacher=np.array([1,-2,.5,1],dtype=np.float32)
        y=(X@teacher+rng.normal(scale=.3,size=256)>0).astype(np.float32)
        X=np.column_stack([X,np.ones(len(X),dtype=np.float32)])
        w0=rng.normal(scale=.1,size=5).astype(np.float32)
        for bias in (0.,20.,-20.,1000.,-1000.):
            for fwd in ("direct","stable"):
                for backward in ("direct","stable"):
                    w=w0.copy(); w[-1]=bias
                    first=last=None; failed=None; reason=""; completed=0
                    for step in range(201):
                        z=X@w
                        # Float64 accumulation: keep scalar reduction out of the ablation.
                        loss=float(np.mean(bce(z,y,fwd),dtype=np.float64))
                        if step==0: first=loss
                        if not np.isfinite(loss):
                            failed=step; reason="loss";break
                        last=loss
                        if step==200: break
                        gz=bce_gradient(z,y,backward); grad=X.T@gz/np.float32(len(y))
                        if not np.isfinite(grad).all():
                            failed=step; reason="gradient";break
                        w-=np.float32(.5)*grad
                        completed+=1
                    rows.append(dict(seed=seed,initial_bias=bias,forward=fwd,gradient=backward,updates=completed,failed_step=failed,reason=reason,initial_loss=first,last_finite_loss=last,completed=int(failed is None)))
    return rows

def aggregate(rows):
    result=[]
    for key in sorted(set((r["function"],r["dtype"],r["method"]) for r in rows)):
        sample=[r for r in rows if (r["function"],r["dtype"],r["method"])==key]
        fine=[r for r in sample if r["finite"]]
        rel=[r["relative_error"] for r in fine if r["relative_error"] is not None]
        result.append(dict(function=key[0],dtype=key[1],method=key[2],n=len(sample),finite=len(fine),finite_rate=len(fine)/len(sample),max_absolute_error=max((r["absolute_error"] for r in fine),default=None),median_relative_error=float(np.median(rel)) if rel else None,max_relative_error=max(rel,default=None),lost_nonzero=sum(r["zero_lost"] for r in fine),max_quantization_error=max(r["quantization_error"] for r in sample),max_attention_error=max((r["attention_error"] for r in fine),default=None) if key[0]=="softmax" else None,max_normalization_error=max((r["normalization_error"] for r in fine),default=None) if key[0]=="softmax" else None))
    return result

def plot(summary, train):
    fig,axes=plt.subplots(2,2,figsize=(10,7.5),layout="constrained")
    axes=axes.ravel()
    for ax,fun,methods in zip(axes[:3],["softplus","bce","softmax"],[["direct","log1p_only","shift_only","stable"],["direct","stable_sigmoid","subtract","stable"],["direct","shifted","wide_sum"]]):
        for j,m in enumerate(methods):
            rate=[next(r["finite_rate"] for r in summary if r["function"]==fun and r["method"]==m and r["dtype"]==d.__name__) for d in DTYPES]
            ax.bar(np.arange(3)+(j-(len(methods)-1)/2)*.19,rate,width=.18,label=m)
        ax.set(title=fun,ylabel="Finite cases / all cases",ylim=(0,1.08),xticks=range(3),xticklabels=["FP16","FP32","FP64"]);ax.legend(fontsize=8,loc="lower right")
    ax=axes[3]; labels=["direct/direct","direct/stable","stable/direct","stable/stable"]
    bias=[0.,20.,-20.,1000.,-1000.]
    for label in labels:
        f,g=label.split("/")
        rate=[np.mean([r["completed"] for r in train if r["initial_bias"]==b and r["forward"]==f and r["gradient"]==g]) for b in bias]
        ax.plot(range(5),rate,marker="o",label=label)
    ax.set(title="Logistic training ablation",ylabel="Completed runs / all seeds",ylim=(-.05,1.08),xticks=range(5),xticklabels=[str(int(b)) for b in bias],xlabel="Initial bias");ax.legend(fontsize=7)
    fig.savefig(OUT/"stability.svg");plt.close(fig)

def main():
    OUT.mkdir(exist_ok=True)
    with np.errstate(over="ignore",under="ignore",divide="ignore",invalid="ignore"):
        scalar=scalar_cases(); vector=vector_cases(); anchor=anchors(); train=training()
    summary=aggregate(scalar+vector)
    dump_csv(OUT/"scalar.csv",scalar);dump_csv(OUT/"softmax.csv",vector);dump_csv(OUT/"anchors.csv",anchor);dump_csv(OUT/"training.csv",train)
    # Strict JSON: CSV explicitly preserves inf/nan for failed cases; JSON only has finite aggregates.
    tr=[]
    for bias in (0.,20.,-20.,1000.,-1000.):
        for f in ("direct","stable"):
            for g in ("direct","stable"):
                s=[r for r in train if r["initial_bias"]==bias and r["forward"]==f and r["gradient"]==g]
                done=[r for r in s if r["completed"]]
                tr.append(dict(bias=bias,forward=f,gradient=g,n=len(s),completed=len(done),mean_initial_loss=float(np.mean([r["initial_loss"] for r in done])) if done else None,mean_final_loss=float(np.mean([r["last_finite_loss"] for r in done])) if done else None))
    report=dict(environment=dict(python=platform.python_version(),numpy=np.__version__,platform=platform.platform()),scalar_rows=len(scalar),softmax_rows=len(vector),training_runs=len(train),aggregates=summary,training=tr)
    (OUT/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    plot(summary,train)
    print(f"{len(scalar)} scalar comparisons; {len(vector)} vector comparisons; {len(train)} training runs")
if __name__=="__main__": main()
