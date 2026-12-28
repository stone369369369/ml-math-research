"""Reproduce the BCE-focused Experiment 2 extension. CPU only."""
import csv
import json
import platform
from pathlib import Path
import numpy as np
import mpmath as mp

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DTYPES = (np.float16, np.float32, np.float64)
# Dense around saturation; include large finite magnitudes and subnormal boundary.
MAGNITUDES = np.unique(np.r_[np.arange(0, 100.25, .25), np.arange(101, 1001)])
LOGITS = np.r_[-MAGNITUDES[:0:-1], MAGNITUDES]
ANCHORS = [-1000, -100, -50, -20, -2, 0, 2, 20, 50, 100, 1000]
mp.mp.dps = 100


def methods(z, y):
    """Elementwise operations, strictly using the supplied floating dtype."""
    one, two, zero = (z.dtype.type(k) for k in (1, 2, 0))
    a = one - two*y
    t = a*z
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        p = one/(one + np.exp(-z))
        exp_tail = np.exp(-np.abs(z))
        correction = np.log1p(exp_tail)
        # Stable sigmoid in the signed margin: no subtraction from unity.
        u = np.exp(-np.abs(t))
        sigmoid_t = np.where(t >= zero, one/(one+u), u/(one+u))
        out = {
            "loss": {
                "naive": -y*np.log(p)-(one-y)*np.log(one-p),
                "softplus_minus_yz": np.logaddexp(zero, z)-y*z,
                "max_log1p": (np.maximum(z, zero)-y*z)+correction,
                "signed_logaddexp": np.logaddexp(zero, t),
            },
            "gradient": {
                "chain": (-y/p+(one-y)/(one-p))*p*(one-p),
                "sigmoid_minus_y": p-y,
                "signed_sigmoid": a*sigmoid_t,
            },
            "curvature": {
                "sigmoid_product": p*(one-p),
                "exp_tail": exp_tail/(one+exp_tail)**2,
            },
        }
    assert all(v.dtype == z.dtype for group in out.values() for v in group.values())
    return out


def reference(z, y):
    """100-digit precision; stable piecewise exponent and log1p retain tiny tails."""
    z, a = mp.mpf(float(z)), 1-2*int(y)
    t = a*z
    r = mp.exp(-abs(t))
    loss = max(t, 0)+mp.log1p(r)
    g = a*(1/(1+r) if t >= 0 else r/(1+r))
    h = r/(1+r)**2
    return loss, g, h


def summarize(values, refs, logits, y, dtype):
    finite = np.isfinite(values)
    # True magnitude strictly greater than half a minimum subnormal => nonzero
    # when correctly rounded to nearest. Exact midpoint rounds to even zero.
    half_min_subnormal = mp.mpf(float(np.nextafter(dtype(0), dtype(1))))/2
    representable = np.array([abs(r) > half_min_subnormal for r in refs])
    lost = finite & representable & (values == 0)
    inevitable = finite & ~representable & (values == 0)
    rel = [float(abs(mp.mpf(float(v))-r)/abs(r))
           for v, r, ok, rep in zip(values, refs, finite, representable)
           if ok and rep and r != 0]
    abs_errors = [float(abs(mp.mpf(float(v))-r)) for v,r,ok in zip(values,refs,finite) if ok]
    def first(mask, side):
        candidates = np.abs(logits[mask & ((logits > 0) if side == "positive" else (logits < 0))])
        return float(candidates.min()) if len(candidates) else None
    result = dict(n=len(values), finite=int(finite.sum()),
                  nonfinite=int((~finite).sum()), nan=int(np.isnan(values).sum()),
                  inf=int(np.isinf(values).sum()), lost_representable=int(lost.sum()),
                  zero_below_rounding_threshold=int(inevitable.sum()),
                  max_abs_error_finite=max(abs_errors, default=None),
                  median_rel_error_representable=float(np.median(rel)) if rel else None,
                  max_rel_error_representable=max(rel, default=None))
    for side in ("positive", "negative"):
        result[f"first_nonfinite_abs_{side}"] = first(~finite, side)
        result[f"first_lost_abs_{side}"] = first(lost, side)
        result[f"first_underflow_zero_abs_{side}"] = first(inevitable, side)
    return result


def logistic_hessian():
    X = np.array([[1.,0.],[1.,1.],[1.,-1.]])
    w = np.array([50.,1.])
    y = np.ones(3)
    z = X@w
    v = np.array([1.,-1.])
    outputs = methods(z,y)
    comparison = {}
    for name, d in outputs["curvature"].items():
        H = X.T@(d[:,None]*X)/len(X)
        comparison[name] = dict(diagonal_weights=d.tolist(), hessian=H.tolist(),
                                eigenvalues=np.linalg.eigvalsh(H).tolist(),
                                hvp=(H@v).tolist())
    d = outputs["curvature"]["exp_tail"]
    assert np.allclose(X.T@(d*(X@v))/len(X), np.array(comparison["exp_tail"]["hvp"]), atol=0, rtol=1e-15)
    return dict(X=X.tolist(), w=w.tolist(), y=y.tolist(), logits=z.tolist(),
                v=v.tolist(), comparison=comparison)


def run():
    RESULTS.mkdir(exist_ok=True)
    summary, anchors = [], []
    # Inputs on this grid are exactly representable in all three dtypes.
    refs = {y: list(zip(*(reference(z,y) for z in LOGITS))) for y in (0,1)}
    for dtype in DTYPES:
        z = LOGITS.astype(dtype)
        assert np.array_equal(z.astype(float),LOGITS)
        for label in (0,1):
            y = np.full_like(z,label)
            for i,(quantity, group) in enumerate(methods(z,y).items()):
                for method, values in group.items():
                    summary.append(dict(dtype=np.dtype(dtype).name,y=label,quantity=quantity,method=method,
                                        **summarize(values,refs[label][i],z,label,dtype)))
                    for j in np.flatnonzero(np.isin(z,ANCHORS)):
                        anchors.append(dict(dtype=np.dtype(dtype).name,z=float(z[j]),y=label,
                                            quantity=quantity,method=method,value=float(values[j]),
                                            reference=mp.nstr(refs[label][i][j],20)))
    result = dict(environment=dict(python=platform.python_version(),numpy=np.__version__,
                                    mpmath=mp.__version__,platform=platform.platform()),
                  logits_per_label=len(LOGITS),evaluations=len(LOGITS)*len(summary),
                  reference_decimal_digits=mp.mp.dps,
                  aggregates=summary,logistic_hessian=logistic_hessian())
    (RESULTS/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    with (RESULTS/"anchors.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(anchors[0]));writer.writeheader();writer.writerows(anchors)
    plot(summary)
    print(f"{len(LOGITS)} logits × 2 labels × 3 dtypes; {result['evaluations']} method evaluations.")
    for dtype in DTYPES:
        print(np.dtype(dtype).name,[(m,sum(r["finite"] for r in summary if r["dtype"]==np.dtype(dtype).name and r["quantity"]=="loss" and r["method"]==m)) for m in ("naive","softplus_minus_yz","max_log1p","signed_logaddexp")])
    for z,y in [(0.,1.),(1000.,0.),(-1000.,1.),(1000.,1.),(50.,1.)]:
        d=methods(np.array([z]),np.array([y]))["loss"]
        print(z,y,*(float(v[0]) for v in d.values()))
    return result


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"svg.fonttype":"none", "font.size":10})
    fig,ax=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    names=["naive","softplus_minus_yz","max_log1p","signed_logaddexp"]
    labels=["Naive","Softplus − yz","Max + log1p","Signed logaddexp"]
    colors=["#b34f37","#b39a45","#248a83","#315ba5"]
    categories=("float16","float32","float64")
    naive_rates=[sum(r["finite"] for r in summary if r["dtype"]==d and r["quantity"]=="loss" and r["method"]=="naive")/(2*len(LOGITS))*100 for d in categories]
    stable_rates=[sum(r["finite"] for r in summary if r["dtype"]==d and r["quantity"]=="loss" and r["method"]=="signed_logaddexp")/(2*len(LOGITS))*100 for d in categories]
    indexes=np.arange(3)
    ax[0].bar(indexes-.17,naive_rates,.32,label="Naive BCE",color=colors[0])
    ax[0].bar(indexes+.17,stable_rates,.32,label="All three logit forms",color=colors[3])
    for x,n in zip(indexes,naive_rates):
        ax[0].text(x-.17,n+2,f"{n:.1f}%",ha="center",fontsize=9)
    for x,n in zip(indexes,stable_rates):
        ax[0].text(x+.17,n+2,"100%",ha="center",fontsize=9)
    ax[0].set(xticks=range(3),xticklabels=["FP16","FP32","FP64"],ylim=(0,114),ylabel="Finite loss evaluations (%)",title="A  |  Forward reliability")
    ax[0].legend(fontsize=8,loc="upper left",bbox_to_anchor=(.0,-.13),ncol=2,frameon=False)
    z=np.linspace(0,100,401); y=np.ones_like(z); vals=methods(z,y)["loss"]
    ax[1].semilogy(z,vals["signed_logaddexp"],label="Signed / max + log1p",color=colors[3],linewidth=2)
    for name,label,color,style in zip(names[:2],labels[:2],colors[:2],["--",":"]):
        a=vals[name]; ax[1].semilogy(z,np.where(np.isfinite(a)&(a>0),a,np.nan),label=label,color=color,linewidth=1.8,linestyle=style)
    ax[1].axvline(33.5,color=colors[1],alpha=.8,linestyle=":",linewidth=1)
    ax[1].axvline(36.75,color=colors[0],alpha=.8,linestyle="--",linewidth=1)
    ax[1].text(.04,.05,"Subtractive zero: 33.5\nNaive nonfinite: 36.75\nZero/nonfinite points omitted",transform=ax[1].transAxes,fontsize=8)
    ax[1].set(xlabel="Positive logit z (correct label y=1)",ylabel="Loss (log scale)",title="B  |  FP64 small-loss preservation")
    ax[1].legend(fontsize=8,loc="upper right")
    for a in ax:
        a.grid(axis="y",alpha=.2);a.spines[["top","right"]].set_visible(False)
    fig.savefig(RESULTS/"stability.svg");plt.close(fig)


if __name__ == "__main__":
    run()
