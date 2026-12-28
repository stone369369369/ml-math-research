"""Reproducible finite-difference gradient checking; CPU, deterministic inputs."""
from pathlib import Path
import csv
import json
import platform
import numpy as np

OUT = Path(__file__).resolve().parent / "results"
STEPS = 10.0 ** np.arange(-12, 0, dtype=float)
ETA = 1e-5
SEED = 20261228
N_REPEATS = 20

def data(q):
    return np.array([1., -2.], dtype=q.dtype)

def unpack(q):
    return q[:4].reshape(2, 2), q[4:6], q[6:8], q[8]

def cubic(q):
    z = q[0]
    return z*z*z

def cubic_grad(q):
    return np.array([3*q[0]**2], dtype=q.dtype)

def linear(q):
    x = data(q)
    r = x @ q - q.dtype.type(1.)
    return q.dtype.type(.5)*r*r

def linear_grad(q):
    x = data(q)
    return (x @ q - q.dtype.type(1.))*x

def bce(q):
    # y=1, stable log(1+exp(-z)); no probability clipping.
    return np.logaddexp(q.dtype.type(0.), -q[0])

def bce_grad(q):
    one = q.dtype.type(1.)
    return np.array([-one/(one + np.exp(q[0]))], dtype=q.dtype)

def mlp(q):
    W,b,v,c = unpack(q)
    a = np.tanh(W @ data(q) + b)
    r = v @ a + c - q.dtype.type(.3)
    return q.dtype.type(.5)*r*r

def mlp_grad(q):
    W,b,v,c = unpack(q)
    x = data(q)
    a = np.tanh(W @ x + b)
    r = v @ a + c - q.dtype.type(.3)
    d = r*v*(q.dtype.type(1.) - a*a)
    return np.concatenate([np.outer(d,x).ravel(), d, r*a, [r]]).astype(q.dtype)

CASES = {
    "cubic": (cubic, cubic_grad, np.array([2.])),
    "linear_regression": (linear, linear_grad, np.array([.4,-.2])),
    "logistic_bce": (bce, bce_grad, np.array([.7])),
    "tanh_mlp": (mlp, mlp_grad, np.array([.2,-.1,.3,.4,.1,-.2,.7,-.5,.05])),
}

def finite_gradient(f, q, h, method="central", scaled=False):
    """Perturb one coordinate at a time; evaluate loss in the requested dtype."""
    q = np.asarray(q)
    d = q.dtype.type
    out = np.empty(q.size, dtype=q.dtype)
    f0 = f(q) if method == "forward" else None
    for i in range(q.size):
        hi = d(h*max(1.,abs(float(q[i]))) if scaled else h)
        if hi <= 0:
            raise ValueError("step must be positive and representable")
        p = q.copy(); m = q.copy()
        p[i] += hi; m[i] -= hi
        if method == "central":
            out[i] = (f(p)-f(m))/(d(2.)*hi)
        elif method == "forward":
            out[i] = (f(p)-f0)/hi
        elif method == "five_point":
            pp = q.copy(); mm = q.copy()
            pp[i] += d(2.)*hi; mm[i] -= d(2.)*hi
            out[i] = ((f(mm)-f(pp))+d(8.)*(f(p)-f(m)))/(d(12.)*hi)
        else:
            raise ValueError(method)
    return out

def errors(numerical, analytical):
    n = np.asarray(numerical, dtype=np.float64)
    a = np.asarray(analytical, dtype=np.float64)
    diff = n-a
    return float(np.max(np.abs(diff))), float(np.linalg.norm(diff)/max(1e-15,np.linalg.norm(a)))

def pass_check(n,a,atol=1e-8,rtol=1e-5):
    # Componentwise, using manual/AD reference magnitude; stable near zero.
    return bool(np.all(np.abs(n-a) <= atol+rtol*np.abs(a)))

def write_csv(path, rows):
    with path.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def slope(rows, name, method, dtype, lo=1e-3, hi=1e-1):
    sel = [r for r in rows if r["case"]==name and r["method"]==method
           and r["dtype"]==dtype and lo*(1-1e-12)<=r["h"]<=hi*(1+1e-12)
           and r["max_abs_error"]>0]
    return float(np.polyfit(np.log10([r["h"] for r in sel]),
                            np.log10([r["max_abs_error"] for r in sel]),1)[0]) if len(sel)>=2 else None

def run():
    OUT.mkdir(exist_ok=True)
    rows = []
    methods = ["forward","central","five_point"]
    for name,(f,g,q64) in CASES.items():
        reference = g(q64)
        for dtype in (np.float32,np.float64):
            q = q64.astype(dtype)
            for method in methods:
                for h in STEPS:
                    n = finite_gradient(f,q,h,method)
                    absolute,relative = errors(n,reference)
                    rows.append(dict(case=name,dtype=np.dtype(dtype).name,method=method,
                                     h=float(h),max_abs_error=absolute,relative_l2=relative))
    write_csv(OUT/"sweep.csv",rows)
    best = []
    for name in CASES:
        for dtype in ("float32","float64"):
            for method in methods:
                r = min((r for r in rows if r["case"]==name and r["dtype"]==dtype
                         and r["method"]==method),key=lambda r:r["max_abs_error"])
                best.append(r)
    # Sensitivity across deterministic random initializations, all coordinates.
    rng = np.random.default_rng(SEED)
    f,g,q = CASES["tanh_mlp"]
    samples = [rng.normal(0,.6,q.shape) for _ in range(N_REPEATS)]
    repeats=[]
    for dtype in (np.float32,np.float64):
        for h in STEPS:
            es = [errors(finite_gradient(f,p.astype(dtype),h),g(p))[0] for p in samples]
            repeats.append(dict(dtype=np.dtype(dtype).name,h=float(h),n=N_REPEATS,
                              median=float(np.median(es)),q10=float(np.quantile(es,.1)),
                              q90=float(np.quantile(es,.9)),maximum=float(max(es))))
    write_csv(OUT/"random_mlp.csv",repeats)
    # Directional probes and a deliberately incorrect backward pass.
    a = g(q); n = finite_gradient(f,q,ETA)
    wrong=a.copy(); j=int(np.argmax(np.abs(a))); wrong[j] *= -1
    probes=[]
    for i in range(8):
        d=rng.normal(size=q.size); d/=np.linalg.norm(d)
        fd=(f(q+ETA*d)-f(q-ETA*d))/(2*ETA)
        probes.append(dict(probe=i,finite=float(fd),manual=float(a@d),abs_error=float(abs(fd-a@d))))
    # Scaling control at unequal parameter magnitudes; use a smooth loss
    # with different magnitudes but nondegenerate local derivatives.
    def scaled_loss(t):
        return np.sin(t[0]/1000.)+np.exp(t[1])
    t=np.array([1000.,.2]); ag=np.array([np.cos(1.)/1000.,np.exp(.2)])
    scaling={}
    for dtype in (np.float32,np.float64):
        for k,scale in [("absolute",False),("relative",True)]:
            scale_n=finite_gradient(scaled_loss,t.astype(dtype),1e-5,scaled=scale)
            scaling[f"{np.dtype(dtype).name}_{k}"]={"approximation":scale_n.astype(float).tolist(),
                           "component_abs_errors":np.abs(scale_n.astype(float)-ag).tolist()}
    relu=lambda p:np.maximum(p[0],p.dtype.type(0.))
    kink=float(finite_gradient(relu,np.array([0.]),ETA)[0])
    examples={name:{"parameters":q.tolist(),"loss":float(f(q)),"manual":g(q).tolist(),
                    "central_h_1e-5":finite_gradient(f,q,ETA).tolist()}
              for name,(f,g,q) in CASES.items()}
    summary=dict(environment={"python":platform.python_version(),"numpy":np.__version__,
                              "float32_eps":float(np.finfo(np.float32).eps),
                              "float64_eps":float(np.finfo(np.float64).eps)},
                 design={"seed":SEED,"random_mlp_initializations":N_REPEATS,
                         "sweep_rows":len(rows),"steps":STEPS.tolist(),"fixed_check_h":ETA,
                         "atol":1e-8,"rtol":1e-5},
                 examples=examples,best=best,
                 slopes={name:{method:None if name=="cubic" and method=="five_point" else slope(rows,name,method,"float64",
                              lo=1e-2 if method=="five_point" else 1e-3)
                              for method in methods} for name in ("cubic","logistic_bce","tanh_mlp")},
                 random_mlp_best_median={d:min((r for r in repeats if r["dtype"]==d),key=lambda r:r["median"])
                                         for d in ("float32","float64")},
                 bug={"correct_pass":pass_check(n,a),"wrong_pass":pass_check(n,wrong),
                      "flipped_coordinate":j,"correct_max_abs":errors(n,a)[0],
                      "wrong_max_abs":errors(n,wrong)[0]},directional_probes=probes,
                 relative_step_control=scaling,
                 relu_at_zero={"central":kink,"chosen_subgradient":0.0})
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary

def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"svg.fonttype":"none","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    with (OUT/"sweep.csv").open() as fp: rows=list(csv.DictReader(fp))
    with (OUT/"random_mlp.csv").open() as fp: rr=list(csv.DictReader(fp))
    fig,axs=plt.subplots(1,3,figsize=(13.6,4.2),layout="constrained")
    colors={"forward":"#d97706","central":"#2563eb","five_point":"#059669"}
    for method,color in colors.items():
        sub=[r for r in rows if r["case"]=="logistic_bce" and r["dtype"]=="float64" and r["method"]==method]
        axs[0].loglog([float(r["h"]) for r in sub],[float(r["max_abs_error"]) or np.nan for r in sub],".-",color=color,label=method.replace("_"," "))
    axs[0].set_title("A. BCE: stencil order (float64)")
    axs[0].legend(frameon=False,fontsize=9)
    for dtype,color in [("float32","#c2410c"),("float64","#2563eb")]:
        sub=[r for r in rows if r["case"]=="tanh_mlp" and r["method"]=="central" and r["dtype"]==dtype]
        axs[1].loglog([float(r["h"]) for r in sub],[float(r["max_abs_error"]) or np.nan for r in sub],".-",color=color,label=dtype)
        sub=[r for r in rr if r["dtype"]==dtype]
        h=np.array([float(r["h"]) for r in sub])
        axs[2].loglog(h,[float(r["median"]) for r in sub],".-",color=color,label=dtype)
        axs[2].fill_between(h,[float(r["q10"]) for r in sub],[float(r["q90"]) for r in sub],color=color,alpha=.15)
    axs[1].set_title("B. Fixed MLP: central difference"); axs[1].legend(frameon=False,fontsize=9)
    axs[2].set_title("C. 20 MLPs: median, 10–90% band"); axs[2].legend(frameon=False,fontsize=9)
    for ax in axs:
        ax.set_xlabel("Step size h")
        ax.set_ylabel("Maximum absolute gradient error")
        ax.grid(True,which="major",alpha=.18)
    fig.savefig(OUT/"error_curves.svg")
    plt.close(fig)

if __name__ == "__main__":
    s=run(); plot()
    print(json.dumps({k:s[k] for k in ("design","slopes","bug","random_mlp_best_median")},indent=2))
