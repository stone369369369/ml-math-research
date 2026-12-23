"""Reproducible CPU gradient-flow pilot. Run: python study.py."""
from pathlib import Path
import csv
import json
import platform
import time
import numpy as np
import scipy
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "results"


def make_problem(name, seed=0):
    rng = np.random.default_rng(seed)
    if name == "quadratic":
        A = np.diag([1., 100.])
        return (lambda p: float(.5 * p @ A @ p),
                lambda p: A @ p, lambda p: A.copy(), np.ones(2), 3.)
    if name == "logistic":
        X = rng.normal(size=(128, 2)) * [1., 12.]
        y = (rng.random(len(X)) < 1/(1+np.exp(-(X @ [.8, .09])))).astype(float)
        reg = .05
        def prob(p):
            z = X @ p
            return np.exp(-np.logaddexp(0, -z))
        def loss(p):
            return float(np.mean(np.logaddexp(0, X @ p)-y*(X @ p)) + reg/2*(p@p))
        def grad(p):
            return X.T @ (prob(p)-y)/len(y)+reg*p
        def hess(p):
            s = prob(p)
            return X.T @ ((s*(1-s))[:, None]*X)/len(y)+reg*np.eye(2)
        return loss, grad, hess, np.array([1., .8]), 3.
    if name == "tanh":
        x = np.linspace(-2, 2, 128)
        y = 2*np.tanh(1.4*x-.3)+.4+.05*rng.normal(size=x.size)
        reg = .01
        def factors(p):
            a,w,b,c = p
            u = np.tanh(w*x+b)
            d = 1-u*u
            r = a*u+c-y
            J = np.stack([u, a*d*x, a*d, np.ones_like(x)], axis=1)
            return a,u,d,r,J
        def loss(p):
            r = factors(p)[3]
            return float(.5*np.mean(r*r)+reg/2*(p@p))
        def grad(p):
            _,_,_,r,J = factors(p)
            return J.T@r/len(x)+reg*p
        def hess(p):
            a,u,d,r,J = factors(p)
            B = np.zeros((len(x),4,4))
            B[:,0,1] = B[:,1,0] = d*x
            B[:,0,2] = B[:,2,0] = d
            D = -2*a*u*d
            B[:,1,1] = D*x*x
            B[:,1,2] = B[:,2,1] = D*x
            B[:,2,2] = D
            return J.T@J/len(x) + np.mean(r[:,None,None]*B,axis=0)+reg*np.eye(4)
        return loss,grad,hess,np.array([1.,.25,-.2,1.])+rng.normal(0,.15,4),6.
    raise ValueError(name)


def integrate(problem, method, *, rtol=1e-3, atol=1e-6, fixed=.01,
              gamma=1.8, refresh=1, max_trials=100000):
    loss,grad,hess,p,T = problem
    p = p.copy()
    t = 0.; h = .2; Hcap = np.inf
    cap = method in ("hybrid", "hybrid_stale", "curvature")
    controlled = method in ("hybrid", "hybrid_stale", "error_only")
    times=[t]; states=[p.copy()]; losses=[loss(p)]; step_sizes=[]
    ng=nh=nl=rejected=trials=0; last_refresh=-1; done=True
    start=time.perf_counter()
    while t < T-1e-12:
        trials += 1
        if trials > max_trials:
            done=False; break
        if cap and (last_refresh < 0 or len(step_sizes)-last_refresh >= refresh):
            Hcap = gamma / max(np.max(np.abs(np.linalg.eigvalsh(hess(p)))),1e-12)
            nh += 1
            last_refresh=len(step_sizes)
        if method == "fixed":
            step = min(fixed,T-t)
        elif method == "curvature":
            step = min(Hcap, .5, T-t)
        else:
            step = min(h,Hcap,.5,T-t)
        if step < 1e-12:
            done=False; break
        g=grad(p); ng+=1
        full=p-step*g
        if controlled:
            half=p-.5*step*g
            candidate=half-.5*step*grad(half); ng+=1
            scale=atol+rtol*np.maximum(np.abs(p),np.abs(candidate))
            err=float(np.sqrt(np.mean(((candidate-full)/scale)**2)))
            # First-order Euler step doubling: local error O(h^2).
            factor=float(np.clip(.9/max(err,1e-16)**.5,.2,2.)) if np.isfinite(err) else .2
        else:
            candidate=full; err=0.; factor=1.
        val=loss(candidate); nl+=1
        if not np.isfinite(val) or val>1e16:
            if not controlled:
                done=False; break
        # Identical acceptance conditions for all error-controlled variants.
        if controlled and (not np.isfinite(err) or err>1 or not np.isfinite(val) or val>losses[-1]+1e-12):
            rejected+=1
            h=step*min(.5,factor)
            continue
        if not np.isfinite(val):
            done=False; break
        p=candidate; t=min(T,t+step)
        times.append(t); states.append(p.copy()); losses.append(val); step_sizes.append(step)
        h=step*factor
    return dict(t=np.array(times),p=np.array(states),loss=np.array(losses),
                steps=len(step_sizes),grad_calls=ng,hess_calls=nh,loss_calls=nl,
                rejected=rejected,complete=bool(done and abs(t-T)<1e-10),
                elapsed_s=time.perf_counter()-start,step_sizes=np.array(step_sizes))


def rk45(problem, rtol, atol):
    loss,grad,_,p,T=problem
    start=time.perf_counter()
    sol=solve_ivp(lambda t,z:-grad(z),(0,T),p,method="RK45",rtol=rtol,atol=atol,
                  max_step=.5)
    elapsed=time.perf_counter()-start
    vals=np.array([loss(z) for z in sol.y.T])
    return dict(t=sol.t,p=sol.y.T,loss=vals,steps=len(sol.t)-1,grad_calls=sol.nfev,
                hess_calls=0,loss_calls=0,rejected=None,complete=bool(sol.success),
                elapsed_s=elapsed,step_sizes=np.diff(sol.t))


def reference(problem, name):
    _,grad,_,p,T=problem
    if name=="quadratic":
        return lambda t: p*np.exp(-np.array([1.,100.])*t)
    sol=solve_ivp(lambda t,z:-grad(z),(0,T),p,method="DOP853",rtol=1e-11,
                  atol=1e-13,max_step=.02,dense_output=True)
    check=solve_ivp(lambda t,z:-grad(z),(0,T),p,method="DOP853",rtol=1e-12,
                  atol=1e-14,max_step=.01,dense_output=True)
    assert sol.success and check.success
    grid=np.linspace(0,T,101)
    assert np.max(np.abs(sol.sol(grid)-check.sol(grid))) < 1e-8
    return check.sol


def metric(run, ref):
    # Compare on each accepted grid; endpoint errors comparable across methods.
    expected=np.stack([ref(float(t)) for t in run["t"]])
    err=np.linalg.norm(run["p"]-expected,axis=1)
    return {k:run[k] for k in ("steps","grad_calls","hess_calls","loss_calls","rejected","complete","elapsed_s")} | {
        "final_t":float(run["t"][-1]),"final_loss":float(run["loss"][-1]),
        "terminal_error":float(err[-1]) if run["complete"] else None,
        "max_accepted_grid_error":float(max(err)),
        "loss_increases":int(np.sum(np.diff(run["loss"])>1e-10)),
        "work_proxy_hess4":run["grad_calls"]+4*run["hess_calls"],
        "min_step":float(min(run["step_sizes"])) if run["steps"] else None,
        "max_step":float(max(run["step_sizes"])) if run["steps"] else None}


def main():
    OUT.mkdir(exist_ok=True)
    rows=[]; trajectories={}
    configs=[
        ("Euler .01","fixed",{"fixed":.01}),
        ("Euler .1","fixed",{"fixed":.1}),
        ("Curvature only","curvature",{}),
        ("Error only","error_only",{}),
        ("Hybrid","hybrid",{}),
        ("Hybrid refresh 5","hybrid_stale",{"refresh":5}),
        ("RK45","rk45",{}),
    ]
    for name in ("quadratic","logistic","tanh"):
        for seed in ([0] if name=="quadratic" else [0,1,2,3,4]):
            problem=make_problem(name,seed); ref=reference(problem,name)
            for label,method,opts in configs:
                run=rk45(problem,1e-3,1e-6) if method=="rk45" else integrate(problem,method,**opts)
                m=metric(run,ref)
                rows.append(dict(problem=name,seed=seed,method=label,rtol=1e-3,**m))
                if seed==0:
                    trajectories[name,label]=run
            # Tolerance sensitivity: same acceptance rule, different tolerance.
            for tol in (1e-2,1e-4):
                for label,method in (("Error only","error_only"),("Hybrid","hybrid")):
                    run=integrate(problem,method,rtol=tol,atol=tol*1e-3)
                    rows.append(dict(problem=name,seed=seed,method=label,rtol=tol,**metric(run,ref)))
    with open(OUT/"metrics.csv","w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    summary=[]
    for name in ("quadratic","logistic","tanh"):
        for tol in (1e-3,1e-2,1e-4):
            labels=[x[0] for x in configs] if tol==1e-3 else ["Error only","Hybrid"]
            for label in labels:
                group=[r for r in rows if r["problem"]==name and r["method"]==label and r["rtol"]==tol]
                ok=[r for r in group if r["complete"]]
                data=dict(problem=name,method=label,rtol=tol,n=len(group),completed=len(ok))
                for key in ("steps","grad_calls","hess_calls","rejected","loss_increases","work_proxy_hess4","terminal_error","elapsed_s"):
                    vals=[r[key] for r in (ok if key=="terminal_error" else group) if r[key] is not None]
                    data[key+"_mean"]=float(np.mean(vals)) if vals else None
                    if key=="terminal_error":
                        data[key+"_sd"]=float(np.std(vals,ddof=1)) if len(vals)>1 else None
                summary.append(data)
    (OUT/"summary.json").write_text(json.dumps({"versions":{"python":platform.python_version(),
        "numpy":np.__version__,"scipy":scipy.__version__,"matplotlib":matplotlib.__version__},
        "summary":summary},indent=2)+"\n")
    colors={"Euler .01":"#1f77b4","Euler .1":"#ff7f0e","Curvature only":"#2ca02c",
            "Error only":"#d62728","Hybrid":"#9467bd","Hybrid refresh 5":"#8c564b","RK45":"#e377c2"}
    fig,ax=plt.subplots(2,3,figsize=(13,7),layout="constrained")
    for j,name in enumerate(("quadratic","logistic","tanh")):
        for label in ("Euler .01","Euler .1","Curvature only","Error only","Hybrid","RK45"):
            run=trajectories[name,label]
            ax[0,j].plot(run["t"],run["loss"],label=label + (" (failed)" if not run["complete"] else ""),
                         color=colors[label],linestyle="--" if label=="Hybrid" else "-")
            if label in ("Curvature only","Error only","Hybrid","RK45"):
                ax[1,j].step(run["t"][1:],run["step_sizes"],where="post",label=label,color=colors[label],linestyle="--" if label=="Hybrid" else "-")
        ax[0,j].set_title(name.capitalize()+" (seed 0)")
        ax[0,j].set_yscale("log"); ax[0,j].set_ylabel("Objective")
        if name=="quadratic": ax[0,j].set_ylim(1e-3,200)
        ax[1,j].set_yscale("log"); ax[1,j].set_ylabel("Accepted step");ax[1,j].set_xlabel("Flow time")
        for a in ax[:,j]: a.grid(alpha=.25)
    ax[0,0].legend(fontsize=7);ax[1,0].legend(fontsize=7)
    fig.savefig(OUT/"trajectories.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(13,4.2),layout="constrained")
    marks={"Euler .01":"o","Euler .1":"x","Curvature only":"s","Error only":"^",
           "Hybrid":"D","Hybrid refresh 5":"P","RK45":"*"}
    for a,name in zip(ax,("quadratic","logistic","tanh")):
        for r in summary:
            if r["problem"]!=name or r["rtol"]!=1e-3 or not r["completed"]: continue
            a.scatter(r["work_proxy_hess4_mean"],r["terminal_error_mean"],s=65,
                      marker=marks[r["method"]],color=colors[r["method"]],label=r["method"])
        a.set(xscale="log",yscale="log",title=name.capitalize(),
              xlabel="Work proxy: gradients + 4 × Hessians",ylabel="Mean terminal parameter error")
        a.grid(alpha=.25,which="both")
    ax[2].legend(fontsize=7,loc="best")
    fig.savefig(OUT/"work_accuracy.png",dpi=150);plt.close(fig)
    print("Wrote",len(rows),"runs; completed",sum(r["complete"] for r in rows))
    for r in summary:
        if r["rtol"]==1e-3:
            print(r["problem"],r["method"],"completed",r["completed"],"/",r["n"],
                  "g",round(r["grad_calls_mean"],1),"H",round(r["hess_calls_mean"],1),
                  "error",r["terminal_error_mean"],"reject",r["rejected_mean"])

if __name__=="__main__":
    main()
