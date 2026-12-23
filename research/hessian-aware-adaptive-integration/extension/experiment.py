"""Extension: condition-number sweep and real-data tanh MLP gradient flow."""
import sys
from pathlib import Path
import csv, json, platform, time
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.special import expit
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study import integrate, rk45, metric
OUT = Path(__file__).resolve().parent / "results"

def quadratic(kappa):
    eig = np.geomspace(1., kappa, 10)
    A = np.diag(eig)
    p = np.ones(10)
    problem = (lambda z: float(.5*z@A@z), lambda z: A@z,
               lambda z: A, p, 2.)
    return problem, lambda t: p*np.exp(-eig*t)

def digits_problem(seed, scale, width=6):
    """3 vs 8, train-only PCA and whitening; deterministic full-batch BCE."""
    data = load_digits()
    mask = np.isin(data.target, [3, 8])
    X, y = data.data[mask], (data.target[mask] == 8).astype(float)
    train, test = train_test_split(np.arange(len(y)), test_size=.25,
                                  stratify=y, random_state=seed)
    pca = PCA(n_components=8, whiten=True, svd_solver="full")
    U = pca.fit_transform(X[train])
    V = pca.transform(X[test])
    U[:, 0] *= scale
    V[:, 0] *= scale
    U = np.column_stack([U, np.ones(len(U))])
    V = np.column_stack([V, np.ones(len(V))])
    yt, yv = y[train], y[test]
    k = U.shape[1]
    d = width*(k+1)+1
    reg = .01
    rng = np.random.default_rng(seed)
    W0 = rng.normal(0,.3,(width,k))
    W0[:,0] /= scale
    a0 = rng.normal(0,.3,width)
    p0 = np.column_stack([W0,a0]).ravel()
    p0 = np.r_[p0,0.]
    def factors(p, x):
        blocks = p[:-1].reshape(width,k+1)
        w, a = blocks[:,:k], blocks[:,k]
        z = x@w.T
        u = np.tanh(z)
        q = 1-u*u
        logits = u@a+p[-1]
        return a,u,q,logits
    def jac(p,x):
        a,u,q,z = factors(p,x)
        J = np.empty((len(x),width,k+1))
        J[:,:,:k] = (a*q)[:,:,None]*x[:,None,:]
        J[:,:,k] = u
        return a,u,q,z,np.column_stack([J.reshape(len(x),-1),np.ones(len(x))])
    def loss(p):
        z = factors(p,U)[-1]
        return float(np.mean(np.logaddexp(0,z)-yt*z)+reg/2*(p@p))
    def grad(p):
        _,_,_,z,J = jac(p,U)
        return J.T@(expit(z)-yt)/len(U)+reg*p
    def hess(p):
        a,u,q,z,J = jac(p,U)
        s = expit(z)
        r = s-yt
        H = J.T@((s*(1-s))[:,None]*J)/len(U)+reg*np.eye(d)
        for j in range(width):
            i = j*(k+1)
            ww = r*(-2*a[j]*u[:,j]*q[:,j])
            H[i:i+k,i:i+k] += U.T@(ww[:,None]*U)/len(U)
            wa = U.T@(r*q[:,j])/len(U)
            H[i:i+k,i+k] += wa
            H[i+k,i:i+k] += wa
        return H
    def eval_test(p):
        z = factors(p,V)[-1]
        return float(np.mean((z>=0)==yv)), float(np.mean(np.logaddexp(0,z)-yv*z))
    return (loss,grad,hess,p0,4.),eval_test,len(train),len(test)

def reference(problem):
    _,grad,_,p,T = problem
    args = (lambda t,z:-grad(z),(0,T),p)
    a = solve_ivp(*args,method="DOP853",rtol=1e-11,atol=1e-13,max_step=.025,dense_output=True)
    b = solve_ivp(*args,method="DOP853",rtol=1e-12,atol=1e-14,max_step=.0125,dense_output=True)
    assert a.success and b.success
    grid = np.linspace(0,T,101)
    gap = float(np.max(np.linalg.norm(a.sol(grid)-b.sol(grid),axis=0)))
    assert gap < 1e-8, gap
    return b.sol,gap

def radau(problem,rtol,atol):
    loss,grad,hess,p,T=problem
    start=time.perf_counter()
    sol=solve_ivp(lambda t,z:-grad(z),(0,T),p,method="Radau",
                  jac=lambda t,z:-hess(z),rtol=rtol,atol=atol,max_step=.5)
    elapsed=time.perf_counter()-start
    return dict(t=sol.t,p=sol.y.T,loss=np.array([loss(z) for z in sol.y.T]),
                steps=len(sol.t)-1,grad_calls=sol.nfev,hess_calls=sol.njev,
                loss_calls=0,rejected=None,complete=bool(sol.success and abs(sol.t[-1]-T)<1e-10),
                elapsed_s=elapsed,step_sizes=np.diff(sol.t),lu_calls=sol.nlu)

CONFIGS=[
    ("Euler .01","fixed",{"fixed":.01}),
    ("Curvature only","curvature",{}),
    ("Error only","error_only",{}),
    ("Hybrid","hybrid",{}),
    ("Refresh 5","hybrid_stale",{"refresh":5}),
    ("RK45","rk45",{}),
    ("Radau","radau",{}),
]

def main():
    OUT.mkdir(exist_ok=True)
    rows=[]
    for kind,value,seeds in [("quadratic",10,[0]),("quadratic",100,[0]),("quadratic",1000,[0]),
                             ("digits",1,range(5)),("digits",10,range(5))]:
        for seed in seeds:
            if kind=="quadratic":
                problem,ref=quadratic(value); gap=0.; eval_test=None; ntrain=ntest=None
            else:
                problem,eval_test,ntrain,ntest=digits_problem(seed,value)
                ref,gap=reference(problem)
            loss,grad,hess,p0,T=problem
            eig=np.linalg.eigvalsh(hess(p0))
            for tol in (1e-2,1e-3,1e-4):
                for label,method,opts in CONFIGS:
                    if tol!=1e-3 and label in ("Euler .01","Curvature only"):
                        continue
                    atol=tol*1e-3
                    if method=="rk45":
                        run=rk45(problem,tol,atol)
                    elif method=="radau":
                        run=radau(problem,tol,atol)
                    else:
                        run=integrate(problem,method,rtol=tol,atol=atol,**opts)
                    scores=metric(run,ref)
                    test_acc,test_bce=(eval_test(run["p"][-1]) if eval_test and run["complete"] else (None,None))
                    ref_acc,ref_bce=eval_test(ref(T)) if eval_test else (None,None)
                    init_acc,init_bce=eval_test(p0) if eval_test else (None,None)
                    rows.append(dict(problem=kind,scale=value,seed=seed,method=label,
                                     rtol=tol,atol=atol,ntrain=ntrain,ntest=ntest,parameters=len(p0),
                                     horizon=T,initial_min_eig=float(eig[0]),initial_max_eig=float(eig[-1]),
                                     reference_gap=gap,initial_accuracy=init_acc,initial_test_bce=init_bce,
                                     test_accuracy=test_acc,test_bce=test_bce,reference_accuracy=ref_acc,
                                     reference_test_bce=ref_bce,lu_calls=run.get("lu_calls"),**scores))
            print(kind,value,seed,"reference gap",gap,flush=True)
    with (OUT/"metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[]
    keys=("problem","scale","method","rtol")
    for unique in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
        group=[r for r in rows if tuple(r[k] for k in keys)==unique]
        ok=[r for r in group if r["complete"]]
        row=dict(zip(keys,unique),n=len(group),completed=len(ok))
        for k in ("terminal_error","steps","grad_calls","hess_calls","loss_calls","rejected",
                  "lu_calls","elapsed_s","loss_increases","test_accuracy","test_bce","reference_accuracy",
                  "initial_accuracy","initial_max_eig","initial_min_eig","reference_gap"):
            v=[r[k] for r in (ok if k in ("terminal_error","test_accuracy","test_bce") else group) if r[k] is not None]
            row[k+"_mean"]=float(np.mean(v)) if v else None
            if k=="terminal_error":
                row[k+"_sd"]=float(np.std(v,ddof=1)) if len(v)>1 else None
        summary.append(row)
    (OUT/"summary.json").write_text(json.dumps(dict(
        versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                      sklearn=sklearn.__version__,matplotlib=matplotlib.__version__),
        seeds=[0,1,2,3,4],runs=len(rows),completed=sum(r["complete"] for r in rows),
        summary=summary),indent=2,allow_nan=False)+"\n")
    # Work–accuracy curves at all tolerances; isolate two explicit methods and stiff solver.
    colors={"Error only":"#d55e00","Hybrid":"#0072b2","Refresh 5":"#009e73","RK45":"#cc79a7","Radau":"#333333"}
    fig,axes=plt.subplots(1,3,figsize=(13,4.5),layout="constrained")
    for ax,(problem,scale) in zip(axes,[("quadratic",1000),("digits",1),("digits",10)]):
        for label,color in colors.items():
            grp=sorted([r for r in summary if r["problem"]==problem and r["scale"]==scale
                        and r["method"]==label and r["completed"]==r["n"]],key=lambda r:r["rtol"])
            ax.plot([r["grad_calls_mean"]+4*r["hess_calls_mean"] for r in grp],
                    [r["terminal_error_mean"] for r in grp],marker="o",color=color,label=label)
        ax.set(xscale="log",yscale="log",xlabel="Work proxy (grad + 4 Hessian calls)",
               ylabel="Mean endpoint error",title=(f"Quadratic κ={scale}" if problem=="quadratic" else f"Digits scale={scale}"))
        ax.grid(alpha=.25,which="both")
    axes[-1].legend(fontsize=8); fig.savefig(OUT/"work_accuracy.png",dpi=130);plt.close(fig)
    print("Runs:",len(rows),"complete:",sum(r["complete"] for r in rows))
if __name__=="__main__":
    main()
