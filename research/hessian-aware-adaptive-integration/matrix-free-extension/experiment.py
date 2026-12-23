"""Matrix-free Krylov curvature diagnostics for gradient-flow integration."""
from pathlib import Path
import csv
import json
import platform
import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit
import scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

class Quadratic:
    def __init__(self, seed, kappa):
        rng = np.random.default_rng(seed)
        self.Q = np.linalg.qr(rng.normal(size=(32,32)))[0]
        self.eig = np.geomspace(1., kappa, 32)
        self.A = (self.Q * self.eig) @ self.Q.T
        self.initial = self.Q @ (np.ones(32)/np.sqrt(32))
        self.T = 2.
        self.name = f"quadratic-{kappa}"
    def loss(self,x): return .5*x@self.A@x
    def grad(self,x): return self.A@x
    def hvp(self,x,v): return self.A@v
    def exact(self,t): return self.Q @ (np.exp(-t*self.eig)*(self.Q.T@self.initial))

class Logistic:
    def __init__(self,seed):
        rng = np.random.default_rng(seed)
        self.X = rng.normal(size=(192,12))*np.geomspace(1,12,12)
        self.y = rng.binomial(1,expit(self.X@rng.normal(size=12)/8))
        self.reg=.05
        self.initial=np.zeros(12)
        self.T=3.
        self.name="logistic"
    def loss(self,x):
        z=self.X@x
        return np.mean(np.logaddexp(0,z)-self.y*z)+.5*self.reg*(x@x)
    def grad(self,x):
        return self.X.T@(expit(self.X@x)-self.y)/len(self.y)+self.reg*x
    def hvp(self,x,v):
        p=expit(self.X@x)
        return self.X.T@(p*(1-p)*(self.X@v))/len(self.y)+self.reg*v

class TanhNet:
    """Full-batch binary classifier on generated nonlinear labels, one hidden layer."""
    def __init__(self,seed):
        rng=np.random.default_rng(seed)
        self.X=rng.normal(size=(256,6))*np.array([1.,1.,1.,2.,3.,8.])
        self.y=rng.binomial(1,expit(2*np.sin(self.X[:,0])+self.X[:,1]*self.X[:,2]))
        self.d=6; self.m=6; self.reg=.01
        self.initial=rng.normal(scale=.25,size=self.d*self.m+2*self.m+1)
        self.T=5.
        self.name="tanh-net"
    def unpack(self,x):
        n=self.d*self.m
        return x[:n].reshape(self.d,self.m),x[n:n+self.m],x[n+self.m:n+2*self.m],x[-1]
    def parts(self,x):
        W,b,a,c=self.unpack(x)
        u=np.tanh(self.X@W+b)
        s=1-u*u
        p=expit(u@a+c)
        return u,s,a,p
    def loss(self,x):
        W,b,a,c=self.unpack(x)
        z=np.tanh(self.X@W+b)@a+c
        return np.mean(np.logaddexp(0,z)-self.y*z)+.5*self.reg*(x@x)
    def grad(self,x):
        u,s,a,p=self.parts(x)
        r=(p-self.y)/len(self.y)
        D=r[:,None]*s*a
        return np.r_[ (self.X.T@D).ravel(), D.sum(0),u.T@r,r.sum()]+self.reg*x
    def hvp(self,x,v):
        """Analytic directional derivative of the full gradient, not Gauss-Newton."""
        u,s,a,p=self.parts(x)
        V,db,da,dc=self.unpack(v)
        du=s*(self.X@V+db)
        ds=-2*u*du
        dz=du@a+u@da+dc
        r=(p-self.y)/len(self.y)
        dr=p*(1-p)*dz/len(self.y)
        dD=dr[:,None]*s*a+r[:,None]*(ds*a+s*da)
        return np.r_[(self.X.T@dD).ravel(),dD.sum(0),du.T@r+u.T@dr,dr.sum()]+self.reg*v

def krylov(hvp, q, m):
    """Symmetric Rayleigh-Ritz projection using fully reorthogonalized Lanczos basis."""
    q=np.asarray(q,dtype=float); q=q/np.linalg.norm(q)
    Q=[]; HQ=[]
    for _ in range(min(m,len(q))):
        Q.append(q)
        w=hvp(q); HQ.append(w)
        B=np.column_stack(Q)
        r=w-B@(B.T@w)
        r-=B@(B.T@r)
        norm=np.linalg.norm(r)
        if norm<=1e-13*max(1.,np.linalg.norm(w)): break
        q=r/norm
    B=np.column_stack(Q); HB=np.column_stack(HQ)
    T=B.T@HB; T=(T+T.T)/2
    eig,U=np.linalg.eigh(T)
    j=np.argmax(np.abs(eig)); u=U[:,j]
    # Residual evaluated from already stored Hessian-vector products.
    res=np.linalg.norm(HB@u-eig[j]*(B@u))
    return float(abs(eig[j])),float(res),len(eig)

def dense_hessian(problem,x):
    I=np.eye(len(x))
    H=np.column_stack([problem.hvp(x,v) for v in I])
    return (H+H.T)/2

METHODS={
    "error-only":(0,0,1.),
    "dense-r5":(-1,5,1.),
    "krylov4-r5":(4,5,1.),
    "krylov8-r5":(8,5,1.),
    "krylov8-inflated-r5":(8,5,1.2),
    "krylov8-inflated-r20":(8,20,1.2),
}
def integrate(problem,method,rtol,seed):
    m,refresh,inflation=METHODS[method]
    x=problem.initial.copy(); t=0.; h=.2; atol=rtol/1000
    ng=nh=nl=accepted=rejected=refreshes=cap_hits=0
    rows=[]; old_loss=problem.loss(x); nl+=1
    rng=np.random.default_rng(seed+973); cap=np.inf
    t0=time.perf_counter(); hist=[[0.,old_loss,0.]]
    last_refresh=-1
    while t < problem.T-1e-13 and accepted+rejected<100000:
        if m and accepted%refresh==0 and accepted!=last_refresh:
            if m==-1:
                H=dense_hessian(problem,x)
                rho=float(np.max(np.abs(np.linalg.eigvalsh(H))))
                count=len(x); res=0.
            else:
                rho,res,count=krylov(lambda v:problem.hvp(x,v),rng.normal(size=len(x)),m)
            nh+=count; refreshes+=1
            cap=1.8/max(inflation*rho,1e-12)
            rows.append((t,x.copy(),rho,res))
            last_refresh=accepted
        trial=min(h,cap,.5,problem.T-t)
        if trial<=1e-13: break
        cap_hits+=int(cap < min(h,.5,problem.T-t)-1e-14)
        g=problem.grad(x); mid=x-.5*trial*g
        full=x-trial*g; half=mid-.5*trial*problem.grad(mid); ng+=2
        error=np.sqrt(np.mean(((half-full)/(atol+rtol*np.maximum(abs(x),abs(half))))**2))
        new_loss=problem.loss(half); nl+=1
        ratio=float(np.clip(.9*max(error,1e-16)**(-.5),.2,2.))
        if np.isfinite(error) and error<=1 and np.isfinite(new_loss) and new_loss<=old_loss+1e-12:
            t+=trial; x=half; old_loss=new_loss; accepted+=1
            hist.append([t,old_loss,trial]); h=trial*ratio
        else:
            rejected+=1; h=trial*min(.5,ratio) if np.isfinite(ratio) else .1*trial
    elapsed=time.perf_counter()-t0
    completed=t>=problem.T-1e-12
    return x,dict(complete=int(completed),accepted=accepted,rejected=rejected,grad=ng,hvp=nh,loss_calls=nl,
                  refreshes=refreshes,cap_hits=cap_hits,wall_seconds=elapsed,terminal_loss=old_loss),rows,np.asarray(hist)

def reference(problem):
    if isinstance(problem,Quadratic): return problem.exact(problem.T),0.
    def solve(tol,max_step):
        r=solve_ivp(lambda t,x:-problem.grad(x),(0,problem.T),problem.initial,
                    method="DOP853",rtol=tol,atol=tol*.01,max_step=max_step)
        if not r.success: raise RuntimeError(r.message)
        return r.y[:,-1]
    a=solve(1e-12,.01); b=solve(1e-10,.02)
    return a,float(np.linalg.norm(a-b))

def write_csv(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)

def main():
    root=Path(__file__).resolve().parent/"results"; root.mkdir(exist_ok=True)
    records=[]; diagnostics=[]; paths={}
    for seed in (0,1,2,3,4):
        for problem in (Quadratic(seed,100),Quadratic(seed,1000),Logistic(seed),TanhNet(seed)):
            ref,ref_gap=reference(problem)
            for tol in (1e-2,1e-3,1e-4):
                for method in METHODS:
                    x,stats,refresh_data,history=integrate(problem,method,tol,seed)
                    rel_errors=[]; risks=[]; rel_res=[]
                    # Offline auditing: intentionally excluded from solver work counts/timing.
                    for t,state,rho,res in refresh_data:
                        actual=float(np.max(abs(np.linalg.eigvalsh(dense_hessian(problem,state)))))
                        rel_errors.append(max(0.,1-rho/max(actual,1e-15)))
                        risks.append(actual>METHODS[method][2]*rho*(2/1.8)+1e-12)
                        rel_res.append(res/max(rho,1e-15))
                    diagnostics.append(dict(problem=problem.name,seed=seed,rtol=tol,method=method,
                        audited_refreshes=len(rel_errors),mean_relative_underestimate=float(np.mean(rel_errors)) if rel_errors else "",
                        max_relative_underestimate=max(rel_errors,default=""),unsafe_local_cap_fraction=float(np.mean(risks)) if risks else "",
                        max_relative_ritz_residual=max(rel_res,default="")))
                    records.append(dict(problem=problem.name,seed=seed,rtol=tol,method=method,parameters=len(x),
                        **stats,endpoint_error=float(np.linalg.norm(x-ref)) if stats["complete"] else "",
                        reference_disagreement=ref_gap,work_hvp1=stats["grad"]+stats["hvp"],
                        work_hvp2=stats["grad"]+2*stats["hvp"]))
                    if seed==0 and tol==1e-3: paths[(problem.name,method)]=history
    write_csv(root/"metrics.csv",records);write_csv(root/"spectral_audit.csv",diagnostics)
    summary=[]
    for problem in dict.fromkeys(r["problem"] for r in records):
        for tol in (1e-2,1e-3,1e-4):
            for method in METHODS:
                rows=[r for r in records if r["problem"]==problem and r["rtol"]==tol and r["method"]==method]
                good=[r for r in rows if r["complete"]]
                summary.append(dict(problem=problem,rtol=tol,method=method,complete=sum(r["complete"] for r in rows),runs=len(rows),
                    **{f"mean_{k}":float(np.mean([r[k] for r in rows])) for k in ("grad","hvp","rejected","cap_hits","work_hvp1","work_hvp2","wall_seconds")},
                    mean_endpoint_error=float(np.mean([r["endpoint_error"] for r in good])) if good else "",
                    sd_endpoint_error=float(np.std([r["endpoint_error"] for r in good],ddof=1)) if len(good)>1 else ""))
    write_csv(root/"summary.csv",summary)
    env=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),
             seeds=[0,1,2,3,4],runs=len(records),completed=sum(r["complete"] for r in records),
             max_reference_disagreement=max(r["reference_disagreement"] for r in records),
             note="Wall times are one CPU run; offline dense audit excluded; no GPU or PyTorch runtime assumed.")
    (root/"environment.json").write_text(json.dumps(env,indent=2)+"\n")
    fig,ax=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for a,p in zip(ax.ravel(),dict.fromkeys(r["problem"] for r in records)):
        for method in METHODS:
            q=[r for r in summary if r["problem"]==p and r["method"]==method and r["complete"]==r["runs"]]
            a.loglog([r["mean_work_hvp2"] for r in q],[r["mean_endpoint_error"] for r in q],"o-",label=method,ms=4)
        a.set(title=p,xlabel="Gradient calls + 2 × HVP calls",ylabel="Mean endpoint L2 error")
        a.grid(alpha=.25)
    ax[0,0].legend(fontsize=7)
    fig.savefig(root/"work_accuracy.svg");plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for a,p in zip(ax.ravel(),dict.fromkeys(r["problem"] for r in records)):
        for method in ("error-only","dense-r5","krylov8-inflated-r5","krylov8-inflated-r20"):
            h=paths[p,method]
            a.plot(h[1:,0],h[1:,2],label=method,alpha=.8)
        a.set(title=p,xlabel="Flow time",ylabel="Accepted step size",yscale="log");a.grid(alpha=.25)
    ax[0,0].legend(fontsize=7)
    fig.savefig(root/"step_sizes.svg");plt.close(fig)
    print(json.dumps(env,indent=2))

if __name__=="__main__": main()
