"""Exact Hessian experiments for a one-hidden-layer binary classifier."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import csv
import json
import platform
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtr
import scipy
import sklearn
from sklearn.datasets import make_moons, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
ACTS = ("relu", "tanh", "gelu", "softplus1", "softplus5", "softplus20")
SEEDS = (11, 23, 37, 51, 71)
RATES = ("fixed1", "fixed4", "scaled0.5", "scaled1.5", "scaled2.5")
WIDTH = 6
STEPS = 80

def activation(z, name):
    """Return value, first derivative, second derivative (ReLU away from zero)."""
    if name == "relu":
        return np.maximum(z, 0), (z > 0).astype(float), np.zeros_like(z)
    if name == "tanh":
        a = np.tanh(z)
        d = 1 - a*a
        return a, d, -2*a*d
    if name == "gelu":
        p = ndtr(z)
        q = np.exp(-z*z/2) / np.sqrt(2*np.pi)
        return z*p, p + z*q, (2-z*z)*q
    beta = float(name.removeprefix("softplus"))
    s = expit(beta*z)
    return np.logaddexp(0, beta*z)/beta, s, beta*s*(1-s)

def dataset(name):
    if name == "moons":
        x, y = make_moons(n_samples=240, noise=0.20, random_state=421)
    else:
        x, y = load_digits(return_X_y=True)
        keep = (y==3) | (y==8)
        x, y = x[keep], (y[keep]==8).astype(int)
    x, xt, y, yt = train_test_split(x, y, test_size=.25, random_state=421, stratify=y)
    if name == "digits38":
        pca = PCA(n_components=6, svd_solver="full").fit(x)
        x, xt = pca.transform(x), pca.transform(xt)
    sc = StandardScaler().fit(x)
    x, xt = sc.transform(x), sc.transform(xt)
    return np.c_[x, np.ones(len(x))], y, np.c_[xt, np.ones(len(xt))], yt

def init(d, seed):
    rng = np.random.default_rng(seed)
    # Identical parameters across all activations and rates within task/seed.
    w = rng.normal(0, 1/np.sqrt(d-1), (WIDTH, d))
    w[:, -1] = rng.normal(0, .1, WIDTH)
    a = rng.normal(0, 1/np.sqrt(WIDTH), WIDTH)
    return np.r_[w.ravel(), a, 0.]

def forward(theta, x, name):
    d = x.shape[1]
    w = theta[:WIDTH*d].reshape(WIDTH,d)
    a = theta[WIDTH*d:WIDTH*d+WIDTH]
    z = x @ w.T
    h, hp, hpp = activation(z, name)
    f = h @ a + theta[-1]
    return z, h, hp, hpp, f, a

def evaluate(theta, x, y, name, hessian=False):
    z, h, hp, hpp, f, a = forward(theta,x,name)
    d = x.shape[1]
    n = len(y)
    p = expit(f)
    r = p-y
    loss = np.mean(np.logaddexp(0,f)-y*f)
    j = np.c_[(hp[:,:,None]*a[None,:,None]*x[:,None,:]).reshape(n,-1), h, np.ones(n)]
    grad = j.T@r/n
    if not hessian:
        return loss, grad
    ggn = j.T @ ((p*(1-p))[:,None]*j)/n
    residual = np.zeros_like(ggn)
    for k in range(WIDTH):
        sl = slice(k*d,(k+1)*d)
        ai = WIDTH*d+k
        residual[sl,sl] = x.T @ ((r*a[k]*hpp[:,k])[:,None]*x)/n
        cross = x.T @ (r*hp[:,k])/n
        residual[sl,ai] = cross
        residual[ai,sl] = cross
    return loss, grad, ggn+residual, ggn, residual, z

def accuracy(theta,x,y,name):
    return np.mean((forward(theta,x,name)[4]>=0)==y)

def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: format(v,'.9g') if isinstance(v,(float,np.floating)) else v for k,v in row.items()})

def verification():
    x,y,_,_ = dataset("moons")
    theta=init(x.shape[1],SEEDS[0])
    rng=np.random.default_rng(123)
    v=rng.normal(size=len(theta)); v/=np.linalg.norm(v)
    out=[]
    for name in ACTS:
        l,g,h,ggn,res,z=evaluate(theta,x,y,name,True)
        eps=1e-5
        lp,gp=evaluate(theta+eps*v,x,y,name)
        lm,gm=evaluate(theta-eps*v,x,y,name)
        hv=(gp-gm)/(2*eps)
        ge=abs((lp-lm)/(2*eps)-g@v)
        he=np.linalg.norm(hv-h@v)
        symmetry=np.max(abs(h-h.T))
        assert ge<1e-7 and he<1e-6 and symmetry<1e-10
        assert np.linalg.eigvalsh(ggn)[0]>-1e-10
        out.append(dict(activation=name,gradient_error=ge,hvp_error=he,symmetry_error=symmetry,
                        min_abs_z=np.min(abs(z))))
    return out

def run():
    OUT.mkdir(exist_ok=True)
    write_csv(OUT/"verification.csv",verification())
    checkpoints=[]; runs=[]; perturb=[]
    for task in ("moons","digits38"):
        x,y,xt,yt = dataset(task)
        print(task, x.shape, xt.shape, flush=True)
        for seed in SEEDS:
            t0=init(x.shape[1],seed)
            rng=np.random.default_rng(seed+900)
            direction=rng.normal(size=len(t0)); direction/=np.linalg.norm(direction)
            for name in ACTS:
                initial,g0,h0,_,_,z0=evaluate(t0,x,y,name,True)
                lam0=np.linalg.eigvalsh(h0)[-1]
                for delta in (1e-4,1e-3,1e-2,.1):
                    _,_,h1,_,_,z1=evaluate(t0+delta*direction,x,y,name,True)
                    perturb.append(dict(task=task,seed=seed,activation=name,delta=delta,
                        hessian_change=np.linalg.norm(h1-h0,2),
                        change_over_delta=np.linalg.norm(h1-h0,2)/delta,
                        sign_cross_fraction=np.mean((z0>0)!=(z1>0))))
                for regime in RATES:
                    eta=float(regime[5:]) if regime.startswith("fixed") else float(regime[6:])/lam0
                    theta=t0.copy(); increases=0; crossed=[]; monitor=[]; prev=None; completed=0; failed=False
                    for step in range(STEPS+1):
                        loss,g=evaluate(theta,x,y,name)
                        if not np.isfinite(loss) or not np.all(np.isfinite(g)) or loss>1e6:
                            failed=True; break
                        if prev is not None:
                            increases += int(loss>prev+1e-10)
                        prev=loss; completed=step
                        if step%10==0:
                            _,_,h,ggn,res,z=evaluate(theta,x,y,name,True)
                            e=np.linalg.eigvalsh(h); eg=np.linalg.eigvalsh(ggn)
                            vn=np.linalg.norm(g)
                            if step<STEPS:
                                next_loss,_=evaluate(theta-eta*g,x,y,name)
                                predicted=-eta*vn**2+.5*eta**2*(g@h@g)
                                err=abs(next_loss-loss-predicted)
                            else:
                                err=float("nan")
                            row=dict(task=task,seed=seed,activation=name,regime=regime,eta=eta,step=step,
                                loss=loss,test_accuracy=accuracy(theta,xt,yt,name),lambda_max=e[-1],lambda_min=e[0],
                                ggn_max=eg[-1],residual_norm=np.linalg.norm(res,2),eta_lambda=eta*e[-1],
                                negative_fraction=np.mean(e<-1e-9),gradient_norm=vn,taylor_error=err)
                            checkpoints.append(row); monitor.append(row)
                        if step==STEPS: break
                        z=forward(theta,x,name)[0]
                        new=theta-eta*g
                        znew=forward(new,x,name)[0]
                        crossed.append(np.mean((z>0)!=(znew>0)))
                        theta=new
                    last=monitor[-1]
                    runs.append(dict(task=task,seed=seed,activation=name,regime=regime,eta=eta,
                        initial_lambda=lam0,initial_loss=initial,final_loss=prev,
                        final_accuracy=accuracy(theta,xt,yt,name) if not failed else float("nan"),
                        final_lambda=last["lambda_max"],peak_eta_lambda=max(m["eta_lambda"] for m in monitor),
                        loss_increase_fraction=increases/max(completed,1),mean_cross_fraction=np.mean(crossed) if crossed else 0,
                        completed_steps=completed,failed=int(failed)))
        print("completed",task,flush=True)
    for task in ("moons","digits38"):
        for regime in RATES:
            write_csv(OUT/f"checkpoints_{task}_{regime}.csv", [r for r in checkpoints if r["task"]==task and r["regime"]==regime])
    write_csv(OUT/"runs.csv",runs)
    write_csv(OUT/"perturbation.csv",perturb)
    metadata=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                  sklearn=sklearn.__version__,seeds=SEEDS,steps=STEPS,width=WIDTH,activations=ACTS,rates=RATES)
    (OUT/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")

if __name__=="__main__":
    run()
