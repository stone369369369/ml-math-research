"""Reproducible NumPy study of independent-pilot control variates in VAEs."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

METHODS = ("pathwise_8", "pathwise_16", "antithetic_16", "adaptive_8+8")
SEEDS = (11, 23, 47)
RIDGE = 0.05
OUT = Path(__file__).resolve().parent / "results"

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))

def features(e):
    """Zero-mean orthonormal Hermite controls, for standard normal e."""
    return np.stack((e, (e**2 - 1) / np.sqrt(2)), axis=-1)

def fit_controls(e, g, ridge=RIDGE):
    """Per-example, per-latent-coordinate 2-feature ridge regression.
    e: [P,B,D], g: [P,B,D,2] (mu and log-sigma reconstruction gradients).
    Returns [B,D,2 controls,2 gradient components].
    """
    h = features(e)
    h, v = h-h.mean(0), g-g.mean(0)
    c = np.einsum("pbdi,pbdj->bdij", h, h) / len(e)
    cross = np.einsum("pbdi,pbdj->bdij", h, v) / len(e)
    return np.linalg.solve(c + ridge*np.eye(2), cross)

def correct(e, g, coef):
    return g - np.einsum("kbdi,bdij->kbdj", features(e), coef)

def noises(method, rng, b, d):
    if method == "antithetic_16":
        e = rng.standard_normal((8,b,d))
        return np.concatenate((e,-e))
    return rng.standard_normal((8 if method=="pathwise_8" else 16,b,d))

def data():
    x = (load_digits().data / 16 > 0.5).astype(np.float64)
    train, test = train_test_split(x, test_size=0.25, random_state=2026)
    return train, test

def init(rng, d=4, h=24):
    def w(a,b):
        return rng.normal(0, np.sqrt(2/(a+b)), (a,b))
    return dict(W=w(64,h), b=np.zeros(h), M=w(h,d), m=np.zeros(d),
                R=w(h,d)*0.2, r=np.full(d,-0.25), U=w(d,h), u=np.zeros(h),
                V=w(h,64), v=np.zeros(64))

def encoder(p,x):
    a = np.tanh(x@p["W"]+p["b"])
    mu, rho = a@p["M"]+p["m"], a@p["R"]+p["r"]
    return a,mu,rho

def forward(p,x,e):
    a,mu,rho=encoder(p,x)
    sigma=np.exp(rho)
    z=mu+sigma*e
    t=np.tanh(z@p["U"]+p["u"])
    logits=t@p["V"]+p["v"]
    loss=(np.logaddexp(0, logits)-x*logits).sum(-1)
    delta=sigmoid(logits)-x
    dt=(delta@p["V"].T)*(1-t*t)
    dz=dt@p["U"].T
    g=np.stack((dz,dz*sigma*e),-1)
    return a,mu,rho,z,t,loss,delta,dt,g

def encoder_grad(p,x,a,mu,rho,recon):
    # Exact KL derivatives, no Monte Carlo noise from the KL.
    b=len(x)
    gm=(recon[...,0]+mu)/b
    gr=(recon[...,1]+np.exp(2*rho)-1)/b
    da=(gm@p["M"].T+gr@p["R"].T)*(1-a*a)
    return dict(W=x.T@da,b=da.sum(0),M=a.T@gm,m=gm.sum(0),
                R=a.T@gr,r=gr.sum(0))

def grads(p,x,e,method):
    a,mu,rho,z,t,loss,delta,dt,g=forward(p,x,e)
    if method=="adaptive_8+8":
        coef=fit_controls(e[:8],g[:8])
        recon=correct(e[8:],g[8:],coef).mean(0)
    else:
        recon=g.mean(0)
    gg=encoder_grad(p,x,a,mu,rho,recon)
    # Decoder always sees all available samples, including pilot.
    k,b=e.shape[:2]
    gg.update(U=np.einsum("kbd,kbh->dh",z,dt)/(k*b),u=dt.mean((0,1)),
              V=np.einsum("kbh,kbf->hf",t,delta)/(k*b),v=delta.mean((0,1)))
    kl=.5*(mu*mu+np.exp(2*rho)-1-2*rho).sum(-1)
    return gg,float(loss.mean()+kl.mean())

def adam(p,g,m,v,t,lr=0.004):
    for n in p:
        m[n]=.9*m[n]+.1*g[n]
        v[n]=.999*v[n]+.001*g[n]**2
        p[n]-=lr*(m[n]/(1-.9**t))/(np.sqrt(v[n]/(1-.999**t))+1e-8)

def evaluate(p,x,seed):
    # Reproducible held-out Monte Carlo estimate; 64 samples per example.
    rng=np.random.default_rng(seed)
    rec,kl,n=0.,0.,0
    for batch in np.array_split(x, 10):
        _,mu,rho,_,_,loss,*_=forward(p,batch,rng.standard_normal((64,len(batch),len(p["m"]))))
        rec+=loss.mean(0).sum()
        kl+=.5*(mu*mu+np.exp(2*rho)-1-2*rho).sum()
        n+=len(batch)
    return float(rec/n),float(kl/n)

def train(x,test,seed,method,epochs):
    p=init(np.random.default_rng(seed))
    m={n:np.zeros_like(w) for n,w in p.items()}
    v={n:np.zeros_like(w) for n,w in p.items()}
    order=np.random.default_rng(seed+100)
    rng=np.random.default_rng(seed+200)
    rows=[]; step=0
    for ep in range(1,epochs+1):
        ids=order.permutation(len(x))
        for i in range(0,len(x),64):
            batch=x[ids[i:i+64]]
            e=noises(method,rng,len(batch),len(p["m"]))
            g,_=grads(p,batch,e,method)
            step+=1
            adam(p,g,m,v,step)
        rec,kl=evaluate(p,test,seed+900)
        rows.append(dict(seed=seed,method=method,epoch=ep,reconstruction=rec,kl=kl,negative_elbo=rec+kl))
    return p,rows

def flat(g):
    return np.concatenate([g[n].ravel() for n in ("W","b","M","m","R","r")])

def diagnostic(p,x,seed,trials):
    # All methods measured at one common checkpoint, fixed data batch.
    rng=np.random.default_rng(seed+1000)
    d=len(p["m"])
    a,mu,rho=encoder(p,x)
    # High-sample MC reference, chunked.
    total=np.zeros((*mu.shape,2))
    for _ in range(64):
        e=rng.standard_normal((128,len(x),d))
        total+=forward(p,x,e)[-1].mean(0)
    ref=flat(encoder_grad(p,x,a,mu,rho,total/64))
    results=[]
    for method in METHODS:
        rng=np.random.default_rng(seed+2000)
        gs=[]
        for _ in range(trials):
            e=noises(method,rng,len(x),d)
            g,_=grads(p,x,e,method)
            gs.append(flat(g))
        arr=np.asarray(gs)
        results.append(dict(seed=seed,method=method,trials=trials,
             trace_cov=float(arr.var(0,ddof=1).sum()),
             mean_squared_error=float(((arr-ref)**2).sum(1).mean()),
             mean_error_norm=float(np.linalg.norm(arr.mean(0)-ref))))
    return results

def scalar(seed=2026,reps=5000):
    # f(z)=.5(z-a)^2, mu=1.2, a=-.4, sigma=.7, d=1.6
    rng=np.random.default_rng(seed)
    d,s=1.6,.7
    e=rng.standard_normal((reps,16))
    g=np.stack((d+s*e,d*s*e+s*s*e**2),-1)
    truth=np.array([d,s*s])
    rows=[]
    vals={"pathwise_8":g[:,:8].mean(1),"pathwise_16":g.mean(1)}
    ea=e[:,:8]
    eg=np.concatenate((ea,-ea),1)
    vals["antithetic_16"]=np.stack((d+s*eg,d*s*eg+s*s*eg**2),-1).mean(1)
    gp=g[:,:8]
    # Treat repetitions as batch, each with independent pilot.
    ep=e[:,:8].T[:,:,None]; et=e[:,8:].T[:,:,None]
    pg=gp.transpose(1,0,2)[:,:,None,:]
    tg=g[:,8:].transpose(1,0,2)[:,:,None,:]
    coef=fit_controls(ep,pg)
    vals["adaptive_8+8"]=correct(et,tg,coef).mean(0)[:,0,:]
    h=features(e)
    oracle=np.array([[s,d*s],[0,np.sqrt(2)*s*s]])
    vals["oracle_16"]=(g-h@oracle).mean(1)
    # Score estimator for same target: f(z) * d log q/d(mu,rho).
    f=.5*(d+s*e)**2
    vals["score_16"]=np.stack((f*e/s,f*(e**2-1)),-1).mean(1)
    for method,y in vals.items():
        rows.append(dict(method=method,repetitions=reps,mean_mu=float(y[:,0].mean()),
             mean_rho=float(y[:,1].mean()),variance_mu=float(y[:,0].var(ddof=1)),
             variance_rho=float(y[:,1].var(ddof=1)),
             trace_cov=float(y.var(0,ddof=1).sum()),
             mse=float(((y-truth)**2).sum(1).mean())))
    return rows

def write_csv(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader();w.writerows(rows)

def run(epochs,trials):
    OUT.mkdir(exist_ok=True)
    x,test=data()
    sr=scalar()
    training=[]; diagnostics=[]
    for seed in SEEDS:
        for method in METHODS:
            p,rows=train(x,test,seed,method,epochs)
            training.extend(rows)
            print(seed,method,rows[-1]["negative_elbo"],flush=True)
            if method=="pathwise_16":
                diagnostics.extend(diagnostic(p,test[:32],seed,trials))
    write_csv(OUT/"scalar.csv",sr)
    write_csv(OUT/"training.csv",training)
    write_csv(OUT/"diagnostics.csv",diagnostics)
    meta=dict(seeds=SEEDS,epochs=epochs,trials=trials,train_examples=len(x),test_examples=len(test),
              latent_dimension=4,hidden_units=24,batch_size=64,lr=.004,pilot=8,production=8,
              ridge=RIDGE,reference_samples=8192,eval_samples=64,
              numpy=np.__version__,data="sklearn digits thresholded at >0.5; split seed 2026")
    (OUT/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("Scalar:",sr,flush=True)
    print("Diagnostic:",diagnostics,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--trials",type=int,default=120)
    a=p.parse_args()
    run(a.epochs,a.trials)
