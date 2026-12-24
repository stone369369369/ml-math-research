"""Reproducible small Transformer experiment; NumPy float64, no downloads."""
import argparse, csv, json, platform, time
from pathlib import Path
import numpy as np
from scipy.special import erf

D, M, T = 6, 12, 4
SHAPES = [(D,D)]*4 + [(D,M),(M,), (M,D),(D,), (D,2),(2,)]
N = sum(int(np.prod(s)) for s in SHAPES)
STEPS, PERIOD, K = 100, 8, 10
ETA_MAX, ALPHA, GAMMA, EPS = 2.0, 1.4, 3.0, 1e-12
METHODS = ('fixed', 'fixed_conservative', 'spectral', 'activation_only', 'joint', 'joint_static')

def unpack(theta):
    return [a.reshape(s) for a,s in zip(np.split(theta,np.cumsum([np.prod(s) for s in SHAPES])[:-1]), SHAPES)]

def init(seed):
    rng=np.random.default_rng(seed)
    return np.concatenate([(rng.normal(0,.5/np.sqrt(s[0]),s) if len(s)==2 else np.zeros(s)).ravel() for s in SHAPES])

def data(seed, n):
    x=np.random.default_rng(seed).normal(size=(n,T,D))
    y=(x[:,0,0]+.8*x[:,1,1]+.5*x[:,0,2]*x[:,2,2]+.3*x[:,3,3]>0).astype(int)
    pos=.3*np.eye(T,D)
    return x+pos, np.eye(2)[y]

def activation(z, kind):
    if kind=='gelu':
        phi=np.exp(-z*z/2)/np.sqrt(2*np.pi)
        cdf=.5*(1+erf(z/np.sqrt(2)))
        return z*cdf, cdf+z*phi, (2-z*z)*phi
    if kind=='tanh':
        a=np.tanh(z); return a, 1-a*a, -2*a*(1-a*a)
    raise ValueError(kind)

def softmax(x):
    # Real shift is invariant to row-wise constants, including for complex probes.
    e=np.exp(x-np.max(x.real,axis=-1,keepdims=True)); return e/e.sum(-1,keepdims=True)

def wt(x): return x.swapaxes(-2,-1)  # transpose, NOT conjugate transpose

def grad_loss(theta,x,y,kind):
    """Analytic reverse-mode gradient, holomorphic extension for HVP.
    Real loss uses stable logsumexp. Complex scalar loss is not needed for HVP.
    """
    wq,wk,wv,wo,w1,b1,w2,b2,wc,bc=unpack(theta)
    q,k,v=x@wq,x@wk,x@wv
    p=softmax(q@wt(k)/np.sqrt(D)); u=p@v
    r=x+u@wo; z=r@w1+b1; a,da,d2a=activation(z,kind)
    h=r+a@w2+b2; logits=h[:,0]@wc+bc; probs=softmax(logits)
    n=len(x); b=(probs-y)/n
    gwc=h[:,0].T@b; gbc=b.sum(0)
    dh=np.zeros_like(h); dh[:,0]=b@wc.T
    gw2=np.einsum('btm,btd->md',a,dh); gb2=dh.sum((0,1))
    dz=(dh@w2.T)*da
    gw1=np.einsum('btd,btm->dm',r,dz); gb1=dz.sum((0,1))
    dr=dh+dz@w1.T
    gwo=np.einsum('btd,bte->de',u,dr); du=dr@wo.T
    dp=du@wt(v); dv=wt(p)@du
    ds=p*(dp-(p*dp).sum(-1,keepdims=True))/np.sqrt(D)
    dq=ds@k; dk=wt(ds)@q
    gwq=np.einsum('btd,bte->de',x,dq); gwk=np.einsum('btd,bte->de',x,dk); gwv=np.einsum('btd,bte->de',x,dv)
    g=np.concatenate([w.ravel() for w in (gwq,gwk,gwv,gwo,gw1,gb1,gw2,gb2,gwc,gbc)])
    real=logits.real; mx=real.max(-1,keepdims=True)
    loss=np.mean(mx[:,0]+np.log(np.exp(real-mx).sum(-1))-(real*y).sum(-1))
    return float(loss),g,d2a, float(np.mean(probs.real.argmax(-1)==y.argmax(-1)))

def hvp(theta,v,x,y,kind):
    # Im[g(theta+i*h*v)]/h; analytic gradient uses no conjugates/abs/relu.
    h=1e-20
    return grad_loss(theta+1j*h*v,x,y,kind)[1].imag/h

def lanczos(op,q,k):
    """Symmetric Lanczos with two full reorthogonalization passes.
    Return extremal Ritz values, top residual estimate, and number of products.
    """
    q=q/np.linalg.norm(q); basis=[]; diag=[]; off=[]; qprev=np.zeros_like(q); beta=0.
    for j in range(k):
        basis.append(q); w=op(q)-beta*qprev; alpha=float(q@w); w=w-alpha*q
        V=np.stack(basis,axis=1)
        for _ in range(2): w-=V@(V.T@w)
        b=float(np.linalg.norm(w)); diag.append(alpha)
        if b<1e-12 or j==k-1: break
        off.append(b); qprev,q=q,w/b; beta=b
    tri=np.diag(diag)+np.diag(off,1)+np.diag(off,-1)
    ev,U=np.linalg.eigh(tri)
    return float(ev[-1]), float(ev[0]), float(b*abs(U[-1,-1])), len(diag)

def schedule(method,lam,drift,t):
    base=ETA_MAX
    if method=='fixed_conservative': return base/4
    if method in ('spectral','joint','joint_static'): base=min(base,ALPHA/max(lam,EPS))
    if method in ('joint','activation_only'): base/=1+GAMMA*drift
    if method=='joint_static': base/=1+GAMMA*.1
    return base

def run(seed,kind,method,steps=STEPS,period=PERIOD,k=K):
    x,y=data(10000+seed,96); xt,yt=data(20000+seed,256)
    theta=init(seed); rng=np.random.default_rng(30000+seed)
    trace=[]; hvps=0; ref=None; lam=lo=res=float('nan'); start=time.perf_counter(); status='completed'
    for t in range(steps):
        loss,g,curv,acc=grad_loss(theta,x,y,kind)
        if not np.isfinite(loss) or not np.all(np.isfinite(g)) or loss>1e6:
            status='failed'; break
        probe=t%period==0
        if probe:
            ref=curv.copy()
            # Baselines also have diagnostic probes, not charged as optimizer HVPs.
            lam,lo,res,used=lanczos(lambda v:hvp(theta,v,x,y,kind),rng.normal(size=N),k); hvps+=used
        drift=float(np.sqrt(np.mean((curv-ref)**2))/(np.sqrt(np.mean(ref**2))+EPS))
        eta=schedule(method,lam,drift,t)
        new=theta-eta*g
        newloss=grad_loss(new,x,y,kind)[0]
        trace.append(dict(seed=seed,activation=kind,method=method,step=t,loss=loss,next_loss=newloss,grad_norm=float(np.linalg.norm(g)),eta=eta,lambda_max=lam,lambda_min=lo,ritz_residual=res,probe=int(probe),drift=drift,eta_lambda=eta*lam,loss_increase=int(newloss>loss+1e-10)))
        theta=new
    elapsed=time.perf_counter()-start
    final,_,_,train_acc=grad_loss(theta,x,y,kind); test,_,_,test_acc=grad_loss(theta,xt,yt,kind)
    if not np.isfinite(final) or final>1e6: status='failed'
    summary=dict(seed=seed,activation=kind,method=method,status=status,updates=len(trace),initial_loss=trace[0]['loss'],train_loss=final,test_loss=test,train_acc=train_acc,test_acc=test_acc,loss_increases=sum(r['loss_increase'] for r in trace),peak_grad=max(r['grad_norm'] for r in trace),mean_eta=float(np.mean([r['eta'] for r in trace])),mean_drift=float(np.mean([r['drift'] for r in trace])),max_sampled_eta_lambda=max(r['eta_lambda'] for r in trace),diagnostic_hvps=hvps,controller_hvps=hvps if method in ('spectral','joint','joint_static') else 0,seconds=elapsed)
    return summary,trace

def write_csv(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def verify():
    rng=np.random.default_rng(99); rows=[]
    # Matrix-free exact-spectrum check on a symmetric matrix with negative eigenvalues.
    A=np.diag([-5.,-1.,2.,4.]); l,lo,res,n=lanczos(lambda v:A@v,rng.normal(size=4),4)
    assert abs(l-4)<1e-10 and abs(lo+5)<1e-10
    rows.append(dict(check='quadratic_largest_ritz',activation='none',error=abs(l-4),tolerance=1e-10))
    for kind in ('gelu','tanh'):
        theta=init(5); x,y=data(55,12); v=rng.normal(size=N); v/=np.linalg.norm(v); u=rng.normal(size=N); u/=np.linalg.norm(u)
        h=1e-5
        loss,g,*_=grad_loss(theta,x,y,kind)
        directional=(grad_loss(theta+h*v,x,y,kind)[0]-grad_loss(theta-h*v,x,y,kind)[0])/(2*h)
        hv=hvp(theta,v,x,y,kind); fd=(grad_loss(theta+h*v,x,y,kind)[1]-grad_loss(theta-h*v,x,y,kind)[1])/(2*h)
        checks=[('gradient_directional',abs(directional-g@v),1e-8),('hvp_centered_difference',np.linalg.norm(hv-fd),1e-7),('hvp_symmetry',abs(u@hv-v@hvp(theta,u,x,y,kind)),1e-10)]
        # Only verification builds a dense Hessian at N parameters, not training.
        H=np.column_stack([hvp(theta,e,x,y,kind) for e in np.eye(N)])
        exact=np.linalg.eigvalsh((H+H.T)/2)[-1]; est,_,res,_=lanczos(lambda v:hvp(theta,v,x,y,kind),rng.normal(size=N),20)
        checks.append(('lanczos_top_absolute_error',abs(exact-est),1e-3))
        for name,error,tol in checks:
            assert error<tol,(kind,name,error,tol)
            rows.append(dict(check=name,activation=kind,error=float(error),tolerance=tol))
    return rows

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default='results'); ap.add_argument('--seeds',nargs='+',type=int,default=[0,1,2,3,4]); args=ap.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'verification.csv',verify()); rows=[]; traces=[]
    for kind in ('gelu','tanh'):
        for seed in args.seeds:
            for method in METHODS:
                summary,trace=run(seed,kind,method); rows.append(summary); traces.extend(trace)
            print(kind,seed,flush=True)
    write_csv(out/'runs.csv',rows); write_csv(out/'trace.csv',traces)
    fields=['train_loss','test_loss','test_acc','loss_increases','peak_grad','mean_eta','mean_drift','max_sampled_eta_lambda','controller_hvps','seconds']
    groups=[]
    for kind in ('gelu','tanh'):
        for method in METHODS:
            rs=[r for r in rows if r['activation']==kind and r['method']==method]
            row=dict(activation=kind,method=method,n=len(rs),failures=sum(r['status']!='completed' for r in rs))
            for f in fields:
                z=[r[f] for r in rs]; row[f+'_mean']=float(np.mean(z)); row[f+'_sd']=float(np.std(z,ddof=1)) if len(z)>1 else 0.
            groups.append(row)
    write_csv(out/'summary.csv',groups)
    import scipy
    (out/'metadata.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),parameters=N,steps=STEPS,probe_period=PERIOD,lanczos_steps=K,eta_max=ETA_MAX,alpha=ALPHA,gamma=GAMMA,seeds=args.seeds,train_n=96,test_n=256),indent=2)+'\n')

if __name__=='__main__': main()
