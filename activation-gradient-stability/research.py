"""Activation, gradient and numerical stability experiments. No external data needed for pilot."""
import argparse
import gzip
import itertools
import json
import platform
import struct
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import csv
import time

ACTS = ("sigmoid", "tanh", "relu", "gelu", "silu")
INITS = ("xavier", "he", "orthogonal")
SEEDS = (11, 23, 47)
DEPTHS = (2, 8, 16)

def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))

def act(z, name):
    """Return pointwise activation and analytic first derivative."""
    if name == "sigmoid":
        s = sigmoid(z)
        t = np.exp(-np.abs(z))
        return s, t / (1 + t)**2
    if name == "tanh":
        t = np.tanh(z)
        e = np.exp(-2*np.abs(z))
        return t, 4*e/(1+e)**2
    if name == "relu":
        return np.maximum(z, 0), (z > 0).astype(z.dtype)
    if name == "gelu":
        p = ndtr(z)
        return z*p, p+z*np.exp(-z*z/2)/np.sqrt(2*np.pi)
    if name == "silu":
        s = sigmoid(z)
        return z*s, s+z*act(z, "sigmoid")[1]
    raise ValueError(name)

def softmax(z):
    t = z - z.max(axis=-1, keepdims=True)
    q = np.exp(t)
    return q/q.sum(axis=-1, keepdims=True)

def ce(z, y):
    t = z - z.max(axis=-1, keepdims=True)
    return np.mean(np.log(np.exp(t).sum(axis=-1))-t[np.arange(len(y)), y])

def weight(rng, n, m, init):
    a = rng.normal(size=(n, m))
    if init == "orthogonal":
        u, _, v = np.linalg.svd(a, full_matrices=False)
        return u@v
    return a*np.sqrt(2/(n+m) if init == "xavier" else 2/n)

def network(seed, din, width, depth, name, init):
    rng = np.random.default_rng(seed)
    shapes = [din]+[width]*depth+[10]
    # One seeded hidden matrix per layer; classifier has an independent fixed seed.
    w = [weight(rng, n, m, init) for n,m in zip(shapes[:-2], shapes[1:-1])]
    w.append(weight(np.random.default_rng(seed+10000),width,10,"xavier"))
    return w, [np.zeros(a.shape[1]) for a in w]

def forward(x,w,b,name):
    acts=[x]; slopes=[]; pre=[]
    for a,c in zip(w[:-1],b[:-1]):
        z=acts[-1]@a+c
        h,d=act(z,name)
        acts.append(h); slopes.append(d); pre.append(z)
    return acts[-1]@w[-1]+b[-1], acts, slopes, pre

def grads(x,y,w,b,name):
    z,h,d,p=forward(x,w,b,name)
    delta=softmax(z)
    delta[np.arange(len(y)),y]-=1
    delta/=len(y)
    gw=[None]*len(w); gb=[None]*len(w); back=[None]*len(d)
    for i in range(len(w)-1,-1,-1):
        gw[i]=h[i].T@delta
        gb[i]=delta.sum(axis=0)
        if i:
            delta=(delta@w[i].T)*d[i-1]
            back[i-1]=delta.copy()
    return ce(z,y),gw,gb,back,d,p

def jacobian(x,w,b,name):
    _,_,d,_=forward(x[None,:],w,b,name)
    j=np.eye(len(x))
    for a,s in zip(w[:-1],d):
        j=(s[0,:,None]*a.T)@j
    return j # last hidden representation, not logits

def stats_j(j):
    s=np.linalg.svd(j,compute_uv=False)
    return float(s[0]),float(np.sqrt(np.mean(s*s))),float(s[-1]),float(np.mean(s<1e-6))

def csvwrite(path, rows):
    if not rows: return
    with path.open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader();wr.writerows(rows)

def idx(path):
    op=gzip.open if str(path).endswith(".gz") else open
    with op(path,"rb") as f:
        magic,=struct.unpack(">I", f.read(4))
        if magic not in (2049,2051): raise ValueError("Bad IDX magic")
        shape=struct.unpack(">"+"I"*(magic&255),f.read(4*(magic&255)))
        return np.frombuffer(f.read(),dtype=np.uint8).reshape(shape)

def data(name,root,seed):
    if name=="digits":
        x,y=load_digits(return_X_y=True);x=x/16
        a,c,b,d=train_test_split(x,y,test_size=.2,random_state=1729,stratify=y)
    else:
        # root/dataset/{train-images-idx3-ubyte.gz, ...}; official test split stays untouched.
        folder=root/name
        a=idx(folder/"train-images-idx3-ubyte.gz").reshape(-1,784)/255.
        b=idx(folder/"train-labels-idx1-ubyte.gz")
        c=idx(folder/"t10k-images-idx3-ubyte.gz").reshape(-1,784)/255.
        d=idx(folder/"t10k-labels-idx1-ubyte.gz")
    a,v,b,u=train_test_split(a,b,test_size=.2,random_state=1730,stratify=b)
    # Feature normalization is fitted only on training data.
    mu=a.mean(axis=0); sd=a.std(axis=0); sd=np.maximum(sd,.1)
    return (a-mu)/sd,b,(v-mu)/sd,u,(c-mu)/sd,d

def mlp_run(dataset,root,seed,depth,name,init,epochs,width,batch,lr):
    x,y,v,u,t,k=data(dataset,root,seed)
    w,b=network(seed,x.shape[1],width,depth,name,init)
    rnd=np.random.default_rng(seed+5000)
    _,g,_,_,_,_=grads(x[:batch],y[:batch],w,b,name)
    j0=stats_j(jacobian(x[0],w,b,name))
    init_ratio=np.linalg.norm(g[0])/(np.linalg.norm(g[-2])+1e-300)
    logs=[]; fail=-1; start=time.perf_counter()
    for epoch in range(1,epochs+1):
        order=rnd.permutation(len(y))
        for i in range(0,len(y),batch):
            ids=order[i:i+batch]
            loss,gw,gb,_,_,_=grads(x[ids],y[ids],w,b,name)
            if not np.isfinite(loss) or not all(np.isfinite(a).all() for a in gw+gb):
                fail=epoch;break
            for p,gp in zip(w+b,gw+gb): p-=lr*gp
        if fail!=-1: break
        pred=forward(v,w,b,name)[0]
        if not np.isfinite(pred).all(): fail=epoch;break
        logs.append(dict(dataset=dataset,seed=seed,depth=depth,activation=name,init=init,epoch=epoch,
                         val_loss=ce(pred,u),val_acc=np.mean(pred.argmax(1)==u)))
    row=dict(dataset=dataset,seed=seed,depth=depth,activation=name,init=init,
             epochs_completed=len(logs),failed_epoch=fail,initial_grad_ratio=init_ratio,
             initial_jac_max=j0[0],initial_jac_rms=j0[1],initial_jac_min=j0[2],initial_jac_small_share=j0[3],
             val_acc=np.nan,test_acc=np.nan,test_loss=np.nan,final_grad_ratio=np.nan)
    layerrows=[]
    if fail==-1:
        pred=forward(t,w,b,name)[0]
        if not np.isfinite(pred).all(): row["failed_epoch"]=epochs
        else:
            row.update(val_acc=logs[-1]["val_acc"],test_acc=np.mean(pred.argmax(1)==k),test_loss=ce(pred,k))
            _,gg,_,back,d,p=grads(x[:batch],y[:batch],w,b,name)
            row["final_grad_ratio"]=np.linalg.norm(gg[0])/(np.linalg.norm(gg[-2])+1e-300)
            for i,(a,s,delta,gp) in enumerate(zip(p,d,back,gg)):
                layerrows.append(dict(dataset=dataset,seed=seed,depth=depth,activation=name,init=init,layer=i+1,
                    pre_rms=np.sqrt(np.mean(a*a)),mean_abs_slope=np.mean(np.abs(s)),small_slope_share=np.mean(np.abs(s)<.01),
                    delta_rms=np.sqrt(np.mean(delta*delta)),weight_grad_norm=np.linalg.norm(gp)))
    return row,logs,layerrows

def numeric():
    rows=[]
    for dtype in (np.float16,np.float32,np.float64):
        for z in (-1000,-100,-20,0,20,100,1000):
            a=np.array(z,dtype=dtype)
            with np.errstate(over="ignore",divide="ignore",invalid="ignore"):
                naive=np.log(1+np.exp(a)).astype(dtype)
                stable=np.logaddexp(np.array(0,dtype=dtype),a)
                # true y=1 loss for negative logits; y=0 for positive
                y=int(z<0)
                p=1/(1+np.exp(-a))
                raw=-np.log(p if y else 1-p)
                safe=np.logaddexp(np.array(0,dtype=dtype), a if y==0 else -a)
                sl=act(a,"sigmoid")[1]
            rows.append(dict(dtype=dtype.__name__,z=z,softplus_naive=float(naive),softplus_stable=float(stable),
                bce_naive=float(raw),bce_stable=float(safe),sigmoid_slope=float(sl)))
    return rows

def numeric_softmax():
    rows=[]
    for dtype,offset in itertools.product((np.float16,np.float32,np.float64),(0,100,1000,10000)):
        z=np.array([[offset,offset+1,offset+2]],dtype=dtype)
        with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
            e=np.exp(z); naive=e/e.sum(axis=-1,keepdims=True); stable=softmax(z)
        ref=softmax(z.astype(np.float64)); ideal=softmax(np.array([[0.,1.,2.]]))
        rows.append(dict(dtype=dtype.__name__,offset=offset,naive_finite=np.isfinite(naive).all(),
             stable_finite=np.isfinite(stable).all(),stable_p0=float(stable[0,0]),stable_p1=float(stable[0,1]),stable_p2=float(stable[0,2]),
             arithmetic_error=float(np.max(np.abs(stable-ref))),quantization_error=float(np.max(np.abs(ref-ideal)))))
    return rows

def layernorm(x):
    c=x-x.mean(axis=-1,keepdims=True)
    return c/np.sqrt(np.mean(c*c,axis=-1,keepdims=True)+1e-5)

def transformer(seed,depth,kind,mode,residual,dim=6):
    """Single-head, two-subblock encoder; fixed random weights, no training."""
    params=[]
    for layer in range(depth):
        # Same attention draws across all activations and architecture ablations.
        rng=np.random.default_rng(seed+1000*layer)
        q,k,v,o=[weight(rng,dim,dim,"xavier") for _ in range(4)]
        # Approximate equal FFN parameter budget: standard 3d hidden; gated 2d.
        a=weight(rng,dim,3*dim if kind!="swiglu" else 2*dim,"xavier")
        g=weight(rng,dim,2*dim,"xavier")
        b=weight(rng,a.shape[1],dim,"xavier")
        params.append((q,k,v,o,a,g,b))
    def f(x):
        for q,k,v,o,a,g,b in params:
            def attention(h):
                return softmax((h@q)@(h@k).T/np.sqrt(dim))@(h@v)@o
            def ffn(h):
                h1=h@a
                hidden=act(h1,"silu" if kind=="swiglu" else kind)[0]
                if kind=="swiglu": hidden*=h@g
                return hidden@b
            for sub in (attention,ffn):
                h=layernorm(x) if mode=="pre" else x
                x=(x if residual else 0)+sub(h)
                if mode=="post": x=layernorm(x)
        return x
    f.params=params
    f.mode=mode; f.kind=kind; f.residual=residual
    return f

def finite_jac(f,x,h=1e-5):
    base=x.ravel(); eye=np.eye(len(base))
    return np.column_stack([(f((base+h*e).reshape(x.shape)).ravel()-f((base-h*e).reshape(x.shape)).ravel())/(2*h) for e in eye])

def transformers():
    rows=[]
    for seed,depth,kind,mode,res in itertools.product(SEEDS,(2,8),("gelu","silu","swiglu"),("none","pre","post"),(False,True)):
        x=np.random.default_rng(seed+8000).normal(size=(3,6))
        f=transformer(seed,depth,kind,mode,res)
        j=finite_jac(f,x)
        s=stats_j(j)
        # Independent fixed output cotangent; actual VJP growth, not spectral upper bound.
        g=np.random.default_rng(seed+9000).normal(size=x.size)
        growth=np.linalg.norm(j.T@g)/np.linalg.norm(g)
        rows.append(dict(seed=seed,depth=depth,activation=kind,norm=mode,residual=res,jac_max=s[0],jac_rms=s[1],
             jac_min=s[2],small_sv_share=s[3],vjp_gain=growth,output_rms=np.sqrt(np.mean(f(x)**2))))
    return rows

def verification():
    rows=[]
    for name in ACTS:
        x=np.array([-3.,-1.,.4,1.,3.]); eps=1e-5
        d=act(x,name)[1]
        fd=(act(x+eps,name)[0]-act(x-eps,name)[0])/(2*eps)
        rows.append(dict(check=name+"_derivative",max_abs_error=np.max(np.abs(d-fd))))
    rng=np.random.default_rng(17); x=rng.normal(size=(4,3)); y=np.array([0,1,2,3])
    w,b=network(17,3,4,2,"gelu","xavier")
    _,g,gb,*_=grads(x,y,w,b,"gelu")
    eps=1e-5;err=0
    for p,gp in zip(w+b,g+gb):
        for i in np.ndindex(p.shape):
            a=p[i];p[i]=a+eps;lp=ce(forward(x,w,b,"gelu")[0],y)
            p[i]=a-eps;lm=ce(forward(x,w,b,"gelu")[0],y);p[i]=a
            err=max(err,abs((lp-lm)/(2*eps)-gp[i]))
    rows.append(dict(check="all_mlp_parameter_gradients",max_abs_error=err))
    j=jacobian(x[0],w,b,"gelu")
    jf=finite_jac(lambda t:forward(t[None,:],w,b,"gelu")[1][-1][0],x[0])
    rows.append(dict(check="hidden_jacobian",max_abs_error=np.max(np.abs(j-jf))))
    # Softmax CE Hessian with respect to logits.
    z=np.array([.5,-.3,1.]); p=softmax(z)
    H=np.diag(p)-np.outer(p,p)
    Hfd=finite_jac(softmax,z)
    rows.append(dict(check="softmax_ce_hessian",max_abs_error=np.max(np.abs(H-Hfd))))
    # Full nonlinear scalar two-parameter BCE Hessian (w,x fixed; b is trainable).
    theta=np.array([.7,-.2]); xx=1.3; yy=1.
    z=theta[0]*xx+theta[1]; pp=sigmoid(z); q=pp*(1-pp)
    H=q*np.outer([xx,1],[xx,1]); v=np.array([.2,-.4])
    def bg(t): return (sigmoid(t[0]*xx+t[1])-yy)*np.array([xx,1])
    hv=(bg(theta+eps*v)-bg(theta-eps*v))/(2*eps)
    rows.append(dict(check="binary_ce_hvp",max_abs_error=np.max(np.abs(H@v-hv))))
    # Exact Hessian of L=1/2 (tanh(w*x+b)-target)^2, including model curvature.
    th=np.array([.7,-.2]); xx=1.3; target=-.3; a=np.array([xx,1.]); u=th@a
    h=np.tanh(u); d=1-h*h; dd=-2*h*d
    H=(d*d+(h-target)*dd)*np.outer(a,a)
    def ng(t):
        h=np.tanh(t@a); return (h-target)*(1-h*h)*a
    Hfd=finite_jac(ng,th)
    rows.append(dict(check="nonlinear_parameter_hessian",max_abs_error=np.max(np.abs(H-Hfd))))
    # Transformer finite-difference consistency, not an independent autograd proof.
    f=transformer(11,2,"swiglu","pre",True)
    x=rng.normal(size=(3,6)); j1=finite_jac(f,x,1e-5);j2=finite_jac(f,x,5e-6)
    rows.append(dict(check="transformer_fd_step_consistency",max_abs_error=np.max(np.abs(j1-j2))))
    assert all(r["max_abs_error"]<1e-6 for r in rows),rows
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=["digits","mnist","fashion"],default="digits")
    p.add_argument("--root",type=Path,default=Path("data"))
    p.add_argument("--out",type=Path,default=Path("results"))
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--width",type=int,default=32)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--lr",type=float,default=.03)
    p.add_argument("--skip-transformer",action="store_true")
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    csvwrite(a.out/"verification.csv",verification())
    csvwrite(a.out/"numerical.csv",numeric());csvwrite(a.out/"softmax.csv",numeric_softmax())
    rows=[];logs=[];layers=[]
    for seed,depth,actname,init in itertools.product(SEEDS,DEPTHS,ACTS,INITS):
        r,l,ls=mlp_run(a.dataset,a.root,seed,depth,actname,init,a.epochs,a.width,a.batch,a.lr)
        rows.append(r);logs.extend(l);layers.extend(ls)
    csvwrite(a.out/"mlp_runs.csv",rows);csvwrite(a.out/"learning_curves.csv",logs);csvwrite(a.out/"layer_metrics.csv",layers)
    if not a.skip_transformer: csvwrite(a.out/"transformer_runs.csv",transformers())
    meta=dict(dataset=a.dataset,epochs=a.epochs,width=a.width,batch=a.batch,lr=a.lr,seeds=SEEDS,depths=DEPTHS,activations=ACTS,
              initializations=INITS,python=platform.python_version(),numpy=np.__version__,runtime_seconds=time.perf_counter()-start,
              digit_split="fixed stratified 80/20 then train/validation 80/20",transformer_executed=not a.skip_transformer)
    (a.out/"metadata.json").write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2))

if __name__=="__main__": main()
