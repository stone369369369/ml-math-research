"""Deterministic sigmoid-saturation research; NumPy only for numerical experiments."""
from pathlib import Path
import csv, json, platform
import numpy as np

OUT = Path(__file__).resolve().parent / "results"
SEEDS = [11, 23, 37, 53, 71]
WIDTH = 16
STEPS = 150
LR = .1
DEPTHS = [2, 8, 16]
CHECKPOINTS = [0, 1, 10, 50, 150]

def sigmoid(z):
    z = np.asarray(z)
    q = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + q), q / (1 + q))

def slope(z):
    q = np.exp(-np.abs(z))
    return q / (1 + q)**2

def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def scalar():
    rows=[]
    for z in [-40,-20,-10,-5,0,5,10,20,40]:
        t=np.float64(z)
        a=float(sigmoid(t))
        d=float(slope(t))
        for dtype in [np.float16,np.float32,np.float64]:
            x=np.array([z],dtype=dtype)
            p=sigmoid(x)[0]
            naive=float(p*(dtype(1)-p))
            stable=float(slope(x)[0])
            rows.append(dict(z=z,dtype=dtype.__name__,sigmoid=float(p),
                             reference_probability=a,reference_slope=d,
                             product_slope=naive,stable_slope=stable,
                             product_relative_error=abs(naive-d)/d,
                             stable_relative_error=abs(stable-d)/d))
    return rows

def chain():
    rows=[]
    for z in [0,2,5,10,20]:
        for gain in [1,4,8]:
            for depth in [1,2,4,8,16,32]:
                # Bias chosen at each layer to enforce this z at the chosen input.
                d=float(slope(np.float64(z)))
                log10=depth*np.log10(abs(gain)*d)
                rows.append(dict(z=z,gain=gain,depth=depth,slope=d,
                                 local_gain=gain*d,log10_gradient_ratio=log10,
                                 gradient_ratio=10**log10))
    return rows

def data(seed):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(512,WIDTH))
    teacher=rng.normal(size=WIDTH)
    teacher/=np.linalg.norm(teacher)
    # Same teacher and fixed data within each seed; no label noise.
    y=(x@teacher>0).astype(np.float64)[:,None]
    return x[:256],y[:256],x[256:],y[256:]

def init(seed,depth,gain,bias):
    rng=np.random.default_rng(seed+10000)
    w=[gain*rng.normal(size=(WIDTH,WIDTH))/np.sqrt(WIDTH) for _ in range(depth)]
    # Readout independent of depth-specific hidden PRNG consumption.
    w.append(np.random.default_rng(seed+20000).normal(size=(WIDTH,1))/np.sqrt(WIDTH))
    b=[np.full((1,WIDTH),float(bias)) for _ in range(depth)]+[np.zeros((1,1))]
    return w,b

def forward(x,w,b,activation):
    hs=[x]; zs=[]; ds=[]
    for wk,bk in zip(w[:-1],b[:-1]):
        z=hs[-1]@wk+bk
        a=sigmoid(z) if activation=="sigmoid" else np.tanh(z)
        d=slope(z) if activation=="sigmoid" else 1-a*a
        hs.append(a);zs.append(z);ds.append(d)
    logits=hs[-1]@w[-1]+b[-1]
    return hs,zs,ds,logits

def objective(logits,y):
    # softplus(-signed margin), finite and stable
    return np.logaddexp(0,(1-2*y)*logits).mean()

def gradient(x,y,w,b,activation):
    hs,zs,ds,logits=forward(x,w,b,activation)
    # Compute label-specific expressions to avoid subtracting nearly equal values.
    delta=np.where(y==1,-sigmoid(-logits),sigmoid(logits))/len(x)
    dw=[None]*len(w); db=[None]*len(b)
    for l in range(len(w)-1,-1,-1):
        dw[l]=hs[l].T@delta
        db[l]=delta.sum(axis=0,keepdims=True)
        if l:
            delta=(delta@w[l].T)*ds[l-1]
    return dw,db,zs,ds,logits

def train(seed,depth,gain,bias,activation):
    x,y,xt,yt=data(seed)
    w,b=init(seed,depth,gain,bias)
    rows=[];layer_rows=[]
    for step in range(STEPS+1):
        dw,db,zs,ds,logits=gradient(x,y,w,b,activation)
        loss=float(objective(logits,y))
        norms=np.array([np.linalg.norm(g) for g in dw])
        if not (np.isfinite(loss) and np.all(np.isfinite(norms))):
            raise FloatingPointError(f"nonfinite: {seed,depth,gain,bias,activation,step}")
        if step in CHECKPOINTS:
            test=forward(xt,w,b,activation)[-1]
            base=dict(seed=seed,depth=depth,gain=gain,bias=bias,activation=activation,step=step)
            ratio=norms[0]/norms[depth-1] if norms[depth-1]>0 else np.nan
            rows.append(dict(**base,train_loss=loss,test_loss=float(objective(test,yt)),
                             test_accuracy=float(np.mean((test>=0)==yt)),
                             first_grad_norm=norms[0],last_hidden_grad_norm=norms[depth-1],
                             gradient_ratio=ratio,
                             small_slope_fraction=float(np.mean(np.stack(ds)<.01))))
            for l in range(depth):
                layer_rows.append(dict(**base,layer=l+1,z_mean=float(zs[l].mean()),
                    z_rms=float(np.sqrt(np.mean(zs[l]**2))),slope_mean=float(ds[l].mean()),
                    small_slope_fraction=float(np.mean(ds[l]<.01)),weight_grad_norm=norms[l]))
        if step<STEPS:
            w=[a-LR*g for a,g in zip(w,dw)]
            b=[a-LR*g for a,g in zip(b,db)]
    return rows,layer_rows

def aggregate(rows):
    groups={}
    for r in rows:
        key=tuple(r[k] for k in ["activation","depth","gain","bias","step"])
        groups.setdefault(key,[]).append(r)
    result=[]
    metrics=["train_loss","test_loss","test_accuracy","first_grad_norm","gradient_ratio","small_slope_fraction"]
    for key,rs in sorted(groups.items()):
        row=dict(zip(["activation","depth","gain","bias","step"],key),n=len(rs))
        for metric in metrics:
            a=np.array([r[metric] for r in rs])
            row[metric+"_mean"]=float(a.mean())
            row[metric+"_sd"]=float(a.std(ddof=1))
            row[metric+"_median"]=float(np.median(a))
        result.append(row)
    return result

def paired(rows):
    # Paired differences and factorial interaction at the run level.
    rs={(r["seed"],r["depth"],r["activation"],r["gain"],r["bias"],r["step"]):r for r in rows}
    out=[]
    for d in DEPTHS:
        for step in [0,STEPS]:
            for metric in ["test_accuracy","test_loss","small_slope_fraction","gradient_ratio"]:
                values=[]
                for seed in SEEDS:
                    a,b,c,e=[rs[seed,d,"sigmoid",g,h,step][metric] for g,h in [(1,0),(4,0),(1,5),(4,5)]]
                    values.append([b-a,c-a,e-b-c+a])
                for j,name in enumerate(["gain_at_bias0","bias_at_gain1","gain_bias_interaction"]):
                    v=np.array(values)[:,j]
                    out.append(dict(depth=d,step=step,metric=metric,contrast=name,n=len(v),
                                    mean=float(v.mean()),sd=float(v.std(ddof=1))))
    return out

def test():
    z=np.linspace(-20,20,401)
    h=1e-5
    analytic=slope(z)
    finite=(sigmoid(z+h)-sigmoid(z-h))/(2*h)
    err=float(np.max(np.abs(analytic-finite)))
    assert err<1e-9
    assert np.max(analytic)==.25 and np.allclose(analytic,analytic[::-1])
    # finite difference second derivative on moderate and saturated inputs
    second=analytic*(1-2*sigmoid(z))
    fd2=(slope(z+h)-slope(z-h))/(2*h)
    err2=float(np.max(np.abs(second-fd2)));assert err2<1e-9
    # Check every individual weight and bias in a small two-hidden-layer model.
    rng=np.random.default_rng(9)
    x=rng.normal(size=(5,3));y=np.array([[0],[1],[1],[0],[1]],float)
    w=[rng.normal(size=s)*.3 for s in [(3,3),(3,3),(3,1)]]
    b=[rng.normal(size=(1,a.shape[1]))*.2 for a in w]
    dw,db,*_=gradient(x,y,w,b,"sigmoid")
    maxerr=0.;count=0
    for params,grads in [(w,dw),(b,db)]:
        for arr,g in zip(params,grads):
            for idx in np.ndindex(arr.shape):
                old=arr[idx]
                arr[idx]=old+h;plus=objective(forward(x,w,b,"sigmoid")[-1],y)
                arr[idx]=old-h;minus=objective(forward(x,w,b,"sigmoid")[-1],y)
                arr[idx]=old
                maxerr=max(maxerr,abs((plus-minus)/(2*h)-g[idx]));count+=1
    assert maxerr<1e-9
    return dict(scalar_first_derivative_max_abs_error=err,scalar_second_derivative_max_abs_error=err2,
                backprop_max_abs_error=float(maxerr),backprop_parameters_checked=count,status="PASS")

def main():
    OUT.mkdir(exist_ok=True)
    checks=test()
    write_csv("scalar_precision.csv",scalar())
    write_csv("scalar_chain.csv",chain())
    rows=[];layer_rows=[]
    for seed in SEEDS:
        for depth in DEPTHS:
            for activation,gain,bias in [("sigmoid",1,0),("sigmoid",4,0),("sigmoid",1,5),
                                        ("sigmoid",4,5),("tanh",1,0)]:
                r,l=train(seed,depth,gain,bias,activation);rows.extend(r);layer_rows.extend(l)
    write_csv("training_runs.csv",rows)
    write_csv("layer_diagnostics.csv",layer_rows)
    write_csv("summary.csv",aggregate(rows))
    write_csv("paired_ablation.csv",paired(rows))
    meta=dict(python=platform.python_version(),numpy=np.__version__,seeds=SEEDS,width=WIDTH,
              steps=STEPS,learning_rate=LR,depths=DEPTHS,checkpoints=CHECKPOINTS,
              runs=len(rows)//len(CHECKPOINTS),checks=checks)
    (OUT/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps(meta,indent=2))

if __name__=="__main__":
    main()
