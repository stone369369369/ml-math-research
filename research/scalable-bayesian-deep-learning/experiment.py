"""CPU pilot: exact posterior references, equal evaluation budgets, reproducible seeds."""
from pathlib import Path
import json
import numpy as np
from scipy.special import ndtr
from scipy.linalg import solve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "results"
B = 1.2

def forward(u, a, alpha=0.0):
    x, v = np.moveaxis(np.asarray(u), -1, 0)
    s = alpha * np.tanh(x)
    return np.stack((x, np.exp(s)*v + a*(x*x-1)), axis=-1)

def inverse(z, a, alpha=0.0):
    x, y = np.moveaxis(np.asarray(z), -1, 0)
    return np.stack((x, (y-a*(x*x-1))*np.exp(-alpha*np.tanh(x))), axis=-1)

def jacobian(u, a, alpha=0.0):
    x, v = u
    s = alpha*np.tanh(x)
    return np.array([[1., 0.], [np.exp(s)*v*alpha*(1-np.tanh(x)**2)+2*a*x, np.exp(s)]])

def finite_jacobian(fun, u, h=1e-5):
    return np.column_stack([(fun(u+h*e)-fun(u-h*e))/(2*h) for e in np.eye(len(u))])

def normal_logpdf(u):
    return -0.5*(np.sum(np.asarray(u)**2, axis=-1)+2*np.log(2*np.pi))

def log_q(z, a, alpha=0.0):
    u = inverse(z, a, alpha)
    return normal_logpdf(u)-alpha*np.tanh(u[...,0])

def flow_kl(a):
    return (a-B)**2

def linear_posterior():
    X = np.array([[1.,0.],[1.,1.],[1.,2.]])
    y = np.array([1.,2.,2.])
    precision = np.eye(2)+X.T@X
    cov = solve(precision, np.eye(2), assume_a="pos")
    mu = solve(precision, X.T@y, assume_a="pos")
    return mu, cov

def grad_parts(rng, n, a):
    u = rng.standard_normal((n,2))
    h = u[:,0]**2-1
    c = u[:,1]*h
    return (a-B)*h*h+c, c

def estimate_grad(rng, a, budget, adaptive, pilot=16):
    if not adaptive:
        return grad_parts(rng,budget,a)[0].mean()
    gp, cp = grad_parts(rng,pilot,a)
    centered = cp-cp.mean()
    coefficient = np.sum((gp-gp.mean())*centered)/(np.sum(centered**2)+1e-6)
    coefficient = np.clip(coefficient,-5.,5.)
    g,c = grad_parts(rng,budget-pilot,a)
    return np.mean(g-coefficient*c)

def gradients():
    rng = np.random.default_rng(2001)
    n=4000
    a=0.7
    plain=np.array([estimate_grad(rng,a,64,False) for _ in range(n)])
    adaptive=np.array([estimate_grad(rng,a,64,True) for _ in range(n)])
    exact=2*(a-B)
    def summarize(x):
        return {"mean":float(x.mean()), "variance":float(x.var(ddof=1)), "mse":float(np.mean((x-exact)**2)), "mc_se_mean":float(x.std(ddof=1)/np.sqrt(n))}
    return {"true_gradient":exact,"evaluations_per_estimate":64,"pilot":16,"replicates":n,"fixed":summarize(plain),"adaptive_cv":summarize(adaptive)}

def training():
    curves={}
    for adaptive,name in [(False,"fixed"),(True,"adaptive_cv")]:
        all_curves=[]
        for seed in range(32):
            rng=np.random.default_rng(7000+seed)
            a=0.0
            curve=[flow_kl(a)]
            for step in range(80):
                a -= .065*estimate_grad(rng,a,64,adaptive)
                curve.append(flow_kl(a))
            all_curves.append(curve)
        curves[name]=np.asarray(all_curves)
    return curves

def allocate(sigma, budget, minimum=2):
    """Integer largest remainder allocation, fixed total; weights are nonnegative SDs."""
    n=len(sigma)
    if budget < n*minimum:
        raise ValueError("budget below minimum")
    w = np.maximum(sigma,1e-12)
    fractional=(budget-n*minimum)*w/w.sum()
    out=np.floor(fractional).astype(int)+minimum
    left=budget-int(out.sum())
    out[np.argsort(-(fractional-np.floor(fractional)))[:left]]+=1
    assert out.sum()==budget and np.min(out)>=minimum
    return out

def prediction(replicates=1200, budget=600, pilot=12):
    rng=np.random.default_rng(5005)
    mu,cov=linear_posterior()
    Q=np.array([[.05,0.],[.15,.15],[.5,.5],[1.,-1.],[2.,-2.],[4.,-4.]])
    center=Q@mu
    sd=np.sqrt(np.einsum("ij,jk,ik->i",Q,cov,Q))
    truth=ndtr(center/np.sqrt(1+sd**2))
    def sample(i,n):
        return ndtr(rng.normal(center[i],sd[i],size=n))
    losses={"fixed":[],"adaptive":[]}
    estimates={"fixed":[],"adaptive":[]}
    allocations=[]
    for _ in range(replicates):
        fixed=np.full(len(Q),budget//len(Q),dtype=int)
        fixed[:budget%len(Q)]+=1
        pilot_sd=np.array([sample(i,pilot).std(ddof=1) for i in range(len(Q))])
        adaptive=allocate(pilot_sd,budget-len(Q)*pilot)
        allocations.append(adaptive+pilot)
        for name,counts in [("fixed",fixed),("adaptive",adaptive)]:
            est=np.array([sample(i,m).mean() for i,m in enumerate(counts)])
            estimates[name].append(est)
            losses[name].append(np.mean((est-truth)**2))
    result={"queries":Q.tolist(),"truth":truth.tolist(),"replicates":replicates,"total_evaluations":budget,"pilot_per_query":pilot,
            "adaptive_mean_total_allocation":np.mean(allocations,axis=0).tolist()}
    for name in estimates:
        vals=np.asarray(losses[name])
        err=np.asarray(estimates[name])-truth
        result[name]={"mean_mse":float(vals.mean()),"mc_se_mse":float(vals.std(ddof=1)/np.sqrt(replicates)),
                      "per_query_mse":np.mean(err**2,axis=0).tolist(),"per_query_bias":err.mean(axis=0).tolist()}
    paired=np.array(losses["adaptive"])-np.array(losses["fixed"])
    result["adaptive_minus_fixed"]={"mean":float(paired.mean()),"mc_se":float(paired.std(ddof=1)/np.sqrt(replicates))}
    return result

def main():
    OUT.mkdir(exist_ok=True)
    u=np.array([.7,-.4]); a=.8; alpha=.3
    J=jacobian(u,a,alpha)
    err=np.max(np.abs(J-finite_jacobian(lambda v:forward(v,a,alpha),u)))
    inv_err=np.max(np.abs(inverse(forward(u,a,alpha),a,alpha)-u))
    slog=np.linalg.slogdet(J)[1]
    log_err=abs(log_q(forward(u,a,alpha),a,alpha)-(normal_logpdf(u)-slog))
    assert err<1e-8 and inv_err<1e-12 and log_err<1e-12
    mu,cov=linear_posterior()
    v=2/(1+np.sqrt(1+16*B*B))
    diagonal_kl=.5*(v-1-np.log(v))+B*B*v*v
    # Linear-Gaussian VAE decoder p(x|z)=N(z,.25); q=N(1,.25), x=2.
    vae_kl=.5*(.25/.2+(1-1.6)**2/.2-1+np.log(.2/.25))
    vae_log_evidence=-.5*(np.log(2*np.pi*1.25)+4/1.25)
    g=gradients()
    curves=training()
    p=prediction()
    result={"versions":{"numpy":np.__version__},"jacobian_max_abs_error":float(err),"inverse_max_abs_error":float(inv_err),
            "log_density_error":float(log_err),"linear":{"mean":mu.tolist(),"covariance":cov.tolist()},
            "banana":{"b":B,"standard_normal_kl":flow_kl(0.),"optimized_restricted_diagonal_kl":float(diagonal_kl),"exact_flow_kl":0.0,"diagonal_x_variance":float(v)},
            "vae":{"exact_posterior_mean":1.6,"exact_posterior_variance":.2,"log_evidence":float(vae_log_evidence),
                   "example_kl":float(vae_kl),"example_elbo":float(vae_log_evidence-vae_kl)},
            "gradient":g,"training":{"seeds":32,"steps":80,"evaluations_per_step":64,"evaluations_per_run":5120},"prediction":p}
    for name,c in curves.items():
        result["training"][name]={"final_mean_kl":float(c[:,-1].mean()),"final_median_kl":float(np.median(c[:,-1])),
                                   "median_kl_at_steps_1_10_40_80":[float(np.median(c[:,i])) for i in [1,10,40,80]],
                                   "fraction_final_kl_below_0_001":float(np.mean(c[:,-1]<.001))}
    (OUT/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    fig,ax=plt.subplots(1,3,figsize=(12,3.7),constrained_layout=True)
    rng=np.random.default_rng(9)
    u=rng.normal(size=(250,2))
    for label,pts,color in [("Base",u,"#94a3b8"),("Target flow",forward(u,B),"#176b87")]:
        ax[0].scatter(pts[:,0],pts[:,1],s=5,alpha=.35,label=label,color=color)
    ax[0].set(xlabel="z₁",ylabel="z₂",title="Posterior geometry");ax[0].legend(fontsize=8)
    for name,c in curves.items():
        ax[1].plot(np.arange(c.shape[1])*64,np.maximum(np.median(c,axis=0),1e-12),label=name)
    ax[1].set(yscale="log",xlabel="Gradient sample evaluations",ylabel="Median exact KL",title="Equal-budget convergence");ax[1].legend(fontsize=8)
    x=np.arange(6)
    ax[2].bar(x-.18,p["fixed"]["per_query_mse"],.36,label="fixed")
    ax[2].bar(x+.18,p["adaptive"]["per_query_mse"],.36,label="adaptive")
    ax[2].set(xlabel="Query index",ylabel="MSE",title="Predictive accuracy");ax[2].legend(fontsize=8)
    plt.rcParams["svg.fonttype"]="none"
    fig.savefig(OUT/"pilot.svg")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
