"""Fixed nonlinear Gaussian decoder + learned amortized VI (VAE-style pilot).
Not a jointly trained VAE. Exact-ish evidence via 1D Gauss-Hermite quadrature.
"""
import json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from numpy.polynomial.hermite import hermgauss
import torch
from torch import nn

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
NOISE=.7
B=1.2
LOG2PI=np.log(2*np.pi)
OUT=Path(__file__).resolve().parent/"results"

def data(seed,n):
    gen=torch.Generator().manual_seed(seed)
    z=torch.randn(n,2,generator=gen)
    return decode(z)+NOISE*torch.randn(n,2,generator=gen)

def decode(z):
    return torch.stack((z[...,0],z[...,1]+B*(z[...,0]**2-1)),dim=-1)

class Encoder(nn.Module):
    def __init__(self,use_flow):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(2,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,5))
        self.use_flow=use_flow
    def sample(self,x,eps):
        raw=self.net(x)
        m=raw[:,:2]
        log_s=2*torch.tanh(raw[:,2:4]/2)
        u=m[:,None,:]+log_s.exp()[:,None,:]*eps
        if self.use_flow:
            a=2*torch.tanh(raw[:,4:5])
            z=torch.stack((u[...,0],u[...,1]+a*(u[...,0]**2-1)),dim=-1)
        else:
            z=u
        logq=-.5*(eps.square().sum(-1)+2*LOG2PI)-log_s.sum(-1)[:,None]
        return z,logq

def elbo_samples(model,x,eps):
    z,logq=model.sample(x,eps)
    logprior=-.5*(z.square().sum(-1)+2*LOG2PI)
    loglik=-.5*(((x[:,None,:]-decode(z))/NOISE).square().sum(-1)+2*LOG2PI+4*np.log(NOISE))
    return logprior+loglik-logq

def evidence(x,n_nodes):
    nodes,w=hermgauss(n_nodes)
    V=NOISE**2
    m=x[:,0]/(1+V)
    s=np.sqrt(V/(1+V))
    z=m[:,None]+np.sqrt(2)*s*nodes[None,:]
    log_p_x1=-.5*(LOG2PI+np.log(1+V)+x[:,0]**2/(1+V))
    log_p_x2=-.5*(LOG2PI+np.log(1+V)+(x[:,1,None]-B*(z*z-1))**2/(1+V))
    return log_p_x1+logsumexp(log_p_x2+np.log(w)[None,:]-.5*np.log(np.pi),axis=1)

def main():
    train=data(111,2048)
    test=data(222,512)
    # Account for quadrature approximation explicitly.
    truth=evidence(test.numpy(),128)
    coarse=evidence(test.numpy(),64)
    fine=evidence(test.numpy(),256)
    results={"train_n":2048,"heldout_n":512,"steps":400,"batch":64,"mc_train":4,
             "train_latent_evaluations_per_run":400*64*4,"test_mc":256,
             "noise_sd":NOISE,"decoder_b":B,"quadrature_nodes":256,
             "quadrature_64_vs_128_mean_abs":float(np.mean(abs(truth-coarse))),
             "quadrature_128_vs_256_mean_abs":float(np.mean(abs(truth-fine))),
             "quadrature_128_vs_256_max_abs":float(np.max(abs(truth-fine))),
             "runs":[],"torch_version":str(torch.__version__)}
    for seed in [17,18,19,20,21]:
        for use_flow in [False,True]:
            torch.manual_seed(seed)
            model=Encoder(use_flow)
            opt=torch.optim.Adam(model.parameters(),lr=.003)
            gen=torch.Generator().manual_seed(seed+100)
            for step in range(results["steps"]):
                x=train[torch.randint(len(train),(64,),generator=gen)]
                eps=torch.randn(64,4,2,generator=gen)
                loss=-elbo_samples(model,x,eps).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
                opt.step()
            with torch.no_grad():
                eps=torch.randn(len(test),256,2,generator=torch.Generator().manual_seed(seed+1000))
                terms=elbo_samples(model,test,eps).numpy()
                estimate=terms.mean(axis=1)
                gap=fine-estimate
                results["runs"].append({"seed":seed,"family":"flow" if use_flow else "diagonal",
                    "heldout_elbo_mean":float(estimate.mean()),
                    "heldout_kl_estimate":float(gap.mean()),
                    "conditional_mc_se_mean_elbo":float(np.sqrt(np.sum(terms.var(axis=1,ddof=1)/256))/len(test))})
    for name in ["diagonal","flow"]:
        gaps=np.array([r["heldout_kl_estimate"] for r in results["runs"] if r["family"]==name])
        results[name]={"mean_heldout_kl":float(gaps.mean()),"seed_sd":float(gaps.std(ddof=1))}
    OUT.mkdir(exist_ok=True)
    (OUT/"amortized.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results,indent=2))

if __name__=="__main__":
    main()
