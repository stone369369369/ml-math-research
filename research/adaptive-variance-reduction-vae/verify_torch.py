"""Double-precision autograd checks against the NumPy implementation."""
import json
import numpy as np
import torch
import torch.nn.functional as F
from experiment import init, grads, fit_controls, features, scalar, OUT

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)

def verify(method):
    rng=np.random.default_rng(3)
    p=init(rng)
    x=(rng.random((5,64))>.5).astype(float)
    e=rng.standard_normal((16,5,4))
    if method=="pathwise_8":
        e=e[:8]
    if method=="antithetic_16":
        e=np.concatenate((e[:8],-e[:8]))
    expected,_=grads(p,x,e,method)
    q={n:torch.tensor(v,requires_grad=True) for n,v in p.items()}
    X,E=torch.tensor(x),torch.tensor(e)
    a=torch.tanh(X@q["W"]+q["b"])
    mu=a@q["M"]+q["m"]
    rho=a@q["R"]+q["r"]
    z=mu+rho.exp()*E
    t=torch.tanh(z@q["U"]+q["u"])
    logits=t@q["V"]+q["v"]
    loss=F.binary_cross_entropy_with_logits(logits,X.expand_as(logits),reduction="none").sum(-1)
    kl=.5*(mu.square()+(2*rho).exp()-1-2*rho).sum(-1).mean()
    enc=["W","b","M","m","R","r"]
    dec=["U","u","V","v"]
    if method=="adaptive_8+8":
        # Per-sample derivatives of the reconstruction with respect to z.
        dz=torch.autograd.grad(loss.sum(),z,retain_graph=True)[0]
        raw=torch.stack((dz,dz*rho.exp()*E),-1).detach().numpy()
        coef=fit_controls(e[:8],raw[:8])
        correction=np.einsum("kbdi,bdij->kbdj",features(e[8:]),coef).mean(0)
        correction=torch.tensor(correction)
        # Stop gradients through the pilot fit and controls.
        encoder_objective=loss[8:].mean()+kl-(correction[...,0]*mu+correction[...,1]*rho).sum(-1).mean()
    else:
        encoder_objective=loss.mean()+kl
    ge=torch.autograd.grad(encoder_objective,[q[n] for n in enc],retain_graph=True)
    gd=torch.autograd.grad(loss.mean(),[q[n] for n in dec])
    errs={n:float(np.max(np.abs(g.detach().numpy()-expected[n])))
          for n,g in zip(enc+dec,ge+gd)}
    assert max(errs.values())<1e-10, errs
    return errs

def scalar_check():
    mu=torch.tensor(1.2,requires_grad=True)
    rho=torch.tensor(np.log(.7),requires_grad=True)
    e=torch.tensor([-.8,.2,1.1])
    z=mu+rho.exp()*e
    f=.5*(z+.4).square()
    actual=torch.autograd.grad(f.mean(),[mu,rho])
    expected=((1.6+.7*e).mean(),((1.6+.7*e)*.7*e).mean())
    err=max(float(abs(a-b)) for a,b in zip(actual,expected))
    assert err<1e-12
    # Analytic expected objective gradient.
    l=.5*((mu+.4).square()+(2*rho).exp())
    exact=torch.autograd.grad(l,[mu,rho])
    assert np.allclose([float(t) for t in exact],[1.6,.49])
    return {"sample_gradient_max_abs_error":err,"exact_expected_gradient":[float(t) for t in exact]}

def main():
    OUT.mkdir(exist_ok=True)
    res={"torch_version":torch.__version__,"dtype":"float64","scalar":scalar_check(),
         "network":{m:verify(m) for m in ("pathwise_8","pathwise_16","antithetic_16","adaptive_8+8")}}
    (OUT/"torch_verification.json").write_text(json.dumps(res,indent=2)+"\n")
    print(json.dumps(res,indent=2))
if __name__=="__main__":
    main()
