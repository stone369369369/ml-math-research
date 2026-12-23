"""Independent float64 autograd: gradient, HVP and full Hessian at test states."""
import numpy as np
import torch
from experiment import Quadratic, Logistic, TanhNet, dense_hessian

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
rng=np.random.default_rng(17)
for p in [Quadratic(0,1000),Logistic(0),TanhNet(0)]:
    x_np=p.initial+rng.normal(scale=.08,size=len(p.initial))
    x=torch.tensor(x_np,requires_grad=True)
    v=torch.tensor(rng.normal(size=len(x_np)))
    if isinstance(p, Quadratic):
        A=torch.tensor(p.A)
        def objective(t): return .5*t@A@t
    else:
        X=torch.tensor(p.X); y=torch.tensor(p.y,dtype=torch.float64)
        def objective(t):
            if isinstance(p,Logistic): z=X@t
            else:
                n=p.d*p.m
                W=t[:n].reshape(p.d,p.m);b=t[n:n+p.m];a=t[n+p.m:n+2*p.m];c=t[-1]
                z=torch.tanh(X@W+b)@a+c
            return torch.nn.functional.binary_cross_entropy_with_logits(z,y)+.5*p.reg*(t@t)
    loss=objective(x)
    g,=torch.autograd.grad(loss,x,create_graph=True)
    hv,=torch.autograd.grad(g@v,x)
    H=torch.autograd.functional.hessian(objective,x)
    np.testing.assert_allclose(loss.detach().numpy(),p.loss(x_np),rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(g.detach().numpy(),p.grad(x_np),rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(hv.detach().numpy(),p.hvp(x_np,v.numpy()),rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(H.detach().numpy(),dense_hessian(p,x_np),rtol=1e-10,atol=1e-10)
    print(p.name,"loss, gradient, HVP, Hessian verified")
