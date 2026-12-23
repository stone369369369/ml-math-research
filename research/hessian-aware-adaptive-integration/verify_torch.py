"""Optional independent PyTorch autograd checks; requires torch."""
import numpy as np
import torch
from study import make_problem

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)

for name in ("quadratic","logistic","tanh"):
    seed=2
    rng=np.random.default_rng(seed)
    loss,grad,hess,p,_=make_problem(name,seed)
    if name=="quadratic":
        A=torch.diag(torch.tensor([1.,100.]))
        def L(z): return .5*z@A@z
    elif name=="logistic":
        X=rng.normal(size=(128,2))*[1.,12.]
        y=(rng.random(len(X))<1/(1+np.exp(-(X@[.8,.09])))).astype(float)
        X,y=torch.tensor(X),torch.tensor(y)
        def L(z): return (torch.nn.functional.softplus(X@z)-y*(X@z)).mean()+.05/2*(z@z)
    else:
        x=np.linspace(-2,2,128)
        y=2*np.tanh(1.4*x-.3)+.4+.05*rng.normal(size=x.size)
        x,y=torch.tensor(x),torch.tensor(y)
        def L(z):
            a,w,b,c=z
            r=a*torch.tanh(w*x+b)+c-y
            return .5*(r*r).mean()+.01/2*(z@z)
    z=torch.tensor(p,requires_grad=True)
    g=torch.autograd.grad(L(z),z,create_graph=True)[0]
    H=torch.autograd.functional.hessian(L,z)
    v=torch.arange(1,len(p)+1,dtype=z.dtype)
    Hv=torch.autograd.grad(g@v,z)[0]
    np.testing.assert_allclose(L(z).item(),loss(p),atol=1e-10)
    np.testing.assert_allclose(g.detach().numpy(),grad(p),atol=1e-9)
    np.testing.assert_allclose(H.detach().numpy(),hess(p),atol=1e-9)
    np.testing.assert_allclose(Hv.detach().numpy(),hess(p)@v.numpy(),atol=1e-9)
    print(name,"loss, gradient, Hessian and HVP passed")
