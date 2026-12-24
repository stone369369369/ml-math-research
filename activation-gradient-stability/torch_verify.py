"""Independent PyTorch autograd verification. Requires torch; no dataset download."""
import numpy as np
import torch
from research import network, grads, jacobian, transformer, finite_jac

torch.set_default_dtype(torch.float64)
T = lambda x: torch.tensor(x, dtype=torch.float64)
F = torch.nn.functional
rng=np.random.default_rng(17)
x=rng.normal(size=(4,3));y=np.array([0,1,2,3])
w,b=network(17,3,4,2,"gelu","xavier")
_,gw,gb,*_=grads(x,y,w,b,"gelu")
W=[T(v).requires_grad_() for v in w]; B=[T(v).requires_grad_() for v in b]
def hidden(t):
    for a,c in zip(W[:-1],B[:-1]): t=F.gelu(t@a+c,approximate="none")
    return t
loss=F.cross_entropy(hidden(T(x))@W[-1]+B[-1],torch.tensor(y,dtype=torch.long))
auto=torch.autograd.grad(loss,W+B)
for v,r in zip(auto,gw+gb): np.testing.assert_allclose(v.detach().numpy(),r,rtol=1e-9,atol=1e-10)
J=torch.autograd.functional.jacobian(hidden,T(x[0]))
np.testing.assert_allclose(J.detach().numpy(),jacobian(x[0],w,b,"gelu"),atol=1e-10)
th=T([.7,-.2]).requires_grad_(); a=T([1.3,1.]); v=T([.2,-.4])
def objective(t): return .5*(torch.tanh(t@a)+.3)**2
H=torch.autograd.functional.hessian(objective,th)
s=np.tanh(.7*1.3-.2); d=1-s*s
expected=(d*d+(s+.3)*(-2*s*d))*np.outer(a.numpy(),a.numpy())
np.testing.assert_allclose(H.detach().numpy(),expected,atol=1e-10)
_,hvp=torch.autograd.functional.hvp(objective,th,v)
np.testing.assert_allclose(hvp.numpy(),expected@v.numpy(),atol=1e-10)
for kind in ("gelu","silu","swiglu"):
    f=transformer(11,2,kind,"pre",True)
    X=rng.normal(size=(3,6))
    def tf(t):
        for q,k,v,o,a,g,b in f.params:
            q,k,v,o,a,g,b=map(T,(q,k,v,o,a,g,b))
            h=F.layer_norm(t,(6,),eps=1e-5)
            t=t+torch.softmax((h@q)@(h@k).T/np.sqrt(6),dim=-1)@(h@v)@o
            h=F.layer_norm(t,(6,),eps=1e-5)
            u=F.gelu(h@a,approximate="none") if kind=="gelu" else F.silu(h@a)
            if kind=="swiglu":u=u*(h@g)
            t=t+u@b
        return t
    np.testing.assert_allclose(tf(T(X)).detach().numpy(),f(X),atol=1e-10)
    J=torch.autograd.functional.jacobian(tf,T(X)).reshape(X.size,X.size)
    np.testing.assert_allclose(J.detach().numpy(),finite_jac(f,X),rtol=1e-4,atol=1e-6)
print("PyTorch checks passed: MLP gradient/Jacobian, Hessian/HVP, Transformer forward/Jacobian.")
