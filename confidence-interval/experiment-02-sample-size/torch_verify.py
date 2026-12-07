"""Independent autograd checks and a proposed logistic curvature diagnostic."""
import torch
torch.set_default_dtype(torch.float64)
p=torch.tensor(.2,requires_grad=True)
s,n=20,100
loss=-(s*p.log()+(n-s)*torch.log1p(-p))
g,=torch.autograd.grad(loss,p,create_graph=True)
h,=torch.autograd.grad(g,p)
assert torch.allclose(g,torch.tensor(0.))
assert torch.allclose(h,torch.tensor(n/(.2*.8)))
X=torch.tensor([[1.,0.],[1.,1.],[1.,2.],[1.,3.]])
y=torch.tensor([0.,1.,0.,1.])
b=torch.tensor([.2,-.3],requires_grad=True)
def objective(b):
    eta=X@b
    return (torch.nn.functional.softplus(eta)-y*eta).sum()
q=torch.sigmoid(X@b)
manual_g=X.T@(q-y)
manual_h=X.T@torch.diag(q*(1-q))@X
assert torch.allclose(torch.autograd.functional.jacobian(objective,b),manual_g)
assert torch.allclose(torch.autograd.functional.hessian(objective,b),manual_h)
print("Eigenvalues:",torch.linalg.eigvalsh(manual_h))
print("Derivative checks passed")
