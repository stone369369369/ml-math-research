import torch
torch.set_default_dtype(torch.float64)
torch.manual_seed(7)
X=torch.randn(20,4); y=torch.randint(0,2,(20,)).double(); b=torch.randn(4,requires_grad=True)
for alpha in [0.,1.]:
    def loss(t):
        z=X@t
        return (torch.nn.functional.softplus(z)-y*z).sum()+alpha*(t@t)/2
    q=torch.sigmoid(X@b)
    g=X.T@(q-y)+alpha*b
    H=X.T@((q*(1-q))[:,None]*X)+alpha*torch.eye(4)
    assert torch.allclose(g,torch.autograd.functional.jacobian(loss,b))
    assert torch.allclose(H,torch.autograd.functional.hessian(loss,b))
    v=torch.randn(4); h=1e-5
    fd=(torch.autograd.functional.jacobian(loss,b+h*v)-torch.autograd.functional.jacobian(loss,b-h*v))/(2*h)
    assert torch.allclose(fd,H@v,atol=1e-7,rtol=1e-5)
print("Gradient, Hessian and HVP checks passed")
