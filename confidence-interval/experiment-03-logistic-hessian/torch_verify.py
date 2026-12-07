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
    ag=torch.autograd.functional.jacobian(loss,b); ah=torch.autograd.functional.hessian(loss,b)
    v=torch.randn(4); h=1e-5
    fd=(torch.autograd.functional.jacobian(loss,b+h*v)-torch.autograd.functional.jacobian(loss,b-h*v))/(2*h)
    hv=torch.autograd.functional.hvp(loss,b,v)[1]
    assert torch.allclose(g,ag) and torch.allclose(H,ah) and torch.allclose(fd,H@v,atol=1e-7,rtol=1e-5) and torch.allclose(hv,H@v)
    print(alpha, 'gradient', (g-ag).abs().max().item(), 'Hessian', (H-ah).abs().max().item(), 'HVP', (hv-H@v).abs().max().item(), 'finite difference', (fd-H@v).abs().max().item())
