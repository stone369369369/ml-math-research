"""Optional independent float64 PyTorch gradient and Hessian check."""
import numpy as np
import torch
import torch.nn.functional as F
from experiment import ACTS, WIDTH, dataset, init, evaluate

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
x, y, _, _ = dataset("moons")
theta = init(x.shape[1], 11)
X, Y = torch.tensor(x), torch.tensor(y, dtype=torch.float64)
d = x.shape[1]

def loss(theta, name):
    z = X @ theta[:WIDTH*d].reshape(WIDTH,d).T
    if name == "relu":
        h = F.relu(z)
    elif name == "tanh":
        h = torch.tanh(z)
    elif name == "gelu":
        h = F.gelu(z, approximate="none")
    else:
        beta = float(name.removeprefix("softplus"))
        h = torch.logaddexp(torch.zeros_like(z), beta*z)/beta
    logits = h @ theta[WIDTH*d:WIDTH*d+WIDTH] + theta[-1]
    return F.binary_cross_entropy_with_logits(logits,Y)

for name in ACTS:
    t = torch.tensor(theta,requires_grad=True)
    l = loss(t,name)
    g = torch.autograd.grad(l,t)[0].detach().numpy()
    h = torch.autograd.functional.hessian(lambda t:loss(t,name),t).detach().numpy()
    ln,gn,hn,*_ = evaluate(theta,x,y,name,True)
    np.testing.assert_allclose(l.item(),ln,atol=1e-10)
    np.testing.assert_allclose(g,gn,atol=1e-10)
    np.testing.assert_allclose(h,hn,atol=1e-10)
    print(name, "max Hessian error", np.max(abs(h-hn)))
