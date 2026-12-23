"""Optional independent autograd verification (pip install torch separately)."""
import numpy as np
import torch
from experiment import Field, TRUE_MEANS

x = torch.tensor([[[0.2,1.1],[-0.1,-0.8]]],dtype=torch.float64,requires_grad=True)
means = torch.tensor(TRUE_MEANS[None],dtype=torch.float64)
u = 0.2
s2 = np.exp(u)
logp = torch.logsumexp(-((x[:,:,None,:]-means[:,None,:,:])**2).sum(-1)/(2*s2),dim=-1)
score, = torch.autograd.grad(logp.sum(),x,create_graph=True)
numpy_score = -2*Field(TRUE_MEANS[None])(x.detach().numpy(),u)/s2
np.testing.assert_allclose(score.detach().numpy(),numpy_score,rtol=1e-11,atol=1e-11)
# Hessian of log density for first input, directional derivative
v = torch.tensor([[[1.,-0.5],[0.,0.]]],dtype=torch.float64)
hvp, = torch.autograd.grad((score*v).sum(),x)
eps=1e-5
def s(xn):
    return -2*Field(TRUE_MEANS[None])(xn,u)/s2
numeric=(s(x.detach().numpy()+eps*v.numpy())-s(x.detach().numpy()-eps*v.numpy()))/(2*eps)
np.testing.assert_allclose(hvp.detach().numpy(),numeric,rtol=1e-7,atol=1e-8)
print("Torch score and Hessian-vector product agree with NumPy.")
