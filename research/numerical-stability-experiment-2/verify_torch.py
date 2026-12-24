"""Optional independent PyTorch float64 function and autograd checks."""
import numpy as np
import torch
import torch.nn.functional as F
from experiment import softplus, softmax, bce, bce_gradient

z=torch.tensor([-1000.,-50.,-4.,0.,4.,50.,1000.],dtype=torch.float64,requires_grad=True)
a=z.detach().numpy()
# PyTorch's thresholded softplus and fused BCE may round tiny tails differently.
np.testing.assert_allclose(F.softplus(z).detach().numpy(),softplus(a,"stable"),atol=1e-12,rtol=1e-12)
for target in (0.,1.):
    y=torch.full_like(z,target)
    loss=F.binary_cross_entropy_with_logits(z,y,reduction="none")
    g=torch.autograd.grad(loss.sum(),z,create_graph=True)[0]
    np.testing.assert_allclose(loss.detach().numpy(),bce(a,target,"stable"),atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(g.detach().numpy(),bce_gradient(a,target,"stable"),atol=1e-12,rtol=1e-12)
    curv=torch.autograd.grad(g.sum(),z)[0]
    e=np.exp(-np.abs(a))
    np.testing.assert_allclose(curv.detach().numpy(),e/(1+e)**2,atol=1e-12,rtol=1e-12)
v=torch.tensor([1000.,1001.,1002.],dtype=torch.float64,requires_grad=True)
p=softmax(v.detach().numpy(),"shifted")
np.testing.assert_allclose(torch.softmax(v,0).detach().numpy(),p,rtol=1e-14)
J=torch.autograd.functional.jacobian(lambda x:torch.softmax(x,0),v)
np.testing.assert_allclose(J.detach().numpy(),np.diag(p)-np.outer(p,p),atol=1e-14)
print("PyTorch values, gradients, BCE curvature and softmax Jacobian agree within specified tolerances.")
