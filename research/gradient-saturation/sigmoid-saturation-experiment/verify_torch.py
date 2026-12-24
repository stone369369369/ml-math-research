"""Optional independent PyTorch autograd verification (float64, CPU)."""
import numpy as np
import torch
from experiment import slope, sigmoid, gradient, init, data

torch.manual_seed(0)
z=torch.tensor([-20.,-10.,-5.,0.,5.,10.,20.],dtype=torch.float64,requires_grad=True)
p=torch.sigmoid(z)
g=torch.autograd.grad(p.sum(),z,create_graph=True)[0]
h=torch.autograd.grad(g.sum(),z)[0]
zn=z.detach().numpy()
np.testing.assert_allclose(g.detach().numpy(),slope(zn),rtol=1e-7,atol=1e-15)
np.testing.assert_allclose(h.detach().numpy(),slope(zn)*(1-2*sigmoid(zn)),rtol=1e-7,atol=1e-15)

x,y,*_=data(11)
w,b=init(11,2,1,0)
dw,db,*_=gradient(x,y,w,b,"sigmoid")
tw=[torch.tensor(v,requires_grad=True) for v in w]
tb=[torch.tensor(v,requires_grad=True) for v in b]
a=torch.tensor(x)
for W,B in zip(tw[:-1],tb[:-1]):
    a=torch.sigmoid(a@W+B)
logit=a@tw[-1]+tb[-1]
loss=torch.nn.functional.binary_cross_entropy_with_logits(logit,torch.tensor(y))
loss.backward()
for p,g in zip(tw+tb,dw+db):
    np.testing.assert_allclose(p.grad.numpy(),g,atol=1e-12,rtol=1e-9)
print("PASS: scalar first/second derivative and all two-layer parameter gradients")
