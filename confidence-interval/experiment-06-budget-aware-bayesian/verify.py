import numpy as np
import torch

rng = np.random.default_rng(7)
d = np.geomspace(1., 100., 16)
v = rng.normal(size=16) * np.sqrt(d) / 4
g = rng.normal(size=16)
H = np.diag(d) + np.outer(v, v)
def mv(x):
    return d*x + v*(v@x)
np.testing.assert_allclose(mv(g), H@g)
u = np.linalg.solve(H, g)
truth = g@u
oracle = np.sum(g*g/d) - np.sum(g*v/d)**2/(1+np.sum(v*v/d))
np.testing.assert_allclose(truth, oracle)
for t in [0., .5, 1.]:
    approx = t*u
    r = g-mv(approx)
    lower = 2*g@approx-approx@mv(approx)
    upper = lower+r@r
    assert lower-1e-10 <= truth <= upper+1e-10
    np.testing.assert_allclose(truth-lower, r@np.linalg.solve(H,r), atol=1e-10)
T = torch.tensor(H, dtype=torch.float64)
x = torch.tensor(u, dtype=torch.float64, requires_grad=True)
direction = torch.tensor(g, dtype=torch.float64)
loss = (x@(T@x))/2
gradient, = torch.autograd.grad(loss,x,create_graph=True)
hvp, = torch.autograd.grad(gradient@direction,x)
np.testing.assert_allclose(hvp.detach().numpy(),mv(g))
print("NumPy and PyTorch checks passed")
