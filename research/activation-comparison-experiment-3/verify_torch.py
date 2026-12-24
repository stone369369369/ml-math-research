"""Optional independent PyTorch autograd verification (float64)."""
import numpy as np
import torch
from run_experiment import ACTS, init, flat, unflat, grad, hvp

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
rng=np.random.default_rng(101)
x=rng.normal(size=(7,3)); y=(rng.random((7,1))>.5).astype(float)
for name in ACTS:
    p=init(3,4,2,7,1.,.2)
    v=rng.normal(size=flat(p).size); v/=np.linalg.norm(v)
    theta=torch.tensor(flat(p),requires_grad=True)
    a=torch.tensor(x); target=torch.tensor(y); off=0
    for i,(w,b) in enumerate(p):
        wt=theta[off:off+w.size].reshape(w.shape); off+=w.size
        bt=theta[off:off+b.size].reshape(b.shape); off+=b.size
        a=a@wt+bt
        if i<len(p)-1:
            if name=="sigmoid": a=torch.sigmoid(a)
            elif name=="relu": a=torch.relu(a)
            else: a=torch.nn.functional.softplus(a)
    loss=torch.nn.functional.binary_cross_entropy_with_logits(a,target)
    g=torch.autograd.grad(loss,theta,create_graph=True)[0]
    hv=torch.autograd.grad(g@torch.tensor(v),theta)[0]
    np.testing.assert_allclose(g.detach().numpy(),flat(grad(p,x,y,name)[0]),rtol=1e-8,atol=1e-10)
    np.testing.assert_allclose(hv.detach().numpy(),flat(hvp(p,unflat(v,p),x,y,name)),rtol=1e-8,atol=1e-10)
    print(name,"gradient/HVP verified")
