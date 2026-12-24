"""Optional independent PyTorch float64 checks (not run in the original environment)."""
import numpy as np
import torch
from experiment import activate, gradient

def main():
    rng=np.random.default_rng(42)
    for kind,fn in [("sigmoid",torch.sigmoid),("relu",torch.relu),("softplus",torch.nn.functional.softplus)]:
        x=rng.normal(size=(5,3)); y=np.array([0,1,1,0,1])
        weights=[rng.normal(size=(3,4))*.2,rng.normal(size=(4,2))*.2]
        biases=[np.full(4,.1),np.zeros(2)]
        loss,gw,gb=gradient(x,y,weights,biases,kind)
        tw=[torch.tensor(w,requires_grad=True) for w in weights]
        tb=[torch.tensor(b,requires_grad=True) for b in biases]
        tx=torch.tensor(x)
        tl=torch.nn.functional.cross_entropy(fn(tx@tw[0]+tb[0])@tw[1]+tb[1],torch.tensor(y))
        tl.backward()
        np.testing.assert_allclose(tl.item(),loss,atol=1e-12)
        for t,n in list(zip(tw,gw))+list(zip(tb,gb)):
            np.testing.assert_allclose(t.grad.numpy(),n,atol=1e-12)
        print(kind,"passed")
if __name__=="__main__": main()
