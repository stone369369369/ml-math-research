"""Optional independent PyTorch verification; install torch before running."""
import numpy as np
import torch
import torch.nn.functional as F
from study import dataset, initialize, forward_backward, loss_grad
x,y,*_=dataset(11); x=x[:8].astype(np.float64); y=y[:8]
w={k:v.astype(np.float64) for k,v in initialize(11).items()}
l,_,g=forward_backward(x,y,w,True,True)
X=torch.tensor(x); Y=torch.tensor(y,dtype=torch.long)
W={k:torch.tensor(v,requires_grad=True) for k,v in w.items()}
q=X@W["Wq"]; k=X@W["Wk"]; v=X@W["Wv"]
a=torch.softmax((q@k.transpose(-2,-1))*float(np.float32(1/np.sqrt(x.shape[-1]))),dim=-1)
r=X+(a@v)@W["Wo"]
b=r+torch.tanh(r@W["W1"]+W["b1"])@W["W2"]+W["b2"]
z=b.mean(1)@W["Wc"]+W["bc"]
loss=F.cross_entropy(z,Y); loss.backward()
np.testing.assert_allclose(loss.item(),l,atol=1e-10)
for key in W: np.testing.assert_allclose(W[key].grad.numpy(),g[key],atol=1e-9,rtol=1e-7)
z=torch.tensor([[1000.,1001.,-1000.]],dtype=torch.float64,requires_grad=True)
y=torch.tensor([2]); loss=F.cross_entropy(z,y); loss.backward()
l,p,g=loss_grad(z.detach().numpy(),y.numpy())
np.testing.assert_allclose(loss.item(),l[0],atol=1e-10)
np.testing.assert_allclose(z.grad.numpy(),g,atol=1e-10)
print("PyTorch independent autograd checks passed.")
