"""Optional independent PyTorch autograd check (requires torch; not used by training)."""
import numpy as np
import torch
import torch.nn.functional as F
from experiment import D, SHAPES, N, init, data, grad_loss, hvp

def torch_loss(theta, x, y, kind):
    wq,wk,wv,wo,w1,b1,w2,b2,wc,bc=[a.reshape(s) for a,s in zip(theta.split([int(np.prod(s)) for s in SHAPES]),SHAPES)]
    q,k,v=x@wq,x@wk,x@wv
    p=torch.softmax(q@k.transpose(-2,-1)/np.sqrt(D),dim=-1)
    r=x+(p@v)@wo
    z=r@w1+b1
    a=F.gelu(z,approximate='none') if kind=='gelu' else torch.tanh(z)
    h=r+a@w2+b2
    return F.cross_entropy(h[:,0]@wc+bc,y.argmax(-1))

def main():
    rng=np.random.default_rng(42); theta=init(5); x,y=data(55,12)
    v=rng.normal(size=N); v/=np.linalg.norm(v)
    for kind in ('gelu','tanh'):
        t=torch.tensor(theta,dtype=torch.float64,requires_grad=True)
        xt,yt,vt=[torch.tensor(z,dtype=torch.float64) for z in (x,y,v)]
        L=torch_loss(t,xt,yt,kind)
        g,=torch.autograd.grad(L,t,create_graph=True)
        Hv,=torch.autograd.grad(g@vt,t)
        loss,numpy_g,*_=grad_loss(theta,x,y,kind)
        errors=[abs(float(L.detach())-loss),np.linalg.norm(g.detach().numpy()-numpy_g),np.linalg.norm(Hv.detach().numpy()-hvp(theta,v,x,y,kind))]
        print(kind,errors)
        assert max(errors)<1e-9
if __name__=='__main__': main()
