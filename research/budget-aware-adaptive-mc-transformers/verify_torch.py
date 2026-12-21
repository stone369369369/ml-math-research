"""Independent PyTorch checks; run after installing torch. No downloads."""
import numpy as np
import torch
from study import softmax, encoder, layernorm, allocate

torch.set_default_dtype(torch.float64)

def check_head():
    rng=np.random.default_rng(15); x=rng.normal(size=(5,3)); y=np.array([0,2,1,2,0]); w=rng.normal(size=(3,3)); prior=1.2
    p=softmax(x@w); expected=x.T@(p-np.eye(3)[y])+prior*w
    diagonal=(x*x).T@(p*(1-p))+prior
    xt=torch.tensor(x); yt=torch.tensor(y); wt=torch.tensor(w,requires_grad=True)
    def loss(v):
        return torch.nn.functional.cross_entropy(xt@v.reshape(3,3),yt,reduction='sum')+prior*(v*v).sum()/2
    f=loss(wt); g=torch.autograd.grad(f,wt)[0]; H=torch.autograd.functional.hessian(loss,wt.detach().reshape(-1))
    np.testing.assert_allclose(g.detach().numpy(),expected,rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(H.diag().reshape(3,3).numpy(),diagonal,rtol=1e-10,atol=1e-10)
    # Jacobian of softmax for a single logit vector
    z=xt[0]@wt; s=softmax(z.detach().numpy()); J=torch.autograd.functional.jacobian(lambda a:torch.softmax(a,dim=-1),z)
    np.testing.assert_allclose(J.numpy(),np.diag(s)-np.outer(s,s),atol=1e-10)
    eps=rng.normal(size=(9,3)); vari=1/diagonal; mu=x[0]@w; sd=np.sqrt((x[0]**2)@vari)
    np.testing.assert_allclose(torch.softmax(torch.tensor(mu)+torch.tensor(sd)*torch.tensor(eps),dim=-1).numpy(),softmax(mu+sd*eps),atol=1e-10)
    print('PASS: softmax Jacobian, MAP gradient, Hessian diagonal, Gaussian logit draws')

def check_encoder():
    r=np.random.default_rng(12); images=r.normal(size=(3,8,8)); rng=np.random.default_rng(4); d=12; h=2
    def w(a,b): return torch.tensor(rng.normal(size=(a,b))/np.sqrt(a))
    def norm(z): return torch.nn.functional.layer_norm(z,(d,),eps=1e-5)
    p=torch.tensor(images).reshape(-1,4,2,4,2).permute(0,1,3,2,4).reshape(-1,16,4)
    x=p@w(4,d)+torch.tensor(rng.normal(0,.3,(16,d)))
    u=norm(x); q,k,v=[(u@w(d,d)).reshape(-1,16,h,d//h).permute(0,2,1,3) for _ in range(3)]
    a=torch.softmax(q@k.transpose(-1,-2)/np.sqrt(d//h),dim=-1)@v
    x=x+a.permute(0,2,1,3).reshape(-1,16,d)@w(d,d)
    x=x+torch.relu(norm(x)@w(d,2*d))@w(2*d,d)
    res=torch.cat([norm(x).reshape(len(x),-1)/np.sqrt(16*d),torch.ones(len(x),1)],dim=1)
    np.testing.assert_allclose(res.numpy(),encoder(images),rtol=1e-10,atol=1e-10)
    print('PASS: independent PyTorch two-head attention encoder parity')

if __name__=='__main__':
    check_head(); check_encoder()
