"""Independent PyTorch implementations and checks: run after installing torch."""
import numpy as np
import torch
from projects import regression, autodiff, jacobian, hessian

torch.set_default_dtype(torch.float64)


def main():
    X=torch.tensor([[1.,1.],[2.,1.],[3.,1.]])
    y=torch.tensor([3.,5.,7.]); w=torch.tensor([1.,0.],requires_grad=True)
    L=((X@w-y)**2).mean()/2; L.backward()
    np.testing.assert_allclose(w.grad.numpy(),regression.loss_grad(X.numpy(),y.numpy(),w.detach().numpy())[1])
    for name in ['SGD','Momentum','Adam']:
        p=torch.zeros(2,requires_grad=True)
        optimizer=(torch.optim.Adam([p],lr=.02) if name=='Adam' else torch.optim.SGD([p],lr=.02,momentum=.9 if name=='Momentum' else 0))
        for _ in range(200):
            optimizer.zero_grad(); loss=((X@p-y)**2).mean()/2; loss.backward(); optimizer.step()
        assert torch.isfinite(p).all(); print(name,p.detach().tolist())
    a,b=torch.tensor(.2,requires_grad=True),torch.tensor(-.7,requires_grad=True)
    z=(a*b+a).tanh()+(a-b)**2; z.backward()
    av,bv=autodiff.Value(.2),autodiff.Value(-.7); autodiff.fn(av,bv).backward()
    np.testing.assert_allclose([a.grad.item(),b.grad.item()],[av.grad,bv.grad])
    z=torch.tensor([1.,2.,3.]); J=torch.func.jacrev(lambda t:torch.softmax(t,dim=0))(z)
    np.testing.assert_allclose(J.numpy(),jacobian.softmax_jacobian(z.numpy()),atol=1e-12)
    x=torch.linspace(-2,2,81); y=1.5*torch.tanh(1.2*x); t=torch.tensor([.15,.2])
    def loss(t): return ((t[1]*torch.tanh(t[0]*x)-y)**2).mean()/2
    H=torch.func.hessian(loss)(t)
    np.testing.assert_allclose(H.numpy(),hessian.loss_grad_hessian(t.numpy(),x.numpy(),y.numpy())[2],atol=1e-12)
    v=torch.ones(2); _,hv=torch.func.jvp(torch.func.grad(loss),(t,),(v,)); torch.testing.assert_close(hv,H@v)
    print('All PyTorch cross-checks passed.')


if __name__=='__main__': main()
