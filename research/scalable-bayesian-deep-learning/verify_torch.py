"""Independent float64 autograd and finite-difference checks; run after installing torch."""
import numpy as np
import torch
from experiment import forward, inverse, jacobian, finite_jacobian, B, linear_posterior

torch.set_default_dtype(torch.float64)

def flow(u,a,alpha):
    x,v=u.unbind(-1)
    return torch.stack((x,torch.exp(alpha*torch.tanh(x))*v+a*(x*x-1)),dim=-1)

def main():
    u=torch.tensor([.7,-.4],requires_grad=True)
    a=torch.tensor(.8,requires_grad=True)
    alpha=torch.tensor(.3,requires_grad=True)
    J=torch.autograd.functional.jacobian(lambda x:flow(x,a,alpha),u)
    np.testing.assert_allclose(J.detach().numpy(),jacobian(u.detach().numpy(),a.item(),alpha.item()),rtol=1e-11,atol=1e-11)
    np.testing.assert_allclose(J.detach().numpy(),finite_jacobian(lambda x:forward(x,a.item(),alpha.item()),u.detach().numpy()),atol=1e-8)
    z=flow(u,a,alpha)
    x,y=z.unbind()
    recovered=torch.stack((x,(y-a*(x*x-1))*torch.exp(-alpha*torch.tanh(x))))
    torch.testing.assert_close(recovered,u)
    torch.testing.assert_close(torch.linalg.slogdet(J).logabsdet,alpha*torch.tanh(u[0]))
    # Per-sample negative ELBO on normalized banana target, ignoring a-independent terms.
    samples=torch.tensor([[.4,.7],[-1.2,.3],[.2,-.9],[2.,.1]])
    h=samples[:,0]**2-1
    def loss(param):
        zis=flow(samples,param,torch.tensor(0.))
        residual=zis[:,1]-B*h
        return .5*(residual**2).mean()
    g=torch.autograd.grad(loss(a),a,create_graph=True)[0]
    manual=((a-B)*h**2+samples[:,1]*h).mean()
    torch.testing.assert_close(g,manual)
    H=torch.autograd.grad(g,a)[0]
    torch.testing.assert_close(H,(h*h).mean())
    eps=1e-5
    torch.testing.assert_close(g,(loss(a+eps)-loss(a-eps))/(2*eps),atol=1e-9,rtol=1e-8)
    # Linear Gaussian posterior, checked via Hessian of negative log joint.
    X=torch.tensor([[1.,0.],[1.,1.],[1.,2.]])
    y=torch.tensor([1.,2.,2.])
    mu,cov=linear_posterior()
    m=torch.tensor(mu,requires_grad=True)
    nlj=lambda w:.5*((X@w-y)**2).sum()+.5*(w*w).sum()
    torch.testing.assert_close(torch.autograd.grad(nlj(m),m)[0],torch.zeros(2),atol=1e-12,rtol=0)
    HP=torch.autograd.functional.hessian(nlj,m)
    torch.testing.assert_close(torch.linalg.inv(HP),torch.tensor(cov))
    print("PASS: analytic/finite-difference Jacobian, inverse, logdet, ELBO gradient/Hessian, linear posterior")

if __name__=="__main__":
    main()
