"""Optional independent automatic-differentiation checks for all three models."""
import numpy as np
import torch
from study import TRUE, objective, jac, hessian


def run():
    rng = np.random.default_rng(123)
    for kind, truth in TRUE.items():
        x = rng.normal(size=(20, 3 if kind == 'transformer' else 2))
        y = rng.integers(0, 2, 20).astype(float)
        w = torch.tensor(truth, dtype=torch.float64)
        X, Y = torch.tensor(x), torch.tensor(y)

        def loss(v):
            if kind == 'logistic':
                z = v[0] + X @ v[1:]
            elif kind == 'bnn':
                z = v[0] + torch.tanh(X @ v[1:5].reshape(2,2) + v[5:7]) @ v[7:9]
            else:
                q,k,val = X*v[0], X*v[1], X*v[2]
                a = torch.softmax(q[:,:,None]*k[:,None,:], dim=-1)
                z = v[4] + v[3]*(X + torch.einsum('nij,nj->ni',a,val)).mean(dim=1)
            return torch.nn.functional.binary_cross_entropy_with_logits(z,Y,reduction='sum') + .5*(v@v)

        f=lambda v: objective(kind,v,x,y,1.)
        g=torch.autograd.functional.jacobian(loss,w).numpy()
        H=torch.autograd.functional.hessian(loss,w).numpy()
        np.testing.assert_allclose(g,jac(f,truth),atol=1e-6)
        np.testing.assert_allclose(H,hessian(f,truth),atol=1e-4)
        print(kind, 'PASS')


if __name__=='__main__':
    run()
