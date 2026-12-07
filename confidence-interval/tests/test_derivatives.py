import numpy as np
import torch
from src.logistic_regression import derivatives

def test_autograd():
    X=np.array([[1.,2.],[1.,-1.],[1.,.5]])
    y=np.array([1.,0.,1.])
    b=np.array([.2,-.4])
    xt,yt,bt=map(torch.tensor,(X,y,b))
    def loss(w):
        return torch.nn.functional.binary_cross_entropy_with_logits(xt@w,yt,reduction="sum")
    g=torch.autograd.functional.jacobian(loss,bt)
    H=torch.autograd.functional.hessian(loss,bt)
    _,gn,Hn=derivatives(X,y,b)
    np.testing.assert_allclose(g.numpy(),gn,atol=1e-10)
    np.testing.assert_allclose(H.numpy(),Hn,atol=1e-10)
