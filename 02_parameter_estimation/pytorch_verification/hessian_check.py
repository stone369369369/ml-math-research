import torch
import torch.nn.functional as F

def check():
    x = torch.tensor([0.,1.,1.],dtype=torch.float64)
    for value in [-3.,0.,2.]:
        z = torch.tensor(value,dtype=x.dtype,requires_grad=True)
        loss = F.binary_cross_entropy_with_logits(z.expand_as(x),x)
        g, = torch.autograd.grad(loss,z,create_graph=True)
        h, = torch.autograd.grad(g,z)
        p = z.sigmoid()
        torch.testing.assert_close(h,p*(1-p))
    print("Hessian checks passed")

if __name__ == "__main__":
    check()
