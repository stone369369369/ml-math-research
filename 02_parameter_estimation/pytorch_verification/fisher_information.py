import torch

def check():
    for value in [.1,.5,.7,.9]:
        p = torch.tensor(value,dtype=torch.float64,requires_grad=True)
        log_probs = torch.stack([torch.log1p(-p),torch.log(p)])
        scores = torch.stack([torch.autograd.grad(l,p,retain_graph=True)[0] for l in log_probs])
        weights = torch.stack([1-p,p])
        fisher = (weights*scores**2).sum()
        torch.testing.assert_close(fisher,1/(p*(1-p)))
    print("Fisher information checks passed")

if __name__ == "__main__":
    check()
