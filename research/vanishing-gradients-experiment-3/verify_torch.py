"""Independent CPU autograd check. Saves exact executed metrics."""
import json
import numpy as np
import torch
from experiment import (
    scalar_chain, SCALAR_CASES, DEPTHS, CONDITIONS, probe_inputs,
    activate, mlp_forward, mlp_backward, make_dataset, bce, RESULTS,
)

torch.set_num_threads(1)
DTYPE = torch.float64

def activation(z, kind):
    return {"sigmoid":torch.sigmoid, "tanh":torch.tanh, "relu":torch.relu}[kind](z)

def tensor(x, grad=False):
    return torch.tensor(x, dtype=DTYPE, requires_grad=grad)

def relative_error(a, b):
    a, b = np.asarray(a), np.asarray(b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    den = max(na, nb)
    return float(np.linalg.norm(a-b)/den) if den else 0.

def check_scalar():
    errors = []
    for name, (kind, weight, logit) in SCALAR_CASES.items():
        for depth in DEPTHS:
            h0, biases, expected = scalar_chain(depth,kind,weight,logit)
            h = x = tensor(h0, True)
            for b in biases:
                h = activation(weight*h + tensor(b),kind)
            gradient, = torch.autograd.grad(h,x)
            err = relative_error(float(gradient),expected)
            assert err < 1e-10, (name, depth, float(gradient), expected, err)
            errors.append(err)
    return errors

def check_probe():
    errors = []
    for kind, init, gain in CONDITIONS:
        for depth in (1, 5, 20, 50):
            for seed in (0, 1, 2):
                x, q, base = probe_inputs(seed)
                weights = [gain*w for w in base[:depth]]
                hs, zs = mlp_forward(x,weights,kind)
                expected, grads = mlp_backward(hs,zs,weights,kind,q)
                h = xt = tensor(x,True)
                wt = [tensor(w,True) for w in weights]
                for w in wt:
                    h = activation(h@w,kind)
                received = torch.autograd.grad((h*tensor(q)).sum(),[xt,*wt])
                err = max(relative_error(a.detach().numpy(),b) for a,b in zip(received,[expected,*grads]))
                assert err < 1e-8, (kind,init,depth,seed,err)
                errors.append(err)
    return errors

def check_bce():
    errors, loss_errors = [], []
    for depth in (5, 20):
        for kind, gain in (("sigmoid",1.),("tanh",1.),("relu",np.sqrt(2.))):
            for seed in (0,1):
                x,y,_,_ = make_dataset(seed)
                rng = np.random.default_rng(seed+2000)
                width = x.shape[1]
                weights = [gain*rng.normal(size=(width,width))/np.sqrt(width) for _ in range(depth)]
                out = np.random.default_rng(seed+3000).normal(size=(width,1))/np.sqrt(width)
                b = np.zeros((1,1))
                hs,zs = mlp_forward(x,weights,kind)
                logits = hs[-1]@out+b
                delta = (activate(logits,"sigmoid")-y)/len(y)
                gx, gw = mlp_backward(hs,zs,weights,kind,delta@out.T)
                gout, gb = hs[-1].T@delta, delta.sum(axis=0,keepdims=True)
                h = xt = tensor(x,True)
                wt = [tensor(w,True) for w in weights]
                ot, bt = tensor(out,True), tensor(b,True)
                for w in wt:
                    h = activation(h@w,kind)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(h@ot+bt,tensor(y))
                received = torch.autograd.grad(loss,[xt,*wt,ot,bt])
                err = max(relative_error(a.detach().numpy(),e) for a,e in zip(received,[gx,*gw,gout,gb]))
                le = abs(float(loss.detach())-bce(logits,y))
                assert err < 1e-8 and le < 1e-12, (depth,kind,seed,err,le)
                errors.append(err)
                loss_errors.append(le)
    return errors, loss_errors

def main():
    scalar = check_scalar()
    probe = check_probe()
    bce_errors, loss_errors = check_bce()
    result = dict(torch=torch.__version__, dtype="float64", device="cpu",
        scalar_checks=len(scalar), scalar_max_relative_error=max(scalar),
        probe_checks=len(probe), probe_max_relative_error=max(probe),
        bce_checks=len(bce_errors), bce_gradient_max_relative_error=max(bce_errors),
        bce_loss_max_absolute_error=max(loss_errors), status="PASS")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS/"torch_verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__ == "__main__":
    main()
