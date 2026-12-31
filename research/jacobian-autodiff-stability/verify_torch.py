"""Independent PyTorch AD on the same arrays; no analytic derivative inside f."""
from pathlib import Path
import json
import numpy as np
import torch
from torch.func import jacrev, jacfwd, jvp as tjvp, vjp as tvjp
from study import configuration, forward, explicit, jvp, vjp, rel, SEEDS, WIDTHS, DEPTHS, OUT

torch.set_num_threads(1)
DT = torch.float64

def tensor(a):
    return torch.tensor(a,dtype=DT)

def main():
    errors = []
    for seed in SEEDS:
        for width in WIDTHS:
            for depth in DEPTHS:
                x,v,q,ws = configuration(seed,width,depth)
                tw = tensor(ws)
                for skip in (0,1):
                    for scaled in (0,1):
                        c = depth**(-.5) if scaled else 1.
                        def f(h):
                            for w in tw:
                                h = skip*h+c*torch.tanh(w@h)
                            return h
                        xx,vv,qq = map(tensor,(x,v,q))
                        _,cache = forward(x,ws,skip,c)
                        j = explicit(cache,skip,c)
                        rev = jacrev(f)(xx)
                        fw = jacfwd(f)(xx)
                        _, a = tjvp(f,(xx,),(vv,))
                        _, pull = tvjp(f,xx)
                        b, = pull(qq)
                        g = torch.func.grad(lambda h: qq@f(h))(xx)
                        errors.append(dict(jacrev=rel(rev.numpy(),j),jacfwd=rel(fw.numpy(),j),
                            jvp=rel(a.numpy(),jvp(cache,v,skip,c)),
                            vjp=rel(b.numpy(),vjp(cache,q,skip,c)),
                            loss_grad=rel(g.numpy(),vjp(cache,q,skip,c))))
    # Softmax and parameter gradient verification.
    z = tensor([0.,0.,0.])
    s = z.softmax(0)
    expected = torch.diag(s)-torch.outer(s,s)
    softmax_error = float((jacrev(lambda x:x.softmax(0))(z)-expected).abs().max())
    w=tensor([[1.,2.],[-1.,1.]])
    x=tensor([1.,2.]); y=tensor([4.,0.])
    r=w@x-y
    gw=torch.func.grad(lambda u: .5*((u@x-y)**2).sum())(w)
    parameter_error = float((gw-torch.outer(r,x)).abs().max())
    # Squared residual linear loss Hessian = A^T A, independent HVP.
    a=tensor([[1.,2.],[3.,4.],[0.,1.]])
    h=tensor([1.,-1.]); v=tensor([2.,1.])
    _, hv = tjvp(torch.func.grad(lambda u:.5*((a@u)**2).sum()),(h,),(v,))
    hvp_error=float((hv-a.T@(a@v)).abs().max())
    # Contrast native AD for rounded saturated forward values; not a failing check.
    saturation=[]
    for dtype in (torch.float32,torch.float64):
        for val in (20.,40.,80.):
            z=torch.tensor(val,dtype=dtype,requires_grad=True)
            for name, f in (("sigmoid",torch.sigmoid),("tanh",torch.tanh)):
                g,=torch.autograd.grad(f(z),z)
                saturation.append(dict(dtype=str(dtype),z=val,activation=name,gradient=float(g)))
    summary=dict(torch=torch.__version__,device="cpu",dtype="float64",configurations=len(errors),
                 max_relative_errors={k:max(r[k] for r in errors) for k in errors[0]},
                 softmax_absolute_error=softmax_error,parameter_absolute_error=parameter_error,
                 hvp_absolute_error=hvp_error,native_saturation=saturation)
    (OUT/"torch_verification.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2))
    assert max(summary["max_relative_errors"].values()) < 1e-8
    assert max(softmax_error,parameter_error,hvp_error)<1e-12

if __name__=="__main__":
    main()
