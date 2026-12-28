"""Independent float64 autograd checks and explicit tail diagnostics."""
import json
import numpy as np
import torch
import torch.nn.functional as F
from study import methods, RESULTS, logistic_hessian

torch.set_num_threads(1)
zvals = [-1000.,-750.,-100.,-50.,-20.,-4.,0.,4.,20.,50.,100.,750.,1000.]
records=[]
for label in (0.,1.):
    for name in ("fused_bce", "signed_logaddexp", "signed_softplus"):
        z=torch.tensor(zvals,dtype=torch.float64,requires_grad=True)
        y=torch.full_like(z,label)
        if name=="fused_bce":
            loss=F.binary_cross_entropy_with_logits(z,y,reduction="none")
        elif name=="signed_logaddexp":
            loss=torch.logaddexp(torch.zeros_like(z),(1-2*y)*z)
        else:
            loss=F.softplus((1-2*y)*z)
        g=torch.autograd.grad(loss.sum(),z,create_graph=True)[0]
        h=torch.autograd.grad(g.sum(),z)[0]
        actual=[a.detach().numpy() for a in (loss,g,h)]
        d=methods(np.array(zvals),np.full(len(zvals),label))
        expected=[d["loss"]["signed_logaddexp"],d["gradient"]["signed_sigmoid"],d["curvature"]["exp_tail"]]
        # Strict check on moderate, non-saturated region. Extreme tails are diagnostics,
        # not declared equivalent merely because they pass a large absolute tolerance.
        mask=np.abs(zvals)<=4
        for act,exp in zip(actual,expected):
            np.testing.assert_allclose(act[mask],exp[mask],atol=1e-14,rtol=1e-13)
        for i,zz in enumerate(zvals):
            row=dict(method=name,z=zz,y=label)
            for q,act,exp in zip(("loss","gradient","curvature"),actual,expected):
                av,ev=float(act[i]),float(exp[i])
                row[q]=av if np.isfinite(av) else str(av)
                row["numpy_"+q]=ev
                row[q+"_lost_tail"]=(av==0 and ev!=0)
                row[q+"_relative_error"]=abs(av-ev)/abs(ev) if np.isfinite(av) and ev!=0 else None
            records.append(row)
# Matrix-valued curvature for the two-parameter logistic example.
d=logistic_hessian()
X=torch.tensor(d["X"],dtype=torch.float64)
y=torch.tensor(d["y"],dtype=torch.float64)
v=torch.tensor(d["v"],dtype=torch.float64)
matrix=[]
for name in ("fused_bce","signed_softplus"):
    w=torch.tensor(d["w"],dtype=torch.float64,requires_grad=True)
    logits=X@w
    L=(F.binary_cross_entropy_with_logits(logits,y) if name=="fused_bce" else F.softplus((1-2*y)*logits).mean())
    g=torch.autograd.grad(L,w,create_graph=True)[0]
    H=torch.stack([torch.autograd.grad(gi,w,retain_graph=True)[0] for gi in g])
    Hv=torch.autograd.grad(g@v,w)[0]
    if name=="signed_softplus":
        # Strict relative tolerance: values near 1e-22 are not considered zero.
        np.testing.assert_allclose(H.detach().numpy(),d["comparison"]["exp_tail"]["hessian"],atol=0,rtol=1e-13)
        np.testing.assert_allclose(Hv.detach().numpy(),d["comparison"]["exp_tail"]["hvp"],atol=0,rtol=1e-13)
    matrix.append(dict(method=name,hessian=H.detach().tolist(),hvp=Hv.detach().tolist()))
out=dict(torch_version=torch.__version__,device="cpu",dtype="float64",
         status="moderate-point assertions and signed-softplus HVP assertions passed",
         records=records,logistic_hessian=matrix)
RESULTS.mkdir(exist_ok=True)
(RESULTS/"torch_verification.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
print(out["status"])
for name in ("fused_bce","signed_logaddexp","signed_softplus"):
    rows=[r for r in records if r["method"]==name]
    print(name,"nonfinite",sum(isinstance(r[q],str) for r in rows for q in ("loss","gradient","curvature")),
          "lost tails", {q:sum(r[q+"_lost_tail"] for r in rows) for q in ("loss","gradient","curvature")})
print("PyTorch version:",torch.__version__)
