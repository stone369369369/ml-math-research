"""Independent autograd, built-in gradcheck, and MLP error-injection checks."""
import json
import torch
import numpy as np
from study import CASES, OUT, finite_gradient, errors, pass_check, ETA

def loss(name,q):
    if name=="cubic": return q[0]**3
    if name=="logistic_bce":
        return torch.nn.functional.binary_cross_entropy_with_logits(q, torch.ones_like(q), reduction="sum")
    x=q.new_tensor([1.,-2.])
    if name=="linear_regression": return .5*(x@q-1.)**2
    if name=="tanh_mlp":
        W=q[:4].reshape(2,2); b=q[4:6]; v=q[6:8]; c=q[8]
        return .5*(v@torch.tanh(W@x+b)+c-.3)**2
    raise ValueError(name)

def run():
    OUT.mkdir(exist_ok=True)
    results=[]
    for name,(f,g,q) in CASES.items():
        t=torch.tensor(q,dtype=torch.float64,requires_grad=True)
        value=loss(name,t)
        auto=torch.autograd.grad(value,t)[0].detach().numpy()
        manual=g(q); numeric=finite_gradient(f,q,ETA)
        gradcheck=bool(torch.autograd.gradcheck(lambda p:loss(name,p),(t,),eps=1e-6,atol=1e-8,rtol=1e-5))
        row={"case":name,"loss_abs_error":abs(float(value.detach())-float(f(q))),
             "manual_vs_autograd":errors(manual,auto)[0],"central_vs_autograd":errors(numeric,auto)[0],
             "manual_pass":pass_check(manual,auto),"central_pass":pass_check(numeric,auto),
             "torch_gradcheck":gradcheck}
        assert row["loss_abs_error"]<1e-12 and row["manual_vs_autograd"]<1e-12
        assert row["central_pass"] and gradcheck
        results.append(row)
    # At a ReLU kink, autograd picks zero, symmetric secant returns 1/2.
    t=torch.tensor(0.,dtype=torch.float64,requires_grad=True)
    relu_auto=float(torch.autograd.grad(torch.relu(t),t)[0])
    kink={"autograd":relu_auto,"central":.5,
          "gradcheck":bool(torch.autograd.gradcheck(torch.relu,(t,),raise_exception=False))}
    report={"torch":torch.__version__,"device":"cpu","dtype":"float64","checks":results,"relu_kink":kink}
    (OUT/"torch_verification.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    return report

if __name__=="__main__":run()
