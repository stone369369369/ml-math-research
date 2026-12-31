"""Independent CPU float64 autograd checks, not analytic derivative reuse."""
import json
import torch
import numpy as np
from study import cases, analytic, sweep, OUT

def native(case, x):
    if case.family == "quadratic":
        a, b = x.unbind()
        return torch.stack((a.square()+b, a*b))
    if case.family == "affine":
        return x.new_tensor([[2.,-1.],[1.,3.]]) @ x + 1
    if case.family == "sigmoid":
        return torch.sigmoid(x)
    if case.family == "cubic":
        return x.pow(3)
    if case.family == "relu":
        return torch.relu(x)
    for w in case.weights:
        x = torch.tanh(x.new_tensor(w) @ x)
    return x

def main():
    rows = []
    for case in cases():
        x = torch.tensor(case.x, dtype=torch.float64)
        v = torch.tensor(case.v, dtype=torch.float64)
        f = lambda t: native(case, t)
        j = torch.func.jacrev(f)(x)
        jf = torch.func.jacfwd(f)(x)
        f0, jv = torch.func.jvp(f, (x,), (v,))
        _, d2 = torch.func.jvp(lambda t: torch.func.jvp(f, (t,), (v,))[1], (x,), (v,))
        a,b = analytic(case, case.x, case.v)
        row = {"case": case.name,
               "classical_derivative": case.family != "relu",
               "jacrev_max_abs": float(np.max(np.abs(j.numpy()-a))),
               "jacfwd_max_abs": float(np.max(np.abs(jf.numpy()-a))),
               "jvp_max_abs": float(np.max(np.abs(jv.numpy()-a@case.v))),
               "d2_max_abs": float(np.max(np.abs(d2.numpy()-b))) if case.family!="relu" else None}
        # Compare raw errors, not relative differences when near exact zero.
        np_rows = sweep(case, np.float64)
        row["remainder_max_abs_difference"] = max(
            abs(float(torch.linalg.vector_norm(f(x+r["epsilon"]*v)-f0-r["epsilon"]*jv))-r["e1"]) for r in np_rows
        )
        for key,val in row.items():
            if key.endswith(("_abs","_difference")) and val is not None:
                assert val < 1e-12, (case.name,key,val)
        rows.append(row)
    summary = {"torch": torch.__version__, "device": "cpu", "dtype": "float64",
               "cases": len(rows), "smooth_cases": sum(r["classical_derivative"] for r in rows),
               "max_errors_smooth": {k:max(r[k] for r in rows if r["classical_derivative"])
                    for k in ("jacrev_max_abs","jacfwd_max_abs","jvp_max_abs","d2_max_abs","remainder_max_abs_difference")},
               "note": "ReLU at zero only verifies the selected AD convention, not differentiability.",
               "rows": rows}
    OUT.mkdir(exist_ok=True)
    (OUT/"torch_verification.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k!="rows"}, indent=2))

if __name__ == "__main__":
    main()
