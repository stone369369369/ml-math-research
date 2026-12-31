"""Independent native Softmax/CE automatic differentiation; no analytic graph."""
import csv
import json
import platform

import numpy as np
import torch
import torch.nn.functional as F

from study import OUT, SEEDS, ANCHORS, symmetric_prob, softmax, jacobian, jvp, theory

TOL = 1e-12


def cases():
    for a in ANCHORS:
        yield f"k3-a{a}", np.log(symmetric_prob(a))
    for k in [5, 10, 32]:
        for a in [1/k, 0.5, 0.9, 0.99, 0.99999999]:
            yield f"k{k}-a{a}", np.log(symmetric_prob(a, k))
    for t in [0.01, 0.25, 0.5, 0.75, 0.99]:
        yield f"asymmetric-t{t}", np.log([0.75, 0.25*t, 0.25*(1-t)])
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for k in [3, 10, 32]:
            raw = rng.normal(size=k)
            for scale in [0.1, 1., 5.]:
                yield f"seed{seed}-k{k}-scale{scale}", scale*raw


def verify(name, z):
    x = torch.tensor(z, dtype=torch.float64)
    s = softmax(z)
    j = jacobian(s)
    f = lambda x: torch.softmax(x, dim=0)
    actual = torch.func.jacrev(f)(x)
    eig = torch.linalg.eigvalsh(actual)
    # Two different target labels: dominant and least likely.
    target_indices = [int(np.argmax(s)), int(np.argmin(s))]
    v = np.linspace(-1, 1, s.size)
    tv = torch.tensor(v, dtype=torch.float64)
    ce_errors, hvp_errors, gradient_errors = [], [], []
    for target_idx in target_indices:
        target = torch.tensor([target_idx])
        loss = lambda u: F.cross_entropy(u.unsqueeze(0), target)
        ce_h = torch.func.hessian(loss)(x)
        grad = torch.func.grad(loss)
        _, hvp = torch.func.jvp(grad, (x,), (tv,))
        y = np.eye(s.size)[target_idx]
        ce_errors.append(float(np.max(np.abs(ce_h.numpy()-j))))
        hvp_errors.append(float(np.max(np.abs(hvp.numpy()-jvp(s,v)))))
        gradient_errors.append(float(np.max(np.abs(grad(x).numpy()-(s-y)))))
    _, tangent = torch.func.jvp(f, (x,), (tv,))
    row = dict(case=name, k=s.size,
               jacobian_error=float(np.max(np.abs(actual.numpy()-j))),
               eigen_error=float(np.max(np.abs(eig.numpy()-np.linalg.eigvalsh(j)))),
               softmax_jvp_error=float(np.max(np.abs(tangent.numpy()-jvp(s,v)))),
               ce_hessian_error=max(ce_errors), ce_hvp_error=max(hvp_errors),
               ce_gradient_error=max(gradient_errors))
    assert all(row[key] < TOL for key in row if key.endswith("_error")), row
    return row


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    rows = [verify(name,z) for name,z in cases()]
    with (OUT/"torch_checks.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(python=platform.python_version(), torch=torch.__version__,
                   numpy=np.__version__, dtype="float64", device="cpu", cases=len(rows),
                   ce_target_evaluations=2*len(rows), tolerance=TOL,
                   max_errors={key:max(r[key] for r in rows) for key in rows[0]
                               if key.endswith("_error")}, passed=True)
    (OUT/"torch_verification.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
