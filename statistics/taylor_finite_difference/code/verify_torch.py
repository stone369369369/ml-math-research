"""
Section 8 of README — PyTorch autograd verification of every formula.
All tensors are float64. Each check prints PASS/FAIL against a stated tolerance.
Run:  python verify_torch.py
"""
import math
import numpy as np
import torch
import taylor_fd as T

torch.set_default_dtype(torch.float64)
results = []


def check(name, err, tol):
    ok = err <= tol
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name:62s} err = {err:.3e}  (tol {tol:.0e})")


def nth_derivative(f, x, n):
    """f^{(n)}(x) by repeated autograd with create_graph=True."""
    x = torch.tensor(float(x), requires_grad=True)
    y = f(x)
    out = [y.item()]
    for _ in range(n):
        (y,) = torch.autograd.grad(y, x, create_graph=True)
        out.append(y.item())
    return out


# ------------------------------------------------------------------ V1
print("V1  Taylor coefficients and finite-difference error constants")
d = nth_derivative(torch.exp, 0.0, 4)
check("e^x derivatives at 0 are all 1 (k=0..4)", max(abs(v - 1) for v in d), 1e-15)

g = lambda x: torch.sin(x) * torch.exp(x)
gn = lambda x: np.sin(x) * np.exp(x)
x0 = 0.7
f0, f1, f2, f3, f4 = nth_derivative(g, x0, 4)
u = T.U64
for h in [1e-2, 1e-3]:
    c_fwd = (T.forward_diff(gn, x0, h) - f1) / h          # -> f''/2    (Eq. 3.3)
    c_cen = (T.central_diff(gn, x0, h) - f1) / h ** 2     # -> f'''/6   (Eq. 3.5)
    c_sec = (T.second_diff(gn, x0, h) - f2) / h ** 2      # -> f''''/12 (Eq. 3.7)
    # tolerance = 10 x [ (next-order truncation term) + (rounding term) ], relative
    tol_f = 10 * (abs(f3) / 6 * h + 2 * u * abs(f0) / h ** 2) / abs(f2 / 2)
    tol_c = 10 * (h ** 2 + u * abs(f0) / h ** 3) / abs(f3 / 6)
    tol_s = 10 * (h ** 2 + 4 * u * abs(f0) / h ** 4) / abs(f4 / 12)
    check(f"h={h:.0e}: (D+ - f')/h      vs f''/2    (rel)", abs(c_fwd / (f2 / 2) - 1), tol_f)
    check(f"h={h:.0e}: (D0 - f')/h^2    vs f'''/6   (rel)", abs(c_cen / (f3 / 6) - 1), tol_c)
    check(f"h={h:.0e}: (D2 - f'')/h^2   vs f''''/12 (rel)", abs(c_sec / (f4 / 12) - 1), tol_s)

# ------------------------------------------------------------------ V2
print("\nV2  Logistic regression: gradient (Eq. 4.7) and Hessian (Eq. 4.8)")
rng = np.random.default_rng(0)
X = np.c_[rng.normal(size=(200, 4)), np.ones(200)]
y = (rng.random(200) < T.sigmoid(X @ np.array([1., -2., .5, 0., .3]))).astype(float)
th = rng.normal(size=5)
Xt, yt = torch.tensor(X), torch.tensor(y)


def tloss(t):
    z = Xt @ t
    return (torch.nn.functional.softplus(z) - yt * z).mean()


tt = torch.tensor(th, requires_grad=True)
L = tloss(tt)
(gt,) = torch.autograd.grad(L, tt)
Ht = torch.autograd.functional.hessian(tloss, torch.tensor(th))
check("loss: NumPy vs torch", abs(L.item() - T.logistic_loss(th, X, y)), 1e-14)
check("grad: NumPy analytic vs autograd (rel)", T.relative_error(T.logistic_grad(th, X, y), gt.numpy()), 1e-14)
check("Hessian: NumPy analytic vs autograd (rel)", T.relative_error(T.logistic_hess(th, X, y), Ht.numpy()), 1e-14)
check("grad: central difference vs autograd (rel)",
      T.relative_error(T.numerical_grad(lambda t: T.logistic_loss(t, X, y), th, 1e-5), gt.numpy()), 1e-8)

# ------------------------------------------------------------------ V3
print("\nV3  Two-layer MLP: manual backprop (Eq. 4.13) vs autograd, torch.gradcheck")
rng = np.random.default_rng(1)
Xm = rng.normal(size=(16, 4))
Ym = rng.integers(0, 3, 16)
for act in ["tanh", "relu"]:
    net = T.MLP(4, 8, 3, act)
    thm = net.init(np.random.default_rng(2))
    Xmt, Ymt = torch.tensor(Xm), torch.tensor(Ym)

    def tl(t, net=net):
        W1, b1, W2, b2 = [p for p in torch.split(t, net.sizes)]
        W1, W2 = W1.reshape(net.shapes[0]), W2.reshape(net.shapes[2])
        a = Xmt @ W1 + b1
        h1 = torch.tanh(a) if net.act == "tanh" else torch.relu(a)
        return torch.nn.functional.cross_entropy(h1 @ W2 + b2, Ymt)

    tt = torch.tensor(thm, requires_grad=True)
    L = tl(tt)
    (gt,) = torch.autograd.grad(L, tt)
    check(f"[{act}] loss: NumPy vs torch", abs(L.item() - net.loss(thm, Xm, Ym)), 1e-14)
    check(f"[{act}] grad: manual backprop vs autograd (rel)",
          T.relative_error(net.grad(thm, Xm, Ym), gt.numpy()), 1e-14)
    ok = torch.autograd.gradcheck(tl, (torch.tensor(thm, requires_grad=True),), eps=1e-6, atol=1e-7, rtol=1e-5)
    check(f"[{act}] torch.autograd.gradcheck (eps=1e-6) returns True", 0.0 if ok else 1.0, 0.0)

# ------------------------------------------------------------------ V4
print("\nV4  Rosenbrock: gradient, Hessian, and the remainder identity (Eq. 5.10)")
x = np.array([-1.2, 1.0])


def trosen(v):
    return (1 - v[0]) ** 2 + 100 * (v[1] - v[0] ** 2) ** 2


xt = torch.tensor(x, requires_grad=True)
(gt,) = torch.autograd.grad(trosen(xt), xt)
Hx = torch.autograd.functional.hessian(trosen, torch.tensor(x)).numpy()
check("grad: NumPy analytic vs autograd (rel)", T.relative_error(T.rosenbrock_grad(x), gt.numpy()), 1e-15)
check("Hessian: NumPy analytic vs autograd (rel)", T.relative_error(T.rosenbrock_hess(x), Hx), 1e-15)

# f(x+p) - m2(p) = int_0^1 (1-t) p^T [H(x+tp) - H(x)] p dt   (exact identity)
nodes, weights = np.polynomial.legendre.leggauss(20)
tq, wq = 0.5 * (nodes + 1), 0.5 * weights
for scale in [1e-2, 1e-1, 0.5]:
    p = scale * np.array([0.6, -0.8])
    lhs = T.rosenbrock(x + p) - T.quadratic_model(T.rosenbrock(x), T.rosenbrock_grad(x), Hx, p)
    integrand = [(1 - t) * p @ (torch.autograd.functional.hessian(trosen, torch.tensor(x + t * p)).numpy() - Hx) @ p
                 for t in tq]
    rhs = float(np.dot(wq, integrand))
    # lhs subtracts O(|f|) numbers -> cancellation error ~ u|f|/|lhs| (Sec. 3.3)
    tol = 100 * T.U64 * abs(T.rosenbrock(x)) / abs(lhs)
    check(f"||p||={scale}: f(x+p)-m2(p) == integral remainder (rel)", abs(lhs - rhs) / abs(lhs), tol)

# ------------------------------------------------------------------ V5
print("\nV5  Single tanh neuron (Eq. 4.11)")
w = torch.tensor(0.5, requires_grad=True)
L = 0.5 * (torch.tanh(w * 1.0) - 1.0) ** 2
(gw,) = torch.autograd.grad(L, w)
check("dL/dw analytic vs autograd", abs(gw.item() - T.single_neuron_grad(0.5)), 1e-15)

print(f"\n{sum(results)}/{len(results)} checks passed")
