"""
Section 6 of README — every number in the worked examples is printed here.
Run:  python worked_examples.py
"""
import math
import numpy as np
import taylor_fd as T

np.set_printoptions(precision=10, suppress=False)


def line(t=""):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


# ---------------------------------------------------------------- 6.1.1
line("6.1.1  Taylor polynomials of e^x at x=0, h=0.5")
h = 0.5
true = math.exp(h)
M = math.exp(h)  # max of all derivatives of e^t on [0, 0.5]
print(f"e^0.5 (true)             = {true:.12f}")
for n in range(4):
    Tn = T.taylor_poly([1.0] * (n + 1), h)
    err = true - Tn
    bd = T.lagrange_bound(M, h, n)
    print(f"T_{n} = {Tn:.12f}   error = {err:.3e}   Lagrange bound = {bd:.3e}")

# ---------------------------------------------------------------- 6.1.2
line("6.1.2  Finite differences of e^x at x=0 (f'=f''=f'''=1)")
for h in [0.1, 0.01]:
    Df = T.forward_diff(np.exp, 0.0, h)
    Dc = T.central_diff(np.exp, 0.0, h)
    D2 = T.second_diff(np.exp, 0.0, h)
    print(f"h={h}")
    print(f"  forward  = {Df:.12f}  err = {Df-1:.6e}  leading h/2      = {h/2:.6e}")
    print(f"  central  = {Dc:.12f}  err = {Dc-1:.6e}  leading h^2/6    = {h*h/6:.6e}")
    print(f"  2nd diff = {D2:.12f}  err = {D2-1:.6e}  leading h^2/12   = {h*h/12:.6e}")

# ---------------------------------------------------------------- 6.1.3
line("6.1.3  Optimal step for e^x at x=1 (|f| = M2 = M3 = e)")
e = math.e
for name, u in [("float64", T.U64), ("float32", T.U32)]:
    hf, Ef = T.optimal_h_forward(e, e, u)
    hc, Ec = T.optimal_h_central(e, e, u)
    print(f"{name}: u={u:.3e}  forward h*={hf:.3e} E*={Ef:.3e} | "
          f"central h*={hc:.3e} E*={Ec:.3e}")

# ---------------------------------------------------------------- 6.2
line("6.2.1  Logistic regression, one sample x=(1,2), y=1, theta=(0.5,0.25)")
X = np.array([[1.0, 2.0]])
y = np.array([1.0])
th = np.array([0.5, 0.25])
z = (X @ th)[0]
s = T.sigmoid(z)
print(f"z = {z}, sigma(z) = {s:.12f}")
print(f"L = log(1+e^z) - y z = {T.logistic_loss(th, X, y):.12f}")
g = T.logistic_grad(th, X, y)
print(f"analytic grad = {g}")
for hh in [1e-2, 1e-4, 1e-6]:
    gn = T.numerical_grad(lambda t: T.logistic_loss(t, X, y), th, hh)
    print(f"h={hh:.0e}: numeric grad = {gn}, rel err = {T.relative_error(g, gn):.3e}")
# the first component by hand
hh = 1e-4
Lp = T.logistic_loss(th + np.array([hh, 0]), X, y)
Lm = T.logistic_loss(th - np.array([hh, 0]), X, y)
print(f"L(theta+h e1) = {Lp:.15f}\nL(theta-h e1) = {Lm:.15f}\n"
      f"difference/(2h) = {(Lp-Lm)/(2*hh):.12f}")
H = T.logistic_hess(th, X, y)
print(f"sigma(1-sigma) = {s*(1-s):.12f}\nHessian =\n{H}")
L3 = s * (1 - s) * (1 - 2 * s)
print(f"L'''(z) = sigma(1-sigma)(1-2sigma) = {L3:.12f}")
print(f"predicted central error in component 1: x1^3 L''' h^2/6 = {1*L3*hh**2/6:.3e}")
print(f"actual: {(Lp-Lm)/(2*hh) - g[0]:.3e}")

line("6.2.2  Local models along p = -0.5 g")
p = -0.5 * g
f0 = T.logistic_loss(th, X, y)
fp = T.logistic_loss(th + p, X, y)
m1 = T.linear_model(f0, g, p)
m2 = T.quadratic_model(f0, g, H, p)
print(f"p = {p}, ||p|| = {np.linalg.norm(p):.6f}")
print(f"f(x+p) = {fp:.12f}\nm1(p)  = {m1:.12f}  err = {fp-m1:.3e}\n"
      f"m2(p)  = {m2:.12f}  err = {fp-m2:.3e}")
r, ared, pred = T.rho_ratio(lambda t: T.logistic_loss(t, X, y), th, p, f0, g, H)
print(f"ared = {ared:.6e}, pred = {pred:.6e}, rho = {r:.6f}")

line("6.2.3  Logistic regression gradient + Hessian check, n=200, d=5")
rng = np.random.default_rng(0)
Xd = np.c_[rng.normal(size=(200, 4)), np.ones(200)]
yd = (rng.random(200) < T.sigmoid(Xd @ np.array([1., -2., .5, 0., .3]))).astype(float)
thd = rng.normal(size=5)
gc = T.gradient_check(lambda t: T.logistic_loss(t, Xd, yd),
                      lambda t: T.logistic_grad(t, Xd, yd), thd, 1e-5)
print(f"grad rel err = {gc['rel_err']:.3e}, max abs err = {gc['max_abs_err']:.3e}")
Hn = T.numerical_hessian(lambda t: T.logistic_grad(t, Xd, yd), thd, 1e-5)
print(f"Hessian rel err = {T.relative_error(T.logistic_hess(thd, Xd, yd), Hn):.3e}")

# ---------------------------------------------------------------- 6.3
line("6.3.1  Single tanh neuron: L(w)=1/2(tanh(wx)-t)^2, x=1, t=1, w=0.5")
w = 0.5
yv = np.tanh(w)
print(f"y = tanh(0.5) = {yv:.12f}\ny - t = {yv-1:.12f}\n1 - y^2 = {1-yv**2:.12f}")
print(f"L = {T.single_neuron_loss(w):.12f}")
ga = T.single_neuron_grad(w)
print(f"analytic dL/dw = {ga:.12f}")
for hh in [1e-1, 1e-3, 1e-5]:
    Lp, Lm = T.single_neuron_loss(w + hh), T.single_neuron_loss(w - hh)
    gn = (Lp - Lm) / (2 * hh)
    print(f"h={hh:.0e}: L(w+h)={Lp:.12f} L(w-h)={Lm:.12f} D0={gn:.12f} "
          f"abs err={abs(gn-ga):.3e}")

line("6.3.2  Two-layer MLP gradient check (d=4, H=8, K=3, n=16)")
rng = np.random.default_rng(1)
Xm = rng.normal(size=(16, 4))
Ym = rng.integers(0, 3, 16)
for act in ["tanh", "relu"]:
    net = T.MLP(4, 8, 3, act)
    thm = net.init(np.random.default_rng(2))
    gc = T.gradient_check(lambda t: net.loss(t, Xm, Ym),
                          lambda t: net.grad(t, Xm, Ym), thm, 1e-5)
    names = ["W1", "b1", "W2", "b2"]
    parts_a = net.unpack(gc["g_analytic"])
    parts_n = net.unpack(gc["g_numeric"])
    print(f"[{act}] P={net.n_params}  loss={net.loss(thm, Xm, Ym):.6f}  "
          f"total rel err={gc['rel_err']:.3e}  min|pre-act|={net.kink_distance(thm, Xm):.3e}")
    for nm, a, n_ in zip(names, parts_a, parts_n):
        print(f"    {nm:3s} rel err = {T.relative_error(a, n_):.3e}")
