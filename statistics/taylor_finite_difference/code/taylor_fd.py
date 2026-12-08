"""
Lecture 6 — Taylor Expansion, Finite Differences, Local Approximation Error
NumPy reference implementation.

Every function is tagged with the equation number it implements in README.md,
so that the mathematics and the code can be read side by side.
All computations are done in float64 unless a dtype is passed explicitly.
"""
from __future__ import annotations

import math
import numpy as np

# Unit roundoff u = 2^-53 for IEEE double precision            (Eq. 1.15)
U64 = np.finfo(np.float64).eps / 2
U32 = np.finfo(np.float32).eps / 2


# =====================================================================
# 1. One-dimensional Taylor polynomials and finite differences
# =====================================================================
def taylor_poly(derivs, h):
    """T_n(h) = sum_{k=0}^n f^{(k)}(x) h^k / k!                  (Eq. 1.1)"""
    return sum(d * h ** k / math.factorial(k) for k, d in enumerate(derivs))


def lagrange_bound(M_next, h, n):
    """|R_n(h)| <= M_{n+1} |h|^{n+1} / (n+1)!                     (Eq. 1.2)"""
    return M_next * abs(h) ** (n + 1) / math.factorial(n + 1)


def forward_diff(f, x, h):
    """D_h^+ f(x) = (f(x+h) - f(x)) / h                            (Eq. 1.4)"""
    return (f(x + h) - f(x)) / h


def central_diff(f, x, h):
    """D_h^0 f(x) = (f(x+h) - f(x-h)) / (2h)                       (Eq. 1.5)"""
    return (f(x + h) - f(x - h)) / (2 * h)


def second_diff(f, x, h):
    """D_h^2 f(x) = (f(x+h) - 2 f(x) + f(x-h)) / h^2               (Eq. 1.6)"""
    return (f(x + h) - 2 * f(x) + f(x - h)) / h ** 2


def total_error_forward(h, M2, fx, u=U64):
    """E^+(h) <= M2 h / 2 + 2 u |f| / h                            (Eq. 3.9)"""
    return M2 * h / 2 + 2 * u * abs(fx) / h


def total_error_central(h, M3, fx, u=U64):
    """E^0(h) <= M3 h^2 / 6 + u |f| / h                            (Eq. 3.12)"""
    return M3 * h ** 2 / 6 + u * abs(fx) / h


def optimal_h_forward(M2, fx, u=U64):
    """h* = 2 sqrt(u |f| / M2),  E* = 2 sqrt(u |f| M2)             (Eq. 3.10)"""
    h = 2 * math.sqrt(u * abs(fx) / M2)
    return h, 2 * math.sqrt(u * abs(fx) * M2)


def optimal_h_central(M3, fx, u=U64):
    """h* = (3 u |f| / M3)^{1/3},  E* = (M3/2) h*^2                (Eq. 3.13)"""
    h = (3 * u * abs(fx) / M3) ** (1 / 3)
    return h, M3 * h ** 2 / 2


# =====================================================================
# 2. Multivariate finite differences and gradient checking
# =====================================================================
def numerical_grad(f, x, h=1e-5, method="central"):
    """[g_num]_i = (f(x + h e_i) - f(x - h e_i)) / (2h)            (Eq. 1.8)
    Cost: 2d evaluations of f (central) or d+1 (forward)."""
    x = np.array(x, dtype=np.float64, copy=True)
    g = np.zeros_like(x)
    f0 = f(x) if method == "forward" else None
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + h
        fp = f(x)
        if method == "central":
            x[i] = old - h
            fm = f(x)
            g[i] = (fp - fm) / (2 * h)
        else:
            g[i] = (fp - f0) / h
        x[i] = old
    return g


def numerical_hessian(grad_fn, x, h=1e-5):
    """H_{:,i} ~ (g(x + h e_i) - g(x - h e_i)) / (2h), then symmetrise  (Eq. 1.9)"""
    x = np.array(x, dtype=np.float64, copy=True)
    d = x.size
    H = np.zeros((d, d))
    for i in range(d):
        old = x[i]
        x[i] = old + h
        gp = grad_fn(x)
        x[i] = old - h
        gm = grad_fn(x)
        x[i] = old
        H[:, i] = (gp - gm) / (2 * h)
    return 0.5 * (H + H.T)


def relative_error(a, b, tiny=1e-300):
    """r = ||a - b|| / max(||a|| + ||b||, tiny)                    (Eq. 1.10)"""
    a, b = np.ravel(a), np.ravel(b)
    return np.linalg.norm(a - b) / max(np.linalg.norm(a) + np.linalg.norm(b), tiny)


def gradient_check(f, grad_fn, x, h=1e-5):
    g_a = grad_fn(x)
    g_n = numerical_grad(f, x, h)
    return {
        "rel_err": relative_error(g_a, g_n),
        "max_abs_err": float(np.max(np.abs(g_a - g_n))),
        "g_analytic": g_a,
        "g_numeric": g_n,
    }


# =====================================================================
# 3. Local models, prediction error and trust regions
# =====================================================================
def linear_model(f0, g, p):
    """m_1(p) = f(x) + g^T p                                       (Eq. 1.11)"""
    return f0 + g @ p


def quadratic_model(f0, g, B, p):
    """m_2(p) = f(x) + g^T p + 1/2 p^T B p                         (Eq. 1.12)"""
    return f0 + g @ p + 0.5 * p @ B @ p


def rho_ratio(f, x, p, f0, g, B):
    """rho = (f(x) - f(x+p)) / (m(0) - m(p))                       (Eq. 1.14)"""
    ared = f0 - f(x + p)
    pred = -(g @ p + 0.5 * p @ B @ p)
    return ared / pred, ared, pred


def cauchy_point(g, B, Delta):
    """p_C = -tau * Delta * g / ||g||                               (Eq. 3.20)
    tau = 1 if g^T B g <= 0, else min(||g||^3 / (Delta g^T B g), 1)."""
    gn = np.linalg.norm(g)
    gBg = g @ B @ g
    tau = 1.0 if gBg <= 0 else min(gn ** 3 / (Delta * gBg), 1.0)
    return -tau * Delta * g / gn


def tr_subproblem_exact(g, B, Delta, tol=1e-12, maxit=200):
    """Solve min m(p) s.t. ||p|| <= Delta via eigen-decomposition (Eq. 1.13).
    Find lambda >= max(0, -lambda_min) with (B + lambda I) p = -g and
    lambda (Delta - ||p||) = 0. Bisection on lambda; the 'hard case' is
    handled only approximately (adequate for the low-dimensional demos)."""
    lam_all, Q = np.linalg.eigh(B)
    gt = Q.T @ g

    def p_of(lam):
        return -Q @ (gt / (lam_all + lam))

    lam_min = lam_all[0]
    if lam_min > 0:
        p = p_of(0.0)
        if np.linalg.norm(p) <= Delta:
            return p
    lo = max(0.0, -lam_min) + 1e-14
    hi = lo + 1.0
    while np.linalg.norm(p_of(hi)) > Delta:
        hi *= 2
    for _ in range(maxit):
        mid = 0.5 * (lo + hi)
        if np.linalg.norm(p_of(mid)) > Delta:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol * max(1.0, hi):
            break
    return p_of(hi)


def trust_region(f, grad, hess, x0, Delta0=1.0, Delta_max=10.0, eta=0.1,
                 solver="exact", tol=1e-8, maxiter=500):
    """Basic trust-region method (Nocedal & Wright, Alg. 4.1)."""
    x = np.array(x0, dtype=np.float64)
    Delta = Delta0
    hist = {"x": [x.copy()], "f": [f(x)], "rho": [], "Delta": [], "pred_err": []}
    for _ in range(maxiter):
        g, B, f0 = grad(x), hess(x), f(x)
        if np.linalg.norm(g) < tol:
            break
        p = tr_subproblem_exact(g, B, Delta) if solver == "exact" else cauchy_point(g, B, Delta)
        rho, ared, pred = rho_ratio(f, x, p, f0, g, B)
        hist["rho"].append(rho)
        hist["Delta"].append(Delta)
        hist["pred_err"].append(abs(ared - pred))
        if rho < 0.25:
            Delta = 0.25 * Delta
        elif rho > 0.75 and abs(np.linalg.norm(p) - Delta) < 1e-10 * max(1, Delta):
            Delta = min(2 * Delta, Delta_max)
        if rho > eta:
            x = x + p
        hist["x"].append(x.copy())
        hist["f"].append(f(x))
    hist["x"] = np.array(hist["x"])
    return x, hist


# =====================================================================
# 4. Test functions and models (analytic gradients / Hessians)
# =====================================================================
def rosenbrock(x, a=1.0, b=100.0):
    return (a - x[0]) ** 2 + b * (x[1] - x[0] ** 2) ** 2


def rosenbrock_grad(x, a=1.0, b=100.0):
    return np.array([-2 * (a - x[0]) - 4 * b * x[0] * (x[1] - x[0] ** 2),
                     2 * b * (x[1] - x[0] ** 2)])


def rosenbrock_hess(x, a=1.0, b=100.0):
    return np.array([[2 - 4 * b * x[1] + 12 * b * x[0] ** 2, -4 * b * x[0]],
                     [-4 * b * x[0], 2 * b]])


def sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))  # numerically stable form


def logistic_loss(theta, X, y):
    """L(theta) = (1/n) sum [log(1+e^{z_i}) - y_i z_i],  z = X theta   (Eq. 4.6)"""
    z = X @ theta
    return np.mean(np.logaddexp(0.0, z) - y * z)


def logistic_grad(theta, X, y):
    """grad L = X^T (sigma(z) - y) / n                              (Eq. 4.7)"""
    return X.T @ (sigmoid(X @ theta) - y) / len(y)


def logistic_hess(theta, X, y):
    """H = X^T diag(sigma(1-sigma)) X / n                           (Eq. 4.8)"""
    s = sigmoid(X @ theta)
    return (X.T * (s * (1 - s))) @ X / len(y)


def single_neuron_loss(w, x=1.0, t=1.0):
    """L(w) = 1/2 (tanh(w x) - t)^2                                 (Eq. 4.10)"""
    return 0.5 * (np.tanh(w * x) - t) ** 2


def single_neuron_grad(w, x=1.0, t=1.0):
    """dL/dw = (y - t)(1 - y^2) x,  y = tanh(w x)                   (Eq. 4.11)"""
    y = np.tanh(w * x)
    return (y - t) * (1 - y ** 2) * x


class MLP:
    """Two-layer MLP with softmax cross-entropy; parameters are one flat vector.
    h1 = act(X W1 + b1),  logits = h1 W2 + b2,  L = mean CE         (Eq. 4.12)"""

    def __init__(self, d_in, d_hidden, n_cls, act="tanh"):
        self.shapes = [(d_in, d_hidden), (d_hidden,), (d_hidden, n_cls), (n_cls,)]
        self.sizes = [int(np.prod(s)) for s in self.shapes]
        self.act = act

    @property
    def n_params(self):
        return sum(self.sizes)

    def unpack(self, theta):
        out, k = [], 0
        for s, n in zip(self.shapes, self.sizes):
            out.append(theta[k:k + n].reshape(s))
            k += n
        return out

    def init(self, rng, scale=0.5):
        return rng.normal(0, scale, self.n_params)

    def _act(self, a):
        return np.tanh(a) if self.act == "tanh" else np.maximum(a, 0.0)

    def _dact(self, a, h):
        return 1 - h ** 2 if self.act == "tanh" else (a > 0).astype(a.dtype)

    def loss(self, theta, X, Y):
        W1, b1, W2, b2 = self.unpack(theta)
        a1 = X @ W1 + b1
        h1 = self._act(a1)
        z = h1 @ W2 + b2
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return -np.mean(logp[np.arange(len(Y)), Y])

    def grad(self, theta, X, Y):
        """Manual back-propagation                                   (Eq. 4.13)"""
        W1, b1, W2, b2 = self.unpack(theta)
        n = len(Y)
        a1 = X @ W1 + b1
        h1 = self._act(a1)
        z = h1 @ W2 + b2
        z = z - z.max(axis=1, keepdims=True)
        P = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        dZ = P.copy()
        dZ[np.arange(n), Y] -= 1
        dZ /= n                                   # dL/dz = (P - onehot)/n
        dW2 = h1.T @ dZ
        db2 = dZ.sum(0)
        dA1 = (dZ @ W2.T) * self._dact(a1, h1)   # chain rule through act
        dW1 = X.T @ dA1
        db1 = dA1.sum(0)
        return np.concatenate([dW1.ravel(), db1, dW2.ravel(), db2])

    def kink_distance(self, theta, X):
        """min |pre-activation| — distance to the nearest ReLU kink."""
        W1, b1, _, _ = self.unpack(theta)
        return float(np.min(np.abs(X @ W1 + b1)))
