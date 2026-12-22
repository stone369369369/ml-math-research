"""Manual NumPy implementation for Experiment 04.

Every function mirrors an equation in MATHEMATICAL_DERIVATIONS.md. No automatic
differentiation is used in this module; PyTorch is used only in torch_verify.py
and experiment.py to check these formulas independently.

Conventions
-----------
* Tokens are rows: X has shape (n, d).
* vec(.) is row-major (C order), matching ``ndarray.reshape(-1)``.
* c = beta / sqrt(d_k) is the logit scale; beta = 1 is standard attention.
"""
import numpy as np


# ---------------------------------------------------------------------------
# Softmax and its Jacobian (Sections 3.1, 5.1)
# ---------------------------------------------------------------------------
def softmax(s, axis=-1):
    """Numerically stable softmax: subtracting the maximum leaves it unchanged."""
    z = s - np.max(s, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def softmax_jacobian(a):
    """J(a) = diag(a) - a a^T, the Jacobian of softmax at probabilities a."""
    a = np.asarray(a, dtype=float)
    return np.diag(a) - np.outer(a, a)


def softmax_jacobian_eigs(a):
    """Ascending eigenvalues of the symmetric matrix J(a)."""
    return np.linalg.eigvalsh(softmax_jacobian(a))


def softmax_vjp(a, g):
    """J(a) g = a * (g - <a, g>), the backward rule through a softmax row."""
    return a * (g - np.sum(a * g, axis=-1, keepdims=True))


def theorem1_upper_bound(a):
    """Theorem 1 upper bound: lambda_max(J(a)) <= min(max_i a_i, 1/2)."""
    return min(float(np.max(a)), 0.5)


def theorem1_lower_bound(a):
    """Interlacing lower bound: lambda_max(J(a)) >= a_(2), the second largest weight."""
    s = np.sort(np.asarray(a, dtype=float))[::-1]
    return float(s[1]) if s.size > 1 else 0.0


# ---------------------------------------------------------------------------
# Single-head self-attention (Sections 1, 3.2-3.4)
# ---------------------------------------------------------------------------
def attention_forward(X, WQ, WK, WV, beta=1.0, scale=True):
    """Y = softmax(c X W_Q W_K^T X^T) X W_V with c = beta / sqrt(d_k) (or beta if not scaled)."""
    dk = WQ.shape[1]
    c = beta / np.sqrt(dk) if scale else beta
    Q, K, V = X @ WQ, X @ WK, X @ WV
    S = c * (Q @ K.T)
    A = softmax(S, axis=1)
    Y = A @ V
    return Y, dict(X=X, Q=Q, K=K, V=V, S=S, A=A, c=c, WQ=WQ, WK=WK, WV=WV)


def attention_jvp_x(cache, dX):
    """Directional derivative dY of the attention output for an input perturbation dX.

    dQ = dX W_Q, dK = dX W_K, dV = dX W_V
    dS = c (dQ K^T + Q dK^T)
    dA = A * (dS - rowsum(A * dS))        (row-wise softmax Jacobian)
    dY = dA V + A dV
    """
    A, Q, K, V, c = cache['A'], cache['Q'], cache['K'], cache['V'], cache['c']
    dQ, dK, dV = dX @ cache['WQ'], dX @ cache['WK'], dX @ cache['WV']
    dS = c * (dQ @ K.T + Q @ dK.T)
    dA = softmax_vjp(A, dS)  # J(a_i) is symmetric, so the JVP and VJP coincide row-wise
    return dA @ V + A @ dV


def attention_input_jacobian(cache):
    """Dense Jacobian d vec(Y) / d vec(X), assembled column by column from manual JVPs."""
    X = cache['X']
    n, d = X.shape
    cols = []
    for k in range(n):
        for l in range(d):
            E = np.zeros_like(X)
            E[k, l] = 1.0
            cols.append(attention_jvp_x(cache, E).reshape(-1))
    return np.stack(cols, axis=1)


def attention_value_path_jacobian(cache):
    """Jacobian of the value path dY = A dX W_V, equal to A kron W_V^T in row-major vec."""
    return np.kron(cache['A'], cache['WV'].T)


def jacobian_upper_bound(cache):
    """Proposition 3: ||Jac||_2 <= ||A||_2 ||W_V||_2 + rho c ||V||_2 (||W_Q||_2 ||K||_2 + ||Q||_2 ||W_K||_2)."""
    A, Q, K, V, c = cache['A'], cache['Q'], cache['K'], cache['V'], cache['c']
    rho = max(float(softmax_jacobian_eigs(a)[-1]) for a in A)
    n2 = lambda M: float(np.linalg.norm(M, 2))
    value = n2(A) * n2(cache['WV'])
    score = rho * c * n2(V) * (n2(cache['WQ']) * n2(K) + n2(Q) * n2(cache['WK']))
    return value + score, value, score, rho


def attention_backward(cache, Ybar):
    """Reverse-mode gradients of a scalar loss with upstream gradient Ybar = dL/dY.

    Vbar = A^T Ybar,  Abar = Ybar V^T,  Sbar = A * (Abar - rowsum(A * Abar)),
    Qbar = c Sbar K,  Kbar = c Sbar^T Q,
    W_Qbar = X^T Qbar,  W_Kbar = X^T Kbar,  W_Vbar = X^T Vbar,
    Xbar = Qbar W_Q^T + Kbar W_K^T + Vbar W_V^T.
    """
    X, A, Q, K, V, c = (cache[k] for k in ('X', 'A', 'Q', 'K', 'V', 'c'))
    Vbar = A.T @ Ybar
    Abar = Ybar @ V.T
    Sbar = softmax_vjp(A, Abar)
    Qbar = c * Sbar @ K
    Kbar = c * Sbar.T @ Q
    return dict(WQ=X.T @ Qbar, WK=X.T @ Kbar, WV=X.T @ Vbar,
                X=Qbar @ cache['WQ'].T + Kbar @ cache['WK'].T + Vbar @ cache['WV'].T)


# ---------------------------------------------------------------------------
# Attention classifier used for HVP and optimization experiments (Section 9)
# ---------------------------------------------------------------------------
def param_shapes(d, dk, dv, C):
    return [('WQ', (d, dk)), ('WK', (d, dk)), ('WV', (d, dv)), ('WO', (dv, C))]


def unflatten(theta, shapes):
    out, i = {}, 0
    for name, shp in shapes:
        m = int(np.prod(shp))
        out[name] = theta[i:i + m].reshape(shp)
        i += m
    return out


def classifier_loss_grad(theta, Xs, ys, shapes, beta=1.0):
    """Mean cross-entropy of z = mean_rows(Attention(X)) W_O and its manual gradient.

    Backward: zbar = (p - e_y)/N, W_Obar = h zbar^T, hbar = W_O zbar,
    Ybar = (1/n) 1 hbar^T, then attention_backward.
    """
    P = unflatten(theta, shapes)
    N = len(Xs)
    grads = {k: np.zeros_like(v) for k, v in P.items()}
    loss = 0.0
    for X, y in zip(Xs, ys):
        Y, cache = attention_forward(X, P['WQ'], P['WK'], P['WV'], beta)
        h = Y.mean(axis=0)
        z = h @ P['WO']
        m = np.max(z)
        logsumexp = m + np.log(np.sum(np.exp(z - m)))
        loss += (logsumexp - z[y]) / N
        p = np.exp(z - logsumexp)
        zbar = p.copy()
        zbar[y] -= 1.0
        zbar /= N
        grads['WO'] += np.outer(h, zbar)
        hbar = P['WO'] @ zbar
        Ybar = np.tile(hbar / X.shape[0], (X.shape[0], 1))
        g = attention_backward(cache, Ybar)
        for k in ('WQ', 'WK', 'WV'):
            grads[k] += g[k]
    return loss, np.concatenate([grads[name].reshape(-1) for name, _ in shapes])


def central_difference_hvp(grad_fn, theta, v, h):
    """Hv ~= [g(theta + h v) - g(theta - h v)] / (2h), with O(h^2) truncation error."""
    return (grad_fn(theta + h * v) - grad_fn(theta - h * v)) / (2 * h)


# ---------------------------------------------------------------------------
# Classical example: multinomial logistic (softmax) regression (Section 6.3)
# ---------------------------------------------------------------------------
def softmax_regression_loss_grad(W, X, Y, lam):
    """L(W) = (1/N) sum_i CE(W^T x_i, y_i) + lam/2 ||W||_F^2, gradient X^T(P - Y)/N + lam W."""
    N = X.shape[0]
    Z = X @ W
    P = softmax(Z, axis=1)
    m = np.max(Z, axis=1, keepdims=True)
    lse = (m + np.log(np.sum(np.exp(Z - m), axis=1, keepdims=True))).ravel()
    loss = float(np.mean(lse - np.sum(Y * Z, axis=1)) + 0.5 * lam * np.sum(W * W))
    return loss, X.T @ (P - Y) / N + lam * W


def softmax_regression_hvp(W, X, lam, Vdir):
    """Closed-form HVP: R = X V, Pdot = P * (R - rowsum(P * R)), H[V] = X^T Pdot / N + lam V."""
    N = X.shape[0]
    P = softmax(X @ W, axis=1)
    R = X @ Vdir
    return X.T @ softmax_vjp(P, R) / N + lam * Vdir


def softmax_regression_hessian(W, X, lam):
    """Dense Hessian H = (1/N) sum_i (x_i x_i^T) kron J(p_i) + lam I in row-major vec(W)."""
    N, d = X.shape
    C = W.shape[1]
    P = softmax(X @ W, axis=1)
    H = lam * np.eye(d * C)
    for x, p in zip(X, P):
        H += np.kron(np.outer(x, x), softmax_jacobian(p)) / N
    return H


# ---------------------------------------------------------------------------
# Krylov eigenvalue estimation (Section 3.6)
# ---------------------------------------------------------------------------
def lanczos(matvec, dim, steps, rng):
    """Lanczos with full reorthogonalisation; returns ascending Ritz values and residual norms."""
    q = rng.normal(size=dim)
    q /= np.linalg.norm(q)
    Qb, alphas, betas = [q], [], []
    for j in range(steps):
        w = matvec(Qb[-1])
        a = float(Qb[-1] @ w)
        alphas.append(a)
        w = w - a * Qb[-1] - (betas[-1] * Qb[-2] if j > 0 else 0)
        for _ in range(2):  # two passes of classical Gram-Schmidt
            Qm = np.array(Qb)
            w = w - Qm.T @ (Qm @ w)
        b = float(np.linalg.norm(w))
        if j == steps - 1 or b < 1e-12:
            betas.append(b)
            break
        betas.append(b)
        Qb.append(w / b)
    m = len(alphas)
    T = np.diag(alphas) + np.diag(betas[:m - 1], 1) + np.diag(betas[:m - 1], -1)
    vals, vecs = np.linalg.eigh(T)
    residuals = np.abs(betas[m - 1] * vecs[-1, :])
    return vals, residuals


def power_iteration(matvec, dim, steps, rng):
    """Power iteration; returns the Rayleigh quotient, which estimates the eigenvalue of largest modulus."""
    v = rng.normal(size=dim)
    v /= np.linalg.norm(v)
    lam = 0.0
    for _ in range(steps):
        w = matvec(v)
        lam = float(v @ w)
        v = w / np.linalg.norm(w)
    return lam


# ---------------------------------------------------------------------------
# Classical gradient-descent stability example (Section 6.4)
# ---------------------------------------------------------------------------
def quadratic_gd(H, theta0, eta, steps):
    """Gradient descent on f = theta^T H theta / 2: theta_{t+1} = (I - eta H) theta_t."""
    th = [np.asarray(theta0, dtype=float)]
    for _ in range(steps):
        th.append(th[-1] - eta * (H @ th[-1]))
    return np.array(th)
