"""Recompute every worked numerical example quoted in MATHEMATICAL_DERIVATIONS.md (Section 6).

Run: python worked_examples.py   -> writes worked_examples.json and prints it.
test_experiment.py asserts that these values match the hand calculations in the document.
"""
import json
from pathlib import Path

import numpy as np

import numpy_impl as npi

ROOT = Path(__file__).resolve().parent
r = lambda x, k=6: np.round(np.asarray(x, dtype=float), k).tolist()


def compute():
    out = {}
    # 6.1 Softmax Jacobian for s = (2, 1, 0).
    a = npi.softmax(np.array([2.0, 1.0, 0.0]))
    J = npi.softmax_jacobian(a)
    ev = np.linalg.eigvalsh(J)
    out['W1_softmax'] = dict(a=r(a), J=r(J), eigenvalues=r(ev), trace=r(np.trace(J)), one_minus_norm2=r(1 - a @ a),
                             upper_bound=r(npi.theorem1_upper_bound(a)), lower_bound=r(npi.theorem1_lower_bound(a)))
    out['W1_uniform_n4_eigenvalues'] = r(npi.softmax_jacobian_eigs(np.full(4, 0.25)))
    out['W1_temperature'] = {str(b): r(npi.softmax_jacobian_eigs(npi.softmax(b * np.array([2.0, 1.0, 0.0])))[-1])
                             for b in (0.0, 1.0, 5.0)}
    Jeq = npi.softmax_jacobian(np.array([0.5, 0.5, 0.0]))
    u = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
    out['W1_equality'] = dict(lambda_max=r(np.linalg.eigvalsh(Jeq)[-1]), rayleigh=r(u @ Jeq @ u))

    # 6.2 Two-token attention with X = [[1,0],[1,1]] and W_Q = W_K = W_V = I.
    X = np.array([[1.0, 0.0], [1.0, 1.0]])
    I = np.eye(2)
    Y, cache = npi.attention_forward(X, I, I, I)
    Ybar = Y  # L = ||Y||_F^2 / 2
    g = npi.attention_backward(cache, Ybar)
    E = np.zeros((2, 2)); E[0, 0] = 1.0
    dY = npi.attention_jvp_x(cache, E)
    h = 1e-6
    fd = (npi.attention_forward(X + h * E, I, I, I)[0] - npi.attention_forward(X - h * E, I, I, I)[0]) / (2 * h)
    Jx = npi.attention_input_jacobian(cache)
    loss = lambda WQ: 0.5 * np.sum(npi.attention_forward(X, WQ, I, I)[0] ** 2)
    EQ = np.zeros((2, 2)); EQ[1, 0] = 1.0
    fd_wq = (loss(I + h * EQ) - loss(I - h * EQ)) / (2 * h)
    out['W2_attention'] = dict(c=r(cache['c']), S=r(cache['S']), A=r(cache['A']), Y=r(Y), loss=r(0.5 * np.sum(Y ** 2)),
                               Abar=r(Ybar @ cache['V'].T), Sbar=r(npi.softmax_vjp(cache['A'], Ybar @ cache['V'].T)),
                               grad_WQ=r(g['WQ']), grad_WK=r(g['WK']), grad_WV=r(g['WV']), grad_X=r(g['X']),
                               fd_grad_WQ_21=r(fd_wq), jvp_E11=r(dY), fd_jvp_E11=r(fd),
                               input_jacobian_singular_values=r(np.linalg.svd(Jx, compute_uv=False)),
                               jacobian_bound=r(npi.jacobian_upper_bound(cache)[0]))

    # 6.3 Softmax regression: X = diag(1, 2), y = (0, 1), lambda = 0.1, W = 0.
    Xr = np.array([[1.0, 0.0], [0.0, 2.0]])
    Yr = np.eye(2)
    W0 = np.zeros((2, 2))
    L0, G0 = npi.softmax_regression_loss_grad(W0, Xr, Yr, 0.1)
    H = npi.softmax_regression_hessian(W0, Xr, 0.1)
    Vd = np.array([[1.0, 0.0], [0.0, 1.0]])
    out['W3_softmax_regression'] = dict(loss=r(L0), grad=r(G0), hessian=r(H), hessian_eigenvalues=r(np.linalg.eigvalsh(H)),
                                        hvp_identity_direction=r(npi.softmax_regression_hvp(W0, Xr, 0.1, Vd)),
                                        kron_bound=r(0.5 * np.linalg.eigvalsh(Xr.T @ Xr / 2)[-1] + 0.1))

    # 6.4 Gradient descent on f = theta^T diag(1, 10) theta / 2 from (1, 1).
    Hq = np.diag([1.0, 10.0])
    out['W4_quadratic_gd'] = {str(eta): r(npi.quadratic_gd(Hq, [1.0, 1.0], eta, 3)) for eta in (0.1, 0.15, 0.25)}

    # 6.5 Power iteration and Lanczos for H = [[2,1],[1,3]].
    H2 = np.array([[2.0, 1.0], [1.0, 3.0]])
    v = np.array([1.0, 0.0]); rq = []
    for _ in range(4):
        w = H2 @ v; rq.append(float(v @ w)); v = w / np.linalg.norm(w)
    out['W5_power'] = dict(eigenvalues=r(np.linalg.eigvalsh(H2)), rayleigh_quotients=r(rq))

    # 6.6 Central-difference HVP for f(theta) = theta^4 / 4: (g(1+h) - g(1-h)) / 2h = 3 + h^2.
    gq = lambda t: t ** 3
    out['W6_central_hvp'] = {str(hh): r((gq(1 + hh) - gq(1 - hh)) / (2 * hh), 10) for hh in (0.1, 0.01)}
    return out


if __name__ == '__main__':
    res = compute()
    (ROOT / 'worked_examples.json').write_text(json.dumps(res, indent=2) + '\n')
    print(json.dumps(res, indent=2))
