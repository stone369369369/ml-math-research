"""Lecture 1 problem set: numerical answers for Levels 1-3 (NumPy only, CPU).

Run from the repository root:
    python statistics/mle/exercises/solutions.py

Every closed-form answer in problems.md is recomputed here, and every
Level-3 algorithm is implemented from scratch. Independent checks against
SciPy / scikit-learn / PyTorch live in test_exercises.py.
"""
import json
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


# =========================================================== Level 1
def l1_1_coin():
    """7 heads in 10 flips: likelihood values, likelihood ratio, integral over p."""
    L = lambda p: p ** 7 * (1 - p) ** 3
    p = np.linspace(0, 1, 200_001)
    integral = float(np.trapezoid(L(p), p)) if hasattr(np, "trapezoid") else float(np.trapz(L(p), p))
    return {
        "L(0.5)": L(0.5), "L(0.7)": L(0.7), "ratio": L(0.7) / L(0.5),
        "argmax_grid": float(p[np.argmax(L(p))]),
        "integral_numeric": integral, "integral_exact": 1 / 1320,
        "binomial_prob_k7_p07": comb(10, 7) * L(0.7),
    }


def l1_2_poisson(x=(2, 3, 1, 4, 0)):
    x = np.asarray(x, float)
    lam = x.mean()
    return {"lambda_hat": lam, "P0_hat_invariance": float(np.exp(-lam))}


def l1_3_uniform(x=(0.8, 2.3, 1.7, 3.1), seed=0, reps=200_000):
    x = np.asarray(x, float)
    n = len(x)
    theta_hat = x.max()
    rng = np.random.default_rng(seed)
    m = rng.uniform(0, 1, (reps, n)).max(axis=1)          # theta = 1
    return {"theta_hat": theta_hat, "unbiased": (n + 1) / n * theta_hat,
            "E_max_mc": float(m.mean()), "E_max_theory": n / (n + 1)}


# =========================================================== Level 2
def l2_1_gaussian(x=(1, 3, 4, 8), seed=0, reps=200_000, n=5):
    x = np.asarray(x, float)
    mu = x.mean()
    ss = np.sum((x - mu) ** 2)
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 2.0, (reps, n))                      # sigma^2 = 4
    v = z.var(axis=1)                                      # ddof=0 -> MLE
    return {"mu_hat": mu, "sigma2_mle": ss / len(x), "sigma2_unbiased": ss / (len(x) - 1),
            "mc_E_sigma2_mle_n5": float(v.mean()), "theory_E": (n - 1) / n * 4.0}


def l2_2_exponential(x=(0.5, 1.5, 2.0, 0.2, 0.8), seed=0, reps=400_000, n=5, lam=2.0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    est = 1 / rng.exponential(1 / lam, (reps, n)).mean(axis=1)
    return {"lambda_hat": 1 / x.mean(),
            "mc_E_lambda_hat": float(est.mean()), "theory_E": n * lam / (n - 1),
            "fisher_info_per_obs": 1 / lam ** 2, "asymptotic_var": lam ** 2 / n}


def l2_3_linear_gaussian():
    X = np.array([[1, 0], [1, 1], [1, 2], [1, 3]], float)
    y = np.array([1, 3, 5, 6], float)
    w = np.linalg.solve(X.T @ X, X.T @ y)                  # normal equations
    r = y - X @ w
    return {"w_hat": w.tolist(), "RSS": float(r @ r), "sigma2_mle": float(r @ r / len(y)),
            "residuals": r.tolist()}


# =========================================================== Level 3
# ---- 3.1 logistic regression: gradient, Hessian, Newton / IRLS
def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


def logistic_nll(w, X, y):
    z = X @ w
    return float(np.sum(np.logaddexp(0, z) - y * z))


def logistic_grad(w, X, y):
    return X.T @ (sigmoid(X @ w) - y)


def logistic_hess(w, X, y):
    p = sigmoid(X @ w)
    return X.T @ ((p * (1 - p))[:, None] * X)


def newton_logistic(X, y, tol=1e-10, max_iter=50):
    w = np.zeros(X.shape[1])
    history = [logistic_nll(w, X, y)]
    for _ in range(max_iter):
        step = np.linalg.solve(logistic_hess(w, X, y), logistic_grad(w, X, y))
        w = w - step
        history.append(logistic_nll(w, X, y))
        if np.linalg.norm(step) < tol:
            break
    return w, history


def logistic_data(seed=1, n=500):
    rng = np.random.default_rng(seed)
    X = np.c_[np.ones(n), rng.normal(size=(n, 2))]
    w_true = np.array([-0.5, 2.0, -1.0])
    y = rng.binomial(1, sigmoid(X @ w_true)).astype(float)
    return X, y, w_true


def l3_1_logistic():
    X, y, w_true = logistic_data()
    w, hist = newton_logistic(X, y)
    se = np.sqrt(np.diag(np.linalg.inv(logistic_hess(w, X, y))))
    # central finite-difference check of the analytic gradient
    w0, eps = np.array([0.3, -0.2, 0.5]), 1e-6
    fd = np.array([(logistic_nll(w0 + eps * e, X, y) - logistic_nll(w0 - eps * e, X, y)) / (2 * eps)
                   for e in np.eye(3)])
    return {"w_true": w_true.tolist(), "w_hat": w.tolist(), "std_err": se.tolist(),
            "newton_iterations": len(hist) - 1, "nll_history": hist,
            "grad_fd_max_abs_err": float(np.max(np.abs(fd - logistic_grad(w0, X, y))))}


# ---- 3.2 EM for a two-component 1-D Gaussian mixture
def normal_logpdf(x, mu, var):
    return -0.5 * (np.log(2 * np.pi * var) + (x - mu) ** 2 / var)


def gmm_loglik(x, pi, mu, var):
    a = np.log(pi)[None, :] + normal_logpdf(x[:, None], mu[None, :], var[None, :])
    return float(np.sum(np.logaddexp(a[:, 0], a[:, 1])))


def em_gmm(x, pi, mu, var, iters=500, tol=1e-10):
    pi, mu, var = map(lambda a: np.asarray(a, float).copy(), (pi, mu, var))
    ll = [gmm_loglik(x, pi, mu, var)]
    for _ in range(iters):
        a = np.log(pi)[None, :] + normal_logpdf(x[:, None], mu[None, :], var[None, :])
        r = np.exp(a - np.logaddexp(a[:, :1], a[:, 1:]))          # E-step: responsibilities
        nk = r.sum(axis=0)                                         # M-step: weighted MLEs
        pi = nk / len(x)
        mu = (r * x[:, None]).sum(axis=0) / nk
        var = (r * (x[:, None] - mu) ** 2).sum(axis=0) / nk
        ll.append(gmm_loglik(x, pi, mu, var))
        if ll[-1] - ll[-2] < tol:
            break
    return pi, mu, var, ll


def gmm_data(seed=2, n=1000):
    rng = np.random.default_rng(seed)
    z = rng.random(n) < 0.3
    return np.where(z, rng.normal(-2.0, 0.5, n), rng.normal(1.5, 1.0, n))


def l3_2_em():
    x = gmm_data()
    pi, mu, var, ll = em_gmm(x, [0.5, 0.5], [-1.0, 1.0], [1.0, 1.0])
    diffs = np.diff(ll)
    order = np.argsort(mu)
    return {"pi": pi[order].tolist(), "mu": mu[order].tolist(), "var": var[order].tolist(),
            "truth": {"pi": [0.3, 0.7], "mu": [-2.0, 1.5], "var": [0.25, 1.0]},
            "iterations": len(ll) - 1, "loglik_final": ll[-1],
            "min_loglik_increment": float(diffs.min()), "monotone": bool(np.all(diffs > -1e-9))}


# ---- 3.3 Gamma MLE with a from-scratch digamma / trigamma
def digamma(x):
    x = np.asarray(x, float).copy()
    acc = np.zeros_like(x)
    while np.any(x < 6):                                   # psi(x) = psi(x+1) - 1/x
        m = x < 6
        acc[m] -= 1 / x[m]
        x[m] += 1
    f = 1 / (x * x)
    series = np.log(x) - 0.5 / x - f * (1 / 12 - f * (1 / 120 - f * (1 / 252 - f * (1 / 240 - f / 132))))
    return acc + series


def trigamma(x):
    x = np.asarray(x, float).copy()
    acc = np.zeros_like(x)
    while np.any(x < 6):                                   # psi1(x) = psi1(x+1) + 1/x^2
        m = x < 6
        acc[m] += 1 / x[m] ** 2
        x[m] += 1
    f = 1 / (x * x)
    series = 1 / x + f / 2 + f / x * (1 / 6 - f * (1 / 30 - f * (1 / 42 - f / 30)))
    return acc + series


def gamma_mle(x, tol=1e-12, max_iter=50):
    """Shape alpha, rate beta. Profile out beta = alpha / mean(x); Newton on alpha."""
    x = np.asarray(x, float)
    s = np.log(x.mean()) - np.mean(np.log(x))              # > 0 by Jensen
    a = (3 - s + np.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)  # Minka's initial guess
    path = [float(a)]
    for _ in range(max_iter):
        f = np.log(a) - digamma(a) - s
        fp = 1 / a - trigamma(a)
        a_new = a - f / fp
        a = a_new if a_new > 0 else a / 2
        path.append(float(a))
        if abs(path[-1] - path[-2]) < tol:
            break
    return float(a), float(a / x.mean()), path


def l3_3_gamma(seed=3, n=2000):
    rng = np.random.default_rng(seed)
    x = rng.gamma(shape=2.5, scale=1 / 1.5, size=n)        # alpha = 2.5, beta = 1.5
    a, b, path = gamma_mle(x)
    return {"alpha_hat": a, "beta_hat": b, "truth": [2.5, 1.5],
            "newton_path": path, "newton_iterations": len(path) - 1}


def main():
    out = {
        "L1.1": l1_1_coin(), "L1.2": l1_2_poisson(), "L1.3": l1_3_uniform(),
        "L2.1": l2_1_gaussian(), "L2.2": l2_2_exponential(), "L2.3": l2_3_linear_gaussian(),
        "L3.1": l3_1_logistic(), "L3.2": l3_2_em(), "L3.3": l3_3_gamma(),
    }
    (HERE / "results_levels_1_3.json").write_text(json.dumps(out, indent=2))
    for k, v in out.items():
        short = {kk: vv for kk, vv in v.items() if kk not in ("nll_history", "newton_path")}
        print(k, json.dumps(short, default=float))
    return out


if __name__ == "__main__":
    main()
