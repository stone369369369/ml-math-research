"""Maximum likelihood estimation and numerical verification (CPU only)."""
import json
from pathlib import Path

import numpy as np


def bernoulli_mle(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0 or not np.all((x == 0) | (x == 1)):
        raise ValueError('Expected nonempty binary observations')
    return float(x.mean())


def gaussian_mle(x):
    x = np.asarray(x, dtype=float)
    if not x.size or not np.all(np.isfinite(x)):
        raise ValueError('Expected nonempty finite observations')
    mu = x.mean()
    variance = np.mean((x - mu) ** 2)
    if variance == 0:
        raise ValueError('No finite MLE with strictly positive variance')
    return float(mu), float(variance)


def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


def objective(X, y, w):
    """Mean negative conditional log-likelihood; X may include intercept."""
    z = X @ w
    p = sigmoid(z)
    loss = np.mean(np.logaddexp(0, z) - y * z)
    gradient = X.T @ (p - y) / len(y)
    # Scale rows instead of allocating a dense n-by-n diagonal matrix.
    hessian = X.T @ ((p * (1 - p))[:, None] * X) / len(y)
    return float(loss), gradient, hessian


def fit(X, y, steps=2000):
    """Full-batch gradient descent with a curvature-based safe step size."""
    w = np.zeros(X.shape[1])
    eta = 1 / max(np.linalg.norm(X, 2) ** 2 / (4 * len(y)), 1e-12)
    for _ in range(steps):
        w -= eta * objective(X, y, w)[1]
    return w


def example():
    # Repeated feature vectors with opposing labels prevent separation.
    X = np.array([[1., -1., 0.], [1., -1., 0.], [1., 0., 1.],
                  [1., 0., 1.], [1., 1., -1.], [1., 1., -1.],
                  [1., 1., -1.], [1., 0., 1.]])
    y = np.array([0., 1., 0., 1., 0., 1., 1., 0.])
    return X, y


def monte_carlo(seed=42, repetitions=10000):
    rng = np.random.default_rng(seed)
    results = []
    for p in (0.1, 0.5, 0.7):
        for n in (10, 100, 1000, 10000):
            estimates = rng.binomial(n, p, size=repetitions) / n
            errors = (estimates - p) ** 2
            results.append(dict(p=p, n=n, bias=float(estimates.mean()-p),
                variance=float(estimates.var()), mse=float(errors.mean()),
                mse_mc_se=float(errors.std(ddof=1)/np.sqrt(repetitions)),
                theoretical_mse=p*(1-p)/n))
    return results


def main():
    X, y = example()
    w0 = np.zeros(X.shape[1])
    w = fit(X, y)
    loss, gradient, H = objective(X, y, w)
    results = dict(seed=42, repetitions=10000,
        bernoulli_mle=bernoulli_mle([1,1,0,1,1]),
        gaussian_mle=gaussian_mle([2,4,6,8]),
        logistic=dict(initial_loss=objective(X,y,w0)[0], fitted_loss=loss,
                      weights=w.tolist(), gradient_norm=float(np.linalg.norm(gradient)),
                      hessian_eigenvalues=np.linalg.eigvalsh(H).tolist()),
        monte_carlo=monte_carlo())
    destination = Path(__file__).with_name('results.json')
    destination.write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
