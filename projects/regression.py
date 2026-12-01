import numpy as np


def loss_grad(X, y, theta):
    e = X @ theta - y
    return np.mean(e**2) / 2, X.T @ e / len(y)


def run(plt, out):
    rng = np.random.default_rng(42)
    x = rng.uniform(-2, 2, 240)
    y = 2*x + 1 + rng.normal(0, .15, len(x))
    X = np.column_stack([x, np.ones_like(x)])
    train, test = np.arange(180), np.arange(180, 240)
    theta = np.zeros(2)
    history = []
    eps = 1e-5
    _, g = loss_grad(X[train], y[train], theta)
    n = np.array([(loss_grad(X[train], y[train], theta+eps*v)[0] - loss_grad(X[train], y[train], theta-eps*v)[0])/(2*eps) for v in np.eye(2)])
    for _ in range(200):
        l, g = loss_grad(X[train], y[train], theta)
        history.append(l)
        theta -= .08*g
    baseline = np.linalg.lstsq(X[train], y[train], rcond=None)[0]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(x[train], y[train], s=8, alpha=.5, label='train')
    ax[0].scatter(x[test], y[test], s=8, alpha=.5, label='test')
    grid = np.linspace(-2, 2, 100)
    ax[0].plot(grid, theta[0]*grid+theta[1], color='black', label='fit')
    ax[0].legend(); ax[0].set(xlabel='x', ylabel='y', title='Linear regression')
    ax[1].semilogy(history); ax[1].set(xlabel='iteration', ylabel='half MSE', title='Training objective')
    fig.tight_layout(); fig.savefig(out/'regression.png', dpi=160); plt.close(fig)
    return {'weights': theta.tolist(), 'least_squares': baseline.tolist(), 'gradient_check_max_error': float(np.max(np.abs(n-loss_grad(X[train], y[train], np.zeros(2))[1]))), 'test_mse': float(np.mean((X[test]@theta-y[test])**2)), 'initial_loss': history[0], 'final_loss': history[-1]}
