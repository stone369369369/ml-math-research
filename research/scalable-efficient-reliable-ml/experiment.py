"""Reproducible CPU pilot: frozen attention features, regularized logistic head,
curvature-aware optimization, Laplace prediction and simulated data parallelism.
Only NumPy is required. No downloaded data or GPU is used.
"""
import json
import platform
from pathlib import Path
import numpy as np

ALPHA = 0.05
SEEDS = (11, 23, 37, 53, 71)
SHARDS = (32, 96, 192)


def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))


def features(tokens, Q, K, V):
    q, k, v = tokens @ Q, tokens @ K, tokens @ V
    s = q @ k.swapaxes(-1, -2) / np.sqrt(q.shape[-1])
    a = np.exp(s - s.max(axis=-1, keepdims=True))
    a /= a.sum(axis=-1, keepdims=True)
    pooled = (tokens + a @ v).mean(axis=1)
    scaled = pooled * np.geomspace(0.15, 2.0, pooled.shape[-1])
    return np.column_stack((scaled, np.ones(len(tokens))))


def dataset(seed):
    rng = np.random.default_rng(seed)
    d, t = 12, 6
    Q, K, V = [rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(3)]
    true_w = rng.normal(size=d + 1)
    true_w[-1] = -0.4
    result = []
    # Three deliberately non-identical training shards, separate validation,
    # independent reference-distribution test and covariate-shift test.
    for n, shift in [(32, -0.8), (96, 0.0), (192, 0.6), (120, 0.0),
                     (240, 0.0), (240, 1.5)]:
        tokens = rng.normal(size=(n, t, d))
        tokens[:, :, :3] += shift
        X = features(tokens, Q, K, V)
        y = rng.binomial(1, sigmoid(X @ true_w)).astype(float)
        result.append((X, y))
    return result


def objective(X, y, w):
    z = X @ w
    return np.mean(np.logaddexp(0, z) - y * z) + ALPHA * (w @ w) / 2


def grad(X, y, w):
    return X.T @ (sigmoid(X @ w) - y) / len(X) + ALPHA * w


def hvp(X, w, v):
    p = sigmoid(X @ w)
    return X.T @ (p * (1 - p) * (X @ v)) / len(X) + ALPHA * v


def dense_hessian(X, w):
    p = sigmoid(X @ w)
    return X.T @ ((p * (1 - p))[:, None] * X) / len(X) + ALPHA * np.eye(X.shape[1])


def aggregate(parts, w, v=None, weighted=True):
    sizes = np.array([len(X) for X, _ in parts], dtype=float)
    weights = sizes / sizes.sum() if weighted else np.ones(len(parts)) / len(parts)
    local = [grad(X, y, w) if v is None else hvp(X, w, v) for X, y in parts]
    return weights @ np.stack(local)


def lanczos(op, v, m):
    # Fully reorthogonalized Krylov basis. Store Hq to form the symmetric
    # Rayleigh-Ritz projection Q^T H Q without extra operator calls.
    q = v / np.linalg.norm(v)
    basis, products = [], []
    for _ in range(m):
        hq = op(q)
        basis.append(q.copy()); products.append(hq)
        Q = np.column_stack(basis)
        r = hq.copy()
        for _ in range(2):
            r -= Q @ (Q.T @ r)
        norm = np.linalg.norm(r)
        if norm < 1e-12:
            break
        q = r / norm
    T = Q.T @ np.column_stack(products)
    return np.linalg.eigvalsh((T + T.T) / 2), len(basis)


def cg(op, b, m=13, tol=1e-10):
    x = np.zeros_like(b); r = b.copy(); p = r.copy(); rr = r @ r
    calls = 0
    for _ in range(m):
        if np.sqrt(rr) <= tol:
            break
        ap = op(p); calls += 1
        den = p @ ap
        if den <= 0:
            raise ValueError('CG requires SPD')
        step = rr / den
        x += step * p; r -= step * ap
        new = r @ r
        p = r + (new / rr) * p; rr = new
    return x, calls


def optimize(X, y, parts, method, steps=25):
    w = np.zeros(X.shape[1]); g_calls = h_calls = f_calls = 0
    L = np.linalg.norm(X, ord=2)**2 / (4 * len(X)) + ALPHA
    f = objective(X, y, w); f_calls += 1
    trace = [float(f)]
    for _ in range(steps):
        g = aggregate(parts, w); g_calls += 1
        if np.linalg.norm(g) < 1e-9:
            break
        op = lambda v: aggregate(parts, w, v)
        if method == 'safe_gd':
            direction, step = -g, 1 / L
        elif method == 'ritz_gd':
            vals, calls = lanczos(op, np.ones_like(g), 5); h_calls += calls
            direction, step = -g, 1 / max(vals[-1], ALPHA)
        elif method == 'newton_cg':
            direction, calls = cg(op, -g, m=5); h_calls += calls
            step = 1.0
        else:
            raise ValueError(method)
        slope = g @ direction
        assert slope < 0
        for _ in range(60):
            candidate = w + step * direction
            trial = objective(X, y, candidate); f_calls += 1
            if trial <= f + 1e-4 * step * slope:
                break
            step *= 0.5
        else:
            raise RuntimeError('line search did not converge')
        w, f = candidate, trial
        trace.append(float(f))
    return w, dict(final_objective=float(f), final_grad_norm=float(np.linalg.norm(grad(X,y,w))),
                   updates=len(trace)-1, gradient_calls=g_calls, hvp_calls=h_calls,
                   objective_calls=f_calls, loss_trace=trace)


def metrics(y, p):
    p = np.asarray(p).clip(1e-15, 1-1e-15)
    ece = 0.0
    bins = np.minimum((10*p).astype(int), 9)
    for j in range(10):
        mask = bins == j
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return dict(nll=float(np.mean(-y*np.log(p)-(1-y)*np.log1p(-p))),
                brier=float(np.mean((p-y)**2)), ece10=float(ece),
                accuracy=float(np.mean((p >= .5)==y)))


def predictive(X, w, variance):
    nodes, weights = np.polynomial.hermite.hermgauss(20)
    logit = X @ w
    return sigmoid(logit[:,None] + np.sqrt(2*np.maximum(variance,0))[:,None]*nodes) @ weights / np.sqrt(np.pi)


def run(seed):
    *parts, val, test, shifted = dataset(seed)
    X = np.concatenate([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
    rng = np.random.default_rng(seed+1000)
    w = rng.normal(size=X.shape[1]); v = rng.normal(size=w.size)
    H = dense_hessian(X,w)
    ref = H @ v
    weighted = aggregate(parts,w,v)
    fd = (grad(X,y,w+1e-5*v)-grad(X,y,w-1e-5*v))/2e-5
    checks = dict(weighted_gradient_error=float(np.linalg.norm(aggregate(parts,w)-grad(X,y,w))),
                  uniform_gradient_error=float(np.linalg.norm(aggregate(parts,w,weighted=False)-grad(X,y,w))),
                  weighted_hvp_error=float(np.linalg.norm(weighted-ref)),
                  uniform_hvp_error=float(np.linalg.norm(aggregate(parts,w,v,weighted=False)-ref)),
                  fd_hvp_error=float(np.linalg.norm(fd-ref)))
    assert checks['weighted_gradient_error'] < 1e-12 and checks['weighted_hvp_error'] < 1e-12
    assert checks['fd_hvp_error'] < 1e-8
    ritz = {}
    for m in (1,3,5,13):
        vals, calls = lanczos(lambda a:aggregate(parts,w,a),v,m)
        exact = np.linalg.eigvalsh(H)[-1]
        assert vals[-1] <= exact+1e-12
        ritz[str(m)] = dict(relative_top_error=float((exact-vals[-1])/exact),hvp_calls=calls)
    opt = {}; fitted = {}
    for method in ('safe_gd','ritz_gd','newton_cg'):
        fitted[method], opt[method] = optimize(X,y,parts,method)
        assert np.max(np.diff(opt[method]['loss_trace']), initial=0) <= 1e-12
    w = fitted['newton_cg']
    assert np.linalg.norm(grad(X,y,w)) < 1e-7
    H = dense_hessian(X,w); n = len(X)
    T = min(np.geomspace(0.4,3.0,51), key=lambda t:metrics(val[1],sigmoid(val[0]@w/t))['nll'])
    evals={}
    for label,(A,b) in [('reference',test),('shift',shifted)]:
        # Exact dense reference is intentionally limited to this tiny head.
        full = np.einsum('ij,ji->i', A, np.linalg.solve(H,A.T))/n
        diag = (A*A) @ (1/np.diag(H))/n
        approx=[]; bounds=[]; calls=[]
        for a in A:
            op=lambda z:aggregate(parts,w,z)
            u,k=cg(op,a,m=5)
            approx.append(a@u/n)
            residual=a-op(u); calls.append(k+1)
            bounds.append(np.linalg.norm(a)*np.linalg.norm(residual)/(n*ALPHA))
        approx=np.array(approx); bounds=np.array(bounds)
        error=np.abs(approx-full)
        assert np.all(error <= bounds+1e-12)
        evals[label] = dict(point=metrics(b,sigmoid(A@w)),temperature=metrics(b,sigmoid(A@w/T)),
                            laplace_full=metrics(b,predictive(A,w,full)),
                            laplace_diag=metrics(b,predictive(A,w,diag)),
                            laplace_cg5=metrics(b,predictive(A,w,approx)),
                            mean_full_variance=float(full.mean()),
                            cg_error_mean=float(error.mean()),cg_bound_mean=float(bounds.mean()),
                            diag_error_mean=float(np.mean(abs(diag-full))),
                            cg_certificate_violations=int(np.sum(error>bounds+1e-12)),
                            mean_cg_hvp_calls_including_residual=float(np.mean(calls)))
    return dict(seed=seed,checks=checks,ritz=ritz,optimization=opt,temperature=float(T),evaluation=evals)


def summarize(records):
    def mean_tree(values):
        first=values[0]
        if isinstance(first,dict):
            return {k:mean_tree([v[k] for v in values]) for k in first if k not in ('loss_trace','seed')}
        return dict(mean=float(np.mean(values)),sample_sd=float(np.std(values,ddof=1)))
    return mean_tree(records)


if __name__=='__main__':
    records=[run(seed) for seed in SEEDS]
    output={'status':'executed NumPy CPU pilot','python':platform.python_version(), 'numpy':np.__version__,
            'alpha':ALPHA,'shards':SHARDS,'seeds':SEEDS,'per_seed':records,'summary':summarize(records)}
    path=Path(__file__).parent/'results.json'
    path.write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print('All assertions passed; wrote',path)
