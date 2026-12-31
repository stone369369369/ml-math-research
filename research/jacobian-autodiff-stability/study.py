"""Controlled Jacobian experiments; no external data or GPU required."""
from pathlib import Path
import csv
import json
import platform
import numpy as np

OUT = Path(__file__).parent / "results"
SEEDS = range(10)
WIDTHS = (8, 32)
DEPTHS = (2, 8, 32)
BUDGETS = (1, 4, 16)


def norm(x):
    """Scaled Euclidean norm avoids premature squaring under/overflow."""
    s = np.max(np.abs(x))
    return float(s * np.linalg.norm(x / s)) if s else 0.


def forward(x, weights, skip=0, scale=1.):
    h = x
    cache = []
    for w in weights:
        z = w @ h
        t = np.tanh(z)
        # Stable equivalent of 1 - tanh(z)**2 in real arithmetic.
        a = np.exp(-2 * np.abs(z))
        d = 4 * a / (1 + a)**2
        cache.append((w, d))
        h = skip * h + scale * t
    return h, cache


def explicit(cache, skip, scale):
    j = np.eye(cache[0][0].shape[1])
    for w, d in cache:
        j = (skip * np.eye(w.shape[0]) + scale * d[:, None] * w) @ j
    return j


def jvp(cache, v, skip, scale):
    for w, d in cache:
        v = skip * v + scale * d * (w @ v)
    return v


def vjp(cache, q, skip, scale):
    for w, d in reversed(cache):
        q = skip * q + scale * (w.T @ (d * q))
    return q


def log_vjp(cache, q, skip, scale):
    """Layerwise rescaled reverse propagation; return log(norm) and direction."""
    n = norm(q)
    if not n:
        return -np.inf, np.zeros_like(q)
    q = q / n
    logn = np.log(n)
    for w, d in reversed(cache):
        q = skip * q + scale * (w.T @ (d * q))
        n = norm(q)
        if not n:
            return -np.inf, np.zeros_like(q)
        q = q / n
        logn += np.log(n)
    return float(logn), q


def rel(a, b):
    return norm(np.asarray(a) - np.asarray(b)) / max(norm(np.asarray(b)), np.finfo(float).tiny)


def power(cache, v, skip, scale, budgets=BUDGETS):
    """Power iteration on J^T J; one JVP + VJP per iteration."""
    v = v / norm(v)
    result = {}
    for i in range(1, max(budgets) + 1):
        a = jvp(cache, v, skip, scale)
        b = vjp(cache, a, skip, scale)
        n = norm(b)
        if not n:
            result.update({k: 0. for k in budgets if k >= i})
            break
        v = b / n
        if i in budgets:
            # One extra JVP at each recorded checkpoint, no explicit J.
            result[i] = norm(jvp(cache, v, skip, scale))
    return result


def configuration(seed, width, depth):
    # Reuse prefix weights across depths and identical probes across conditions.
    rng = np.random.default_rng(np.random.SeedSequence([seed, width]))
    x = rng.normal(size=width)
    v = rng.normal(size=width); v /= norm(v)
    q = rng.normal(size=width); q /= norm(q)
    weights = rng.normal(size=(max(DEPTHS), width, width)) * (.7 / np.sqrt(width))
    return x, v, q, weights[:depth]


def run_networks():
    rows = []
    for seed in SEEDS:
        for width in WIDTHS:
            for depth in DEPTHS:
                x, v, q, ws = configuration(seed, width, depth)
                for skip in (0, 1):
                    for scaled in (0, 1):
                        scale = depth**(-.5) if scaled else 1.
                        y, cache = forward(x, ws, skip, scale)
                        j = explicit(cache, skip, scale)
                        s = np.linalg.svd(j, compute_uv=False)
                        a, b = jvp(cache, v, skip, scale), vjp(cache, q, skip, scale)
                        logn, direction = log_vjp(cache, q, skip, scale)
                        # Central differences are informative only above roundoff.
                        eps = 1e-5
                        fd = (forward(x+eps*v, ws, skip, scale)[0] -
                              forward(x-eps*v, ws, skip, scale)[0])/(2*eps)
                        p = power(cache, v, skip, scale)
                        row = dict(seed=seed, width=width, depth=depth, skip=skip, scaled=scaled,
                                   sigma_max=float(s[0]), sigma_min=float(s[-1]),
                                   numerical_rank=int(np.sum(s > width*np.finfo(float).eps*s[0])),
                                   jvp_rel=rel(a,j @ v), vjp_rel=rel(b,j.T @ q),
                                   duality_rel=abs(float(q@a-v@b))/max(norm(a),norm(b),np.finfo(float).tiny),
                                   fd_rel=rel(fd,a), probe_gain=norm(b),
                                   log_gain=logn, log_consistency=abs(logn-np.log(norm(b))),
                                   direction_rel=rel(direction,b/norm(b)))
                        row.update({f"power_error_{k}": abs(p[k]-s[0])/s[0] for k in BUDGETS})
                        rows.append(row)
    return rows


def sigmoid_derivatives(z, dtype):
    z = dtype(z)
    a = np.exp(-np.abs(z))
    p = dtype(1)/(dtype(1)+a) if z >= 0 else a/(dtype(1)+a)
    return p*(dtype(1)-p), a/(dtype(1)+a)**2


def run_precision():
    rows = []
    for dtype in (np.float32, np.float64):
        for z in (0., 8., 16., 20., 40., 80., -20., -80.):
            a,b = sigmoid_derivatives(z,dtype)
            t = np.tanh(dtype(z))
            e = np.exp(-dtype(2)*np.abs(dtype(z)))
            rows.append(dict(dtype=dtype.__name__, z=z, sigmoid_naive=float(a),
                 sigmoid_stable=float(b), tanh_naive=float(dtype(1)-t*t),
                 tanh_stable=float(dtype(4)*e/(dtype(1)+e)**2)))
    chain = []
    for dtype in (np.float32, np.float64):
        for depth in (20, 50, 75, 100, 200, 600):
            g = dtype(1)
            for _ in range(depth):
                g *= dtype(.25)
            # For J_l=1/4, normalize every step instead of multiplying magnitudes.
            s = dtype(1); logg = 0.
            for _ in range(depth):
                s *= dtype(.25)
                logg += float(np.log(float(abs(s))))
                s /= abs(s)
            chain.append(dict(dtype=dtype.__name__,depth=depth, direct=float(g),
                              log10_rescaled=logg/np.log(10), log10_exact=-depth*np.log10(4)))
    return rows, chain


def save_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def summarize(rows):
    groups = []
    for w in WIDTHS:
        for d in DEPTHS:
            for s in (0,1):
                for c in (0,1):
                    r = [a for a in rows if (a["width"],a["depth"],a["skip"],a["scaled"])==(w,d,s,c)]
                    rec = dict(width=w,depth=d,skip=s,scaled=c,count=len(r))
                    for key in ("sigma_max","sigma_min","probe_gain","fd_rel","power_error_1","power_error_4","power_error_16"):
                        vals = [a[key] for a in r]
                        rec[key+"_median"] = float(np.median(vals))
                        rec[key+"_q25"] = float(np.quantile(vals,.25))
                        rec[key+"_q75"] = float(np.quantile(vals,.75))
                    groups.append(rec)
    return dict(configurations=len(rows), seeds=list(SEEDS), numpy=np.__version__, python=platform.python_version(),
                max_errors={key:max(a[key] for a in rows) for key in
                ("jvp_rel","vjp_rel","duality_rel","log_consistency","direction_rel")},
                power_error_median={str(k):float(np.median([a[f"power_error_{k}"] for a in rows])) for k in BUDGETS},
                power_error_max={str(k):max(a[f"power_error_{k}"] for a in rows) for k in BUDGETS},
                fd_rel_median=float(np.median([a["fd_rel"] for a in rows])),
                fd_rel_max=max(a["fd_rel"] for a in rows),
                groups=groups)


def main():
    OUT.mkdir(exist_ok=True)
    rows = run_networks()
    precision, chain = run_precision()
    save_csv("networks.csv",rows); save_csv("precision.csv",precision); save_csv("chain.csv",chain)
    summary = summarize(rows)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k!="groups"},indent=2))
    assert max(summary["max_errors"].values()) < 1e-8
    assert max(abs(r["log10_rescaled"]-r["log10_exact"]) for r in chain) < 1e-9


if __name__ == "__main__":
    main()
