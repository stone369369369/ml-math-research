"""Directional Taylor remainders. Deterministic CPU pilot; no external data."""
from dataclasses import dataclass
from pathlib import Path
import csv, json, platform
import numpy as np

OUT = Path(__file__).resolve().parent / "results"
EPS = 10.0 ** -np.arange(1, 13, dtype=float)
FIT = slice(0, 4)  # fixed before running: 1e-1 through 1e-4, float64
DTYPES = (np.float32, np.float64)

@dataclass
class Case:
    name: str
    family: str
    x: np.ndarray
    v: np.ndarray
    weights: tuple = ()

def cases():
    x = np.array([1., 2.])
    v = np.array([1., -2.])
    result = [
        Case("quadratic", "quadratic", x, v),
        Case("affine", "affine", x, v),
        Case("sigmoid", "sigmoid", np.array([1.]), np.array([-2.])),
        Case("cubic_flat", "cubic", np.array([0.]), np.array([1.])),
        Case("relu_kink", "relu", np.array([0.]), np.array([1.])),
    ]
    for seed in range(10):
        rng = np.random.default_rng(seed)
        a = rng.normal(size=2)
        b = rng.normal(size=2)
        b /= np.linalg.norm(b)
        # Paired inputs/probes and prefix weights at depths 1 and 3.
        weights = tuple(rng.normal(size=(2, 2)) * .7 / np.sqrt(2) for _ in range(3))
        for depth in (1, 3):
            result.append(Case(f"tanh_d{depth}_s{seed}", "tanh", a, b, weights[:depth]))
    return result

def forward(case, x):
    d = x.dtype.type
    if case.family == "quadratic":
        a, b = x
        return np.array([a*a+b, a*b], dtype=x.dtype)
    if case.family == "affine":
        return np.array([[2., -1.], [1., 3.]], dtype=x.dtype) @ x + d(1)
    if case.family == "sigmoid":
        return d(1)/(d(1)+np.exp(-x))
    if case.family == "cubic":
        return x*x*x
    if case.family == "relu":
        return np.maximum(x, d(0))
    for w in case.weights:
        x = np.tanh(w.astype(x.dtype) @ x)
    return x

def analytic(case, x, v):
    """Return J and directional D²f[v,v]. ReLU uses zero convention at kink,
    where a classical Jacobian/second derivative does not exist."""
    d = x.dtype.type
    if case.family == "quadratic":
        a, b = x
        p, q = v
        return np.array([[2*a, 1], [b, a]], dtype=x.dtype), np.array([2*p*p, 2*p*q], dtype=x.dtype)
    if case.family == "affine":
        return np.array([[2., -1.], [1., 3.]], dtype=x.dtype), np.zeros_like(x)
    if case.family == "sigmoid":
        p = forward(case, x)
        a = p*(d(1)-p)
        return np.diag(a), a*(d(1)-d(2)*p)*v*v
    if case.family == "cubic":
        return np.diag(d(3)*x*x), d(6)*x*v*v
    if case.family == "relu":
        return np.diag((x > 0).astype(x.dtype)), np.zeros_like(x)
    j = np.eye(len(x), dtype=x.dtype)
    first, second = v.copy(), np.zeros_like(v)
    for w in case.weights:
        w = w.astype(x.dtype)
        z = w @ x
        t = np.tanh(z)
        a = d(1)-t*t
        b = -d(2)*t*a
        dz = w @ first
        second = b*dz*dz + a*(w @ second)
        first = a*dz
        j = a[:, None]*(w @ j)
        x = t
    return j, second

def slope(eps, errors):
    eps, errors = np.asarray(eps), np.asarray(errors)
    # No logarithm of zero; do not silently drop zero rows from the fit.
    if np.any(errors <= 0) or not np.all(np.isfinite(errors)):
        return None
    return float(np.polyfit(np.log10(eps), np.log10(errors), 1)[0])

def sweep(case, dtype):
    x, v = case.x.astype(dtype), case.v.astype(dtype)
    j, h = analytic(case, x, v)
    f0 = forward(case, x)
    direction = j @ v
    rows = []
    for eps in EPS:
        e = dtype(eps)
        xp = x + e*v
        actual = forward(case, xp) - f0
        pred = e*direction
        error = float(np.linalg.norm(actual-pred))
        error2 = float(np.linalg.norm(actual-pred-dtype(.5)*e*e*h)) if case.family != "relu" else None
        rows.append(dict(case=case.name, family=case.family, dtype=np.dtype(dtype).name,
                         epsilon=float(eps), step_norm=float(np.linalg.norm(xp-x)),
                         e1=error, e2=error2, e1_over_eps2=error/eps**2,
                         curvature_coefficient=float(.5*np.linalg.norm(h)) if case.family != "relu" else None,
                         theoretical_e1=float(np.sqrt(5)*eps**2) if case.family == "quadratic" else None))
    return rows

def write_csv(path, rows):
    # Round only for serialization; full precision retained for all metrics.
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k,v in row.items()})

def summarize(rows):
    result = []
    for case in cases():
        for dtype in DTYPES:
            r = [a for a in rows if a["case"] == case.name and a["dtype"] == np.dtype(dtype).name]
            es = [a["e1"] for a in r]
            e2 = [a["e2"] for a in r]
            fixed = slope(EPS[FIT], es[FIT])
            second = None if e2[0] is None else slope(EPS[FIT], e2[FIT])
            # Affine and exact quadratic E2 have zero analytic remainder; any
            # finite-precision slope is not a truncation order.
            if case.family == "affine":
                fixed = None
            if case.family in ("affine", "quadratic"):
                second = None
            result.append(dict(case=case.name, family=case.family, dtype=np.dtype(dtype).name,
                               p1_fit=fixed, p2_fit=second,
                               e1_at_1e_4=es[3], e2_at_1e_4=e2[3],
                               e1_over_eps2_at_1e_4=r[3]["e1_over_eps2"],
                               coefficient=r[0]["curvature_coefficient"],
                               first_collapsed_step=next((a["epsilon"] for a in r if a["step_norm"] == 0), None)))
    return result

def main():
    OUT.mkdir(exist_ok=True)
    rows = [row for c in cases() for dtype in DTYPES for row in sweep(c, dtype)]
    fits = summarize(rows)
    write_csv(OUT/"sweep.csv", rows)
    write_csv(OUT/"fits.csv", fits)
    networks = [r for r in fits if r["family"] == "tanh" and r["dtype"] == "float64"]
    q = [r for r in rows if r["case"]=="quadratic" and r["dtype"]=="float64"]
    ratios = [q[k]["e1"]/q[k+1]["e1"] for k in range(3)]
    summary = {
        "python": platform.python_version(), "numpy": np.__version__, "platform": platform.system(),
        "cases": len(cases()), "rows": len(rows), "fit_window": [1e-1, 1e-4],
        "quadratic_float64": [{k:r[k] for k in ("epsilon","e1","e2","theoretical_e1","e1_over_eps2")} for r in q[:4]],
        "quadratic_reduction_factors": ratios,
        "quadratic_p1": slope(EPS[FIT],[r["e1"] for r in q[:4]]),
        "tanh_float64": {"count": len(networks), **{k: {"min": float(np.min([r[k] for r in networks])),
            "median": float(np.median([r[k] for r in networks])), "max": float(np.max([r[k] for r in networks]))} for k in ("p1_fit","p2_fit")}},
        "selected_fits": [f for f in fits if f["family"]!="tanh"],
    }
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(json.dumps(summary, indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
