"""Reproduce Experiment 3: Softmax Jacobian spectral analysis (CPU)."""
import csv
import json
import platform
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results"
ATOL = 1e-12
ANCHORS = [1/3, 0.5, 0.75, 0.9, 0.99]
SEEDS = [0, 1, 2, 3, 4]


def softmax(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()


def symmetric_prob(a, k=3):
    if k < 3 or not 1/k <= a < 1:
        raise ValueError("Require K >= 3 and 1/K <= a < 1")
    return np.array([a] + [(1-a)/(k-1)]*(k-1), dtype=np.float64)


def jacobian(s):
    return np.diag(s) - np.outer(s, s)


def jvp(s, v):
    return s * (v - s @ v)


def theory(a, k=3):
    return np.array([0.] + [(1-a)/(k-1)]*(k-2) + [k*a*(1-a)/(k-1)])


def diagnostics(s, expected=None):
    j = jacobian(s)
    ev = np.linalg.eigvalsh(j)
    row_res = np.max(np.abs(j @ np.ones(s.size)))
    trace_err = abs(ev.sum() - (1 - s @ s))
    v = np.linspace(-1, 1, s.size)
    jvp_err = np.max(np.abs(j @ v - jvp(s, v)))
    assert abs(s.sum()-1) < ATOL and np.min(s) > 0
    assert ev[0] >= -ATOL and abs(ev[0]) < ATOL
    assert ev[-1] <= 0.5 + ATOL
    assert row_res < ATOL and trace_err < ATOL and jvp_err < ATOL
    error = None if expected is None else float(np.max(np.abs(ev-expected)))
    if error is not None:
        assert error < ATOL
    return ev, dict(null_residual=float(row_res), trace_error=float(trace_err),
                    jvp_error=float(jvp_err), eigen_error=error)


def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sweep():
    rows = []
    for k in [3, 5, 10, 32]:
        # Dense regular grid stops at 0.999; logarithmic tail probes further.
        levels = sorted(set(np.linspace(1/k, 0.999, 201 if k == 3 else 101).tolist()
                            + [0.5, 0.75, 0.9, 0.99, 0.9999, 0.999999, 0.99999999]))
        for a in levels:
            s = symmetric_prob(a, k)
            ev, d = diagnostics(s, theory(a, k))
            rows.append(dict(k=k, a=a, lambda_zero=ev[0], lambda_min_positive=ev[1],
                             lambda_max=ev[-1], theory_min=theory(a,k)[1],
                             theory_max=theory(a,k)[-1],
                             restricted_condition=ev[-1]/ev[1],
                             trace=ev.sum(), **d))
    return rows


def asymmetry():
    rows = []
    a = 0.75
    for t in np.linspace(0.01, 0.99, 99):
        s = np.array([a, (1-a)*t, (1-a)*(1-t)])
        ev, d = diagnostics(s)
        rows.append(dict(a=a, tail_fraction=t, s1=s[0], s2=s[1], s3=s[2],
                         lambda_zero=ev[0], lambda_min_positive=ev[1],
                         lambda_max=ev[-1], trace=ev.sum(), **d))
    return rows


def random_logits():
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for k in [3, 10, 32]:
            for trial in range(5):
                raw = rng.normal(size=k)
                for scale in [0.1, 1., 5.]:
                    s = softmax(scale*raw)
                    ev, d = diagnostics(s)
                    rows.append(dict(seed=seed, k=k, trial=trial, scale=scale,
                                     dominant_probability=s.max(), lambda_zero=ev[0],
                                     lambda_max=ev[-1], trace=ev.sum(), **d))
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    sweep_rows, asym_rows, random_rows = sweep(), asymmetry(), random_logits()
    anchors = []
    for a in ANCHORS:
        ev, d = diagnostics(symmetric_prob(a), theory(a))
        anchors.append(dict(a=a, lambda1=ev[0], lambda2=ev[1], lambda3=ev[2],
                            theory1=0., theory2=theory(a)[1], theory3=theory(a)[2],
                            **d))
    write_csv("anchors.csv", anchors)
    write_csv("symmetric_sweep.csv", sweep_rows)
    write_csv("asymmetric_tail.csv", asym_rows)
    write_csv("random_logits.csv", random_rows)
    all_rows = sweep_rows + asym_rows + random_rows + anchors
    summary = dict(environment=dict(python=platform.python_version(), numpy=np.__version__,
                                    platform=platform.platform(), dtype="float64"),
                   tolerance=ATOL, anchor_checks=len(anchors),
                   symmetric_cases=len(sweep_rows), asymmetric_cases=len(asym_rows),
                   random_cases=len(random_rows), seeds=SEEDS,
                   max_eigen_error=max(r["eigen_error"] for r in sweep_rows+anchors),
                   max_null_residual=max(r["null_residual"] for r in all_rows),
                   max_trace_error=max(r["trace_error"] for r in all_rows),
                   max_jvp_error=max(r["jvp_error"] for r in all_rows),
                   global_observed_min_eigenvalue=min(r["lambda_zero"] for r in sweep_rows+asym_rows+random_rows),
                   global_observed_max_eigenvalue=max(r["lambda_max"] for r in sweep_rows+asym_rows+random_rows),
                   three_class_peak=max((r for r in sweep_rows if r["k"] == 3),
                                        key=lambda r:r["lambda_max"]),
                   asymmetric_lambda_max_range=[min(r["lambda_max"] for r in asym_rows),
                                                max(r["lambda_max"] for r in asym_rows)],
                   asymmetric_lambda_min_range=[min(r["lambda_min_positive"] for r in asym_rows),
                                                max(r["lambda_min_positive"] for r in asym_rows)])
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
