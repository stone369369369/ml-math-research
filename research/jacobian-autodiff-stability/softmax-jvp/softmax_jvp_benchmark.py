"""Explicit vs matrix-free Softmax JVP (CPU float64).

Run: python softmax_jvp_benchmark.py
Requires numpy and torch. Writes CSV; dense calculations are capped at K=4000.
Traced peak allocations are not process RSS or native allocator high-water marks.
"""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import csv
import platform
import time
import tracemalloc
from pathlib import Path

import numpy as np
import torch

def softmax(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()

def softmax_jacobian(z):
    s = softmax(z)
    return np.diag(s) - np.outer(s, s)

def dense_jvp(z, v):
    return softmax_jacobian(z) @ v

def softmax_jvp(z, v):
    s = softmax(z)
    return s * (v - np.dot(s, v))

def traced_peak(fn):
    """Additional traced allocations; excludes the already allocated inputs."""
    tracemalloc.start()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

def relative_l2(a, b):
    return float(np.linalg.norm(a - b) /
                 max(np.linalg.norm(a), np.finfo(np.float64).tiny))

def summarize(samples):
    if not samples:
        return "", ""
    return float(np.median(samples)), float(np.quantile(samples, .75) - np.quantile(samples, .25))

def benchmark(dimensions, trials, repeats, seed, dense_max):
    rng = np.random.default_rng(seed)
    rows = []
    for k in dimensions:
        dense_times, free_times = [], []
        dense_peaks, free_peaks, errors, torch_errors = [], [], [], []
        for trial in range(trials):
            z = rng.normal(size=k)
            v = rng.normal(size=k)
            d = lambda: dense_jvp(z, v)
            f = lambda: softmax_jvp(z, v)
            q = f()
            _, jt = torch.func.jvp(
                lambda x: torch.softmax(x, dim=0),
                (torch.from_numpy(z),), (torch.from_numpy(v),)
            )
            torch_errors.append(float(np.max(np.abs(q - jt.numpy()))))
            np.testing.assert_allclose(q, jt.numpy(), rtol=1e-8, atol=1e-12)
            np.testing.assert_allclose(q.sum(), 0, atol=1e-12)
            if k <= dense_max:
                r = d()
                errors.append(relative_l2(r, q))
                np.testing.assert_allclose(r, q, rtol=1e-8, atol=1e-12)
                dense_peaks.append(traced_peak(d))
            free_peaks.append(traced_peak(f))
            for _ in range(3):
                f()
                if k <= dense_max:
                    d()
            for i in range(repeats):
                methods = [(f, free_times)]
                if k <= dense_max:
                    methods = [(d, dense_times), (f, free_times)]
                    if i % 2:
                        methods.reverse()
                for fn, times in methods:
                    start = time.perf_counter_ns()
                    fn()
                    times.append((time.perf_counter_ns() - start) / 1000)
        dm, di = summarize(dense_times)
        fm, fi = summarize(free_times)
        row = dict(K=k, trials=trials, repeats_per_trial=repeats, seed=seed,
                   dense_median_us=dm, dense_iqr_us=di,
                   free_median_us=fm, free_iqr_us=fi,
                   speedup=(dm / fm if dense_times else ""),
                   max_relative_l2_error=max(errors) if errors else "",
                   dense_peak_traced_bytes=max(dense_peaks) if dense_peaks else "",
                   free_peak_traced_bytes=max(free_peaks),
                   max_torch_abs_error=max(torch_errors),
                   theoretical_dense_bytes=8 * k * k, theoretical_one_vector_bytes=8 * k)
        rows.append(row)
        print(row, flush=True)
    return rows

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("softmax_jvp_results.csv"))
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dense-max", type=int, default=4000)
    args = p.parse_args()
    if args.trials <= 0 or args.repeats <= 0 or not 0 <= args.dense_max <= 4000:
        p.error("Positive trials/repeats required; dense-max must be 0..4000.")
    torch.set_num_threads(1)
    print(f"Python={platform.python_version()} NumPy={np.__version__} PyTorch={torch.__version__}; CPU; threads=1")
    rows = benchmark([100, 500, 1000, 2000, 4000, 10000, 50000, 100000],
                     args.trials, args.repeats, args.seed, args.dense_max)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.output}")

if __name__ == "__main__":
    main()
