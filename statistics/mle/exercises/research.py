"""Lecture 1 problem set, Level 4: three small research studies on where MLE breaks.

Run from the repository root (CPU, about one minute):
    python statistics/mle/exercises/research.py

R1  Separable logistic regression: the MLE does not exist, yet gradient descent
    converges in *direction* to the hard-margin SVM (reproduces the main claim of
    Soudry et al., JMLR 2018). Ablation: L2 penalty strength.
R2  Which divisor minimises the MSE of a variance estimator? Derive a
    kurtosis-dependent formula and test it on four distributions.
R3  Misspecified MLE: model-based (inverse Fisher) vs sandwich confidence
    intervals for an exponential model fitted to Gamma data.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
SEEDS = [0, 1, 2, 3, 4]


def write_csv(name, rows):
    with open(HERE / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- R1
def separable_data(seed, n=60, margin=0.3):
    rng = np.random.default_rng(seed)
    w_star = np.array([1.0, -0.6]) / np.linalg.norm([1.0, -0.6])
    X = []
    while len(X) < n:
        x = rng.normal(size=2) * 2
        if abs(x @ w_star) > margin:
            X.append(x)
    X = np.array(X)
    y = np.sign(X @ w_star)
    return X, y


def hard_margin_svm(X, y):
    """min ||w||^2  s.t.  y_i w.x_i >= 1   (homogeneous, no intercept)."""
    cons = {"type": "ineq", "fun": lambda w: y * (X @ w) - 1, "jac": lambda w: y[:, None] * X}
    w0 = np.linalg.lstsq(X, y, rcond=None)[0] * 10
    res = optimize.minimize(lambda w: w @ w, w0, jac=lambda w: 2 * w, constraints=[cons], method="SLSQP")
    return res.x


def gd_logistic(X, y, lam, steps, lr=1.0, log_points=None):
    """GD on mean logistic loss + lam/2 ||w||^2, labels in {-1,+1}."""
    w = np.zeros(X.shape[1])
    n = len(y)
    out = {}
    for t in range(1, steps + 1):
        m = y * (X @ w)
        g = -(X.T @ (y * np.exp(-np.logaddexp(0, m)))) / n + lam * w
        w -= lr * g
        if log_points is not None and t in log_points:
            out[t] = w.copy()
    return w, out


def r1(steps=200_000):
    log_points = set(np.unique(np.logspace(1, np.log10(steps), 25).astype(int)))
    rows, curves = [], {}
    for seed in SEEDS:
        X, y = separable_data(seed)
        w_svm = hard_margin_svm(X, y)
        u_svm = w_svm / np.linalg.norm(w_svm)
        for lam in [0.0, 1e-4, 1e-3, 1e-2]:
            w, traj = gd_logistic(X, y, lam, steps, log_points=log_points)
            for t, wt in sorted(traj.items()):
                cos = wt @ u_svm / np.linalg.norm(wt)
                rows.append({"seed": seed, "lambda": lam, "t": t, "norm_w": float(np.linalg.norm(wt)),
                             "angle_gap": float(1 - cos), "min_margin_normalised":
                             float(np.min(y * (X @ wt)) / np.linalg.norm(wt))})
    write_csv("r1_implicit_bias.csv", rows)

    # summary: slope of ||w|| against log t over the last decade (lambda = 0)
    summary = {}
    for lam in [0.0, 1e-4, 1e-3, 1e-2]:
        sel = [r for r in rows if r["lambda"] == lam]
        last_t = max(r["t"] for r in sel)
        fin = [r for r in sel if r["t"] == last_t]
        early = [r for r in sel if r["t"] == min(log_points, key=lambda t: abs(t - 1000))]
        summary[str(lam)] = {
            "final_norm_mean": float(np.mean([r["norm_w"] for r in fin])),
            "final_angle_gap_mean": float(np.mean([r["angle_gap"] for r in fin])),
            "angle_gap_at_t~1000_mean": float(np.mean([r["angle_gap"] for r in early])),
        }
    slopes = []
    for seed in SEEDS:
        sel = sorted([r for r in rows if r["lambda"] == 0.0 and r["seed"] == seed and r["t"] >= steps / 10],
                     key=lambda r: r["t"])
        slopes.append(np.polyfit(np.log([r["t"] for r in sel]), [r["norm_w"] for r in sel], 1)[0])
    summary["norm_vs_log_t_slope_lambda0"] = {"mean": float(np.mean(slopes)), "sd": float(np.std(slopes, ddof=1))}
    # theory: ||w_t|| ~ ||w_svm|| * log t, so slope ~ ||w_svm||
    summary["svm_norm_mean"] = float(np.mean([np.linalg.norm(hard_margin_svm(*separable_data(s))) for s in SEEDS]))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for lam, c in zip([0.0, 1e-4, 1e-3, 1e-2], ["#1f4e79", "#2e86c1", "#e67e22", "#c0392b"]):
        sel = [r for r in rows if r["lambda"] == lam]
        ts = sorted({r["t"] for r in sel})
        nm = [np.mean([r["norm_w"] for r in sel if r["t"] == t]) for t in ts]
        ag = [np.mean([r["angle_gap"] for r in sel if r["t"] == t]) for t in ts]
        ax[0].plot(ts, nm, color=c, label=f"λ={lam:g}")
        ax[1].plot(ts, ag, color=c, label=f"λ={lam:g}")
    ax[0].set(xscale="log", xlabel="GD step t", ylabel="‖w_t‖", title="Norm diverges like log t only when λ=0")
    ax[1].set(xscale="log", yscale="log", xlabel="GD step t", ylabel="1 − cos(w_t, w_SVM)",
              title="Direction → max-margin SVM (λ=0)")
    ax[0].legend(frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "r1_implicit_bias.svg")
    plt.close(fig)
    return summary


# ---------------------------------------------------------------- R2
DISTS = {   # name: (sampler with variance 1, kurtosis kappa = mu4 / sigma^4)
    "uniform": (lambda r, s: r.uniform(-np.sqrt(3), np.sqrt(3), s), 1.8),
    "gaussian": (lambda r, s: r.normal(0, 1, s), 3.0),
    "student_t10": (lambda r, s: r.standard_t(10, s) / np.sqrt(10 / 8), 3 + 6 / (10 - 4)),
    "laplace": (lambda r, s: r.laplace(0, 1 / np.sqrt(2), s), 6.0),
}


def optimal_divisor_theory(n, kappa):
    """argmin_D E[(SS/D - sigma^2)^2] = E[SS^2] / (sigma^2 E[SS])."""
    return (n * n - 2 * n + 3 + (n - 1) * kappa) / n


def r2(reps=400_000):
    rows = []
    for name, (sampler, kappa) in DISTS.items():
        for n in [5, 10, 30]:
            ests, mse = [], {"n-1": [], "n": [], "n+1": [], "D*": []}
            for seed in SEEDS:
                x = sampler(np.random.default_rng(seed), (reps, n))
                ss = np.sum((x - x.mean(axis=1, keepdims=True)) ** 2, axis=1)
                ests.append(np.mean(ss ** 2) / np.mean(ss))
                for k, D in {"n-1": n - 1, "n": n, "n+1": n + 1, "D*": optimal_divisor_theory(n, kappa)}.items():
                    mse[k].append(np.mean((ss / D - 1) ** 2))
            rows.append({"distribution": name, "kurtosis": kappa, "n": n,
                         "D_theory": optimal_divisor_theory(n, kappa),
                         "D_monte_carlo_mean": float(np.mean(ests)), "D_monte_carlo_sd": float(np.std(ests, ddof=1)),
                         **{f"mse_{k}": float(np.mean(v)) for k, v in mse.items()}})
    write_csv("r2_variance_divisor.csv", rows)

    fig, ax = plt.subplots(figsize=(6, 3.8))
    ks = np.linspace(1.5, 7, 100)
    for n, c in zip([5, 10, 30], ["#1f4e79", "#e67e22", "#7d3c98"]):
        ax.plot(ks, [optimal_divisor_theory(n, k) - n for k in ks], color=c, label=f"theory n={n}")
        sel = [r for r in rows if r["n"] == n]
        ax.errorbar([r["kurtosis"] for r in sel], [r["D_monte_carlo_mean"] - n for r in sel],
                    yerr=[2 * r["D_monte_carlo_sd"] for r in sel], fmt="o", color=c, ms=4)
    ax.axhline(0, color="grey", lw=0.8, ls="--")
    ax.text(5.2, -0.3, "D = n  (the MLE)", color="grey", fontsize=8)
    ax.set(xlabel="kurtosis κ", ylabel="MSE-optimal divisor  D* − n",
           title="Optimal variance divisor grows with kurtosis")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "r2_variance_divisor.svg")
    plt.close(fig)
    return rows


# ---------------------------------------------------------------- R3
def r3(reps=20_000):
    z = stats.norm.ppf(0.975)
    rows = []
    for k in [0.5, 1.0, 2.0, 4.0]:
        lam_star = 1 / k                                   # pseudo-true rate: 1 / E[x]
        for n in [20, 100, 1000]:
            cov_naive, cov_sand = [], []
            for seed in SEEDS:
                x = np.random.default_rng(seed).gamma(k, 1.0, (reps, n))
                xbar = x.mean(axis=1)
                lam = 1 / xbar
                se_naive = lam / np.sqrt(n)                # inverse Fisher information
                se_sand = lam ** 2 * x.std(axis=1, ddof=1) / np.sqrt(n)   # A^-1 B A^-1
                cov_naive.append(np.mean(np.abs(lam - lam_star) <= z * se_naive))
                cov_sand.append(np.mean(np.abs(lam - lam_star) <= z * se_sand))
            rows.append({"gamma_shape_k": k, "correctly_specified": k == 1.0, "n": n,
                         "coverage_naive": float(np.mean(cov_naive)), "coverage_naive_sd": float(np.std(cov_naive, ddof=1)),
                         "coverage_sandwich": float(np.mean(cov_sand)), "coverage_sandwich_sd": float(np.std(cov_sand, ddof=1)),
                         "naive_asymptotic_theory": float(2 * stats.norm.cdf(z * np.sqrt(k)) - 1)})
    write_csv("r3_misspecification.csv", rows)

    fig, ax = plt.subplots(figsize=(6, 3.8))
    for n, c in zip([20, 100, 1000], ["#aab7b8", "#5d6d7e", "#1c2833"]):
        sel = [r for r in rows if r["n"] == n]
        ax.plot([r["gamma_shape_k"] for r in sel], [r["coverage_naive"] for r in sel], "o-", color=c,
                label=f"inverse-Fisher n={n}")
        ax.plot([r["gamma_shape_k"] for r in sel], [r["coverage_sandwich"] for r in sel], "s--", color=c,
                label=f"sandwich n={n}")
    ax.axhline(0.95, color="#c0392b", lw=0.8)
    ax.set(xscale="log", xlabel="true Gamma shape k (k=1: model correct)", ylabel="95% CI coverage",
           title="Exponential MLE under misspecification")
    ax.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.legend(frameon=False, fontsize=7, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "r3_misspecification.svg")
    plt.close(fig)
    return rows


def main():
    s1 = r1()
    s2 = r2()
    s3 = r3()
    out = {"R1": s1, "R2": s2, "R3": s3, "seeds": SEEDS,
           "numpy": np.__version__}
    (HERE / "results_level_4.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(s1, indent=1))
    for r in s2:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for r in s3:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
