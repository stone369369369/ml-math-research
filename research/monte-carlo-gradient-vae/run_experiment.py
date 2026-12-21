"""Reproduce the scalar study, ablations and publication figures."""
import csv
import json
import platform
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gradient_variance import run

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
NAMES = ["pathwise", "score", "score_optimal_constant_baseline"]
LABELS = ["Pathwise", "Raw score", "Score + optimal baseline"]
COLORS = ["#007f86", "#c05b38", "#5778a4"]


def write_csv(name, rows):
    with (OUT/name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    result = run()
    result["environment"] = {"python": platform.python_version(), "numpy": np.__version__,
                             "matplotlib": matplotlib.__version__}
    (OUT/"gaussian.json").write_text(json.dumps(result, indent=2)+"\n")
    rows = [{"estimator": k, **result["estimators"][k]} for k in NAMES]
    write_csv("gaussian.csv", rows)
    # Vary the signal-to-scale ratio and retain the same draws for each estimator.
    sweep = []
    for mu in (0., .5, 1., 2., 4.):
        for sigma in (.5, 1., 2.):
            r = run(mu, sigma, 200_000, 42)
            for k in NAMES:
                sweep.append({"mu":mu, "sigma":sigma, "n":200_000, "seed":42,
                              "estimator":k, **r["estimators"][k]})
    write_csv("parameter_sweep.csv", sweep)
    # Independent replicates of the sample-mean estimator; variance should scale as 1/K.
    rng = np.random.default_rng(43)
    budgets = []
    R = 5000
    for k in (1, 4, 16, 64, 256):
        eps = rng.standard_normal((R, k))
        z = 1 + 2*eps
        for name, g in zip(NAMES, [2*z, z*z*eps/2, (z*z-13)*eps/2]):
            est = g.mean(axis=1)
            exact = result["estimators"][name]["theoretical_variance"]/k
            budgets.append({"draws_per_estimate":k, "replicates":R, "seed":43,
                            "estimator":name, "empirical_mean":float(est.mean()),
                            "empirical_variance":float(est.var(ddof=1)),
                            "theoretical_variance":exact,
                            "rmse":float(np.sqrt(np.mean((est-2)**2)))})
    write_csv("sampling_budget.csv", budgets)
    fig, ax = plt.subplots(figsize=(8.2,4.5), layout="constrained")
    x = np.arange(3)
    theoretical = [r["theoretical_variance"] for r in rows]
    empirical = [r["sample_variance"] for r in rows]
    ax.bar(x-.18, theoretical, .36, color="#254c68", label="Analytic")
    bars = ax.bar(x+.18, empirical, .36, color="#73a9a9", label="Monte Carlo")
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set(xticks=x, xticklabels=LABELS, ylabel="Variance of one gradient draw",
           title="Gaussian quadratic objective: μ=1, σ=2")
    ax.set_ylim(0, 88)
    ax.legend(frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"variance_comparison.png", dpi=145)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.8,4.8), layout="constrained")
    for name,label,color in zip(NAMES,LABELS,COLORS):
        b=[row for row in budgets if row["estimator"]==name]
        k=[row["draws_per_estimate"] for row in b]
        ax.loglog(k,[row["theoretical_variance"] for row in b], color=color,
                  label=label)
        ax.loglog(k,[row["empirical_variance"] for row in b], "o", color=color,
                  markersize=5)
    ax.set(xlabel="Independent samples per gradient estimate (K)",
           ylabel="Variance of sample-mean gradient", title="Sampling budget: analytic lines, simulated markers")
    ax.grid(alpha=.2, which="both")
    ax.legend(frameon=False)
    fig.savefig(OUT/"sampling_budget.png", dpi=145)
    plt.close(fig)
    print("Completed scalar comparison, parameter sweep and sampling-budget ablation.")


if __name__ == "__main__":
    main()
