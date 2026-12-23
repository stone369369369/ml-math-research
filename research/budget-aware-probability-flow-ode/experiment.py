"""Controlled probability-flow ODE experiments, with strict score-call budgets."""
import csv
import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SIGMA0 = 0.30
VT = 9.0
U0, UT = np.log(SIGMA0**2), np.log(SIGMA0**2 + VT)
ANGLES = 2 * np.pi * np.arange(8) / 8
TRUE_MEANS = 2.0 * np.stack((np.cos(ANGLES), np.sin(ANGLES)), axis=-1)
SEEDS = (11, 22, 33, 44, 55)
BUDGETS = (16, 32, 64)
METHODS = ("Euler-log", "Heun-var", "Heun-log", "RK4-log",
           "Adaptive-error", "Adaptive-error+uncertainty", "Adaptive-uncertainty")
N, K = 256, 5
TOL = 0.004
UNCERTAINTY_WEIGHT = 3.0
REF_STEPS = 256


def sample_gmm(rng, means, variance, n):
    return means[rng.integers(len(means), size=n)] + np.sqrt(variance) * rng.normal(size=(n, 2))


def posterior_means(rng):
    """Conjugate posterior draws, given three labeled noisy observations per mode."""
    observed = TRUE_MEANS[:, None, :] + SIGMA0 * rng.normal(size=(8, 3, 2))
    prior_var = 25.0
    post_var = 1 / (1 / prior_var + 3 / SIGMA0**2)
    post_mean = post_var * observed.sum(axis=1) / SIGMA0**2
    return post_mean[None, :, :] + np.sqrt(post_var) * rng.normal(size=(K, 8, 2))


class Field:
    """Vectorized K x N x 2 batch; one call costs K member score evaluations."""
    def __init__(self, means):
        self.means = means
        self.calls = 0

    def __call__(self, x, t, coord="log"):
        self.calls += 1
        variance = np.exp(t) if coord == "log" else SIGMA0**2 + t
        delta = x[:, :, None, :] - self.means[:, None, :, :]
        logits = -0.5 * np.sum(delta**2, axis=-1) / variance
        p = np.exp(logits - logits.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        # score = -E[x-mu|x,t]/variance; probability-flow drift = -score / 2.
        drift = 0.5 * np.sum(p[..., None] * delta, axis=2)
        return drift if coord == "log" else drift / variance


def rms(y):
    return float(np.sqrt(np.mean(y**2)))


def solve(x0, means, method, budget, tolerance=TOL, uncertainty_weight=UNCERTAINTY_WEIGHT):
    if budget <= 0:
        raise ValueError("budget must be positive")
    field = Field(means)
    x = np.array(x0, dtype=np.float64, copy=True)
    coord = "var" if method == "Heun-var" else "log"
    t, end = (VT, 0.0) if coord == "var" else (UT, U0)
    stage_cost = 1 if method == "Euler-log" else 4 if method == "RK4-log" else 2
    if budget % stage_cost:
        raise ValueError("budget must be divisible by stage cost")
    nsteps = budget // stage_cost
    uniform_h = (t - end) / nsteps
    h_prev, defect_prev = None, None
    trace = []
    adaptive = method.startswith("Adaptive")
    start = time.perf_counter()
    for i in range(nsteps):
        left = nsteps - i
        rem = t - end
        avg = rem / left
        k1 = field(x, t, coord)
        # Disagreement across fixed posterior members (zero for oracle).
        spread = rms(k1 - k1.mean(axis=0, keepdims=True))
        if left == 1:
            mag = rem
        elif adaptive:
            proposal = avg
            if h_prev is not None and method != "Adaptive-uncertainty":
                proposal = h_prev * np.clip(0.9 * np.sqrt(tolerance / max(defect_prev, 1e-14)), 0.4, 2.0)
            if method != "Adaptive-error":
                proposal /= 1 + uncertainty_weight * spread
            # Reserve at least half the current average for remaining steps.
            mag = float(np.clip(proposal, 0.5 * avg, min(2 * avg, rem - (left - 1) * 0.5 * avg)))
        else:
            mag = uniform_h
        h = -mag
        euler = x + h * k1
        defect = 0.0
        if stage_cost == 1:
            x = euler
        elif stage_cost == 2:
            k2 = field(euler, t + h, coord)
            x_next = x + 0.5 * h * (k1 + k2)
            defect = rms(x_next - euler)
            x = x_next
        else:
            k2 = field(x + h * k1 / 2, t + h / 2, coord)
            k3 = field(x + h * k2 / 2, t + h / 2, coord)
            k4 = field(x + h * k3, t + h, coord)
            x = x + h * (k1 + 2*k2 + 2*k3 + k4) / 6
        trace.append((i, t, mag, defect, spread))
        t += h
        h_prev, defect_prev = mag, defect
    elapsed = time.perf_counter() - start
    assert field.calls == budget and abs(t-end) < 1e-10 and np.isfinite(x).all()
    return x, field.calls, elapsed, trace


def swd(x, y, directions):
    """Empirical sliced W2 with equally sized clouds; includes finite-sample noise."""
    a, b = np.sort(x @ directions.T, axis=0), np.sort(y @ directions.T, axis=0)
    return rms(a-b)


def endpoint_trace_variance(x):
    return np.var(x, axis=0, ddof=1).sum(axis=-1)


def aggregate(rows):
    keys = ("endpoint_rmse", "swd", "moment_error", "mode_tv", "variance_rmse", "variance_relative_rmse", "mean_rmse", "variance_rank", "seconds")
    result = []
    for setting in ("oracle", "ensemble"):
        for method in METHODS:
            for budget in BUDGETS:
                group = [r for r in rows if (r["setting"], r["method"], r["budget"]) == (setting, method, budget)]
                entry = dict(setting=setting, method=method, budget=budget, seeds=len(group), member_nfe=group[0]["member_nfe"], total_nfe=group[0]["total_nfe"])
                for key in keys:
                    v = [r[key] for r in group if r[key] is not None]
                    if v:
                        entry[key+"_mean"] = float(np.mean(v))
                        entry[key+"_sd"] = float(np.std(v, ddof=1))
                result.append(entry)
    return result


def run():
    OUT.mkdir(exist_ok=True)
    rows, checks, traces, snapshots, oracle_refs = [], [], [], {}, []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        xT = sample_gmm(rng, TRUE_MEANS, SIGMA0**2+VT, N)
        target = sample_gmm(rng, TRUE_MEANS, SIGMA0**2, N)
        dirs = rng.normal(size=(32, 2))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        ensemble = posterior_means(rng)
        for setting, means in (("oracle", TRUE_MEANS[None]), ("ensemble", ensemble)):
            start = np.broadcast_to(xT, (len(means), N, 2)).copy()
            ref, _, _, _ = solve(start, means, "RK4-log", 4*REF_STEPS)
            if setting == "oracle":
                oracle_refs.append({"seed":seed,"reference_swd":swd(ref[0],target,dirs)})
            if seed == SEEDS[0]:
                fine, _, _, _ = solve(start, means, "RK4-log", 8*REF_STEPS)
                checks.append({"setting":setting, "reference_refinement_rmse":rms(ref-fine)})
                snapshots[(setting,"reference")] = ref
            for budget in BUDGETS:
                for method in METHODS:
                    x, calls, seconds, trace = solve(start, means, method, budget)
                    r = dict(seed=seed, setting=setting, method=method, budget=budget,
                             member_nfe=calls, total_nfe=calls*len(means), seconds=seconds,
                             endpoint_rmse=rms(x-ref), swd=None, moment_error=None, mode_tv=None,
                             variance_rmse=None, variance_relative_rmse=None, mean_rmse=None, variance_rank=None)
                    if setting == "oracle":
                        r["swd"] = swd(x[0], target, dirs)
                        theoretical_cov = (2.0**2 / 2 + SIGMA0**2) * np.eye(2)
                        r["moment_error"] = float(np.linalg.norm(np.cov(x[0], rowvar=False)-theoretical_cov, "fro"))
                        modes = np.argmin(np.sum((x[0,:,None,:]-TRUE_MEANS[None,:,:])**2,axis=-1),axis=-1)
                        r["mode_tv"] = float(0.5*np.abs(np.bincount(modes,minlength=8)/N-1/8).sum())
                    else:
                        v, vr = endpoint_trace_variance(x), endpoint_trace_variance(ref)
                        r["variance_rmse"] = rms(v-vr)
                        r["variance_relative_rmse"] = rms(v-vr)/max(rms(vr),1e-15)
                        r["mean_rmse"] = rms(x.mean(axis=0)-ref.mean(axis=0))
                        r["variance_rank"] = float(spearmanr(v,vr).statistic)
                    rows.append(r)
                    if seed == SEEDS[0] and budget==32:
                        traces.extend(dict(setting=setting, method=method, step=i, t=t, h=mag, defect=defect, spread=spread)
                                      for i,t,mag,defect,spread in trace)
                        snapshots[(setting,method)] = x
        print("completed seed",seed,flush=True)
    summary = aggregate(rows)
    for filename, items in (("runs.csv",rows), ("summary.csv",summary), ("step_trace.csv",traces)):
        columns = list(dict.fromkeys(k for item in items for k in item))
        with (OUT/filename).open("w", newline="") as f:
            writer = csv.DictWriter(f,fieldnames=columns)
            writer.writeheader(); writer.writerows(items)
    metadata = dict(seeds=SEEDS,budgets=BUDGETS,particles=N,ensemble_members=K,
                    modes=8,sigma0=SIGMA0,terminal_added_variance=VT,reference_steps=REF_STEPS,
                    tolerance=TOL,uncertainty_weight=UNCERTAINTY_WEIGHT,
                    python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                    matplotlib=matplotlib.__version__,platform=platform.platform(),
                    reference_checks=checks,oracle_reference_swd=oracle_refs,
                    metrics="Coordinate RMSE; population trace-of-covariance estimated by sample variance ddof=1.")
    (OUT/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    plot(summary,snapshots,traces)
    print(json.dumps(checks,indent=2))


def plot(summary,snapshots,traces):
    colors = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for i,m in enumerate(METHODS):
        for ax,setting,key in zip(axes,("oracle","oracle","ensemble"),("endpoint_rmse","swd","variance_relative_rmse")):
            ss=[r for r in summary if r["setting"]==setting and r["method"]==m]
            ax.errorbar([s["budget"] for s in ss],[s[key+"_mean"] for s in ss],
                        yerr=[s[key+"_sd"] for s in ss],marker="o",label=m,color=colors(i),capsize=2)
    for ax,title in zip(axes,("Oracle endpoint error","Oracle sampling quality (sliced W2)","Ensemble variance relative RMSE")):
        ax.set(xscale="log",yscale="log",xlabel="Score evaluations per member",title=title,xticks=BUDGETS)
        ax.set_xticklabels(BUDGETS); ax.xaxis.set_minor_locator(plt.NullLocator()); ax.grid(alpha=.25)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=4,fontsize=8)
    fig.suptitle("Five seeds: mean ± sample SD; lower is better",fontsize=12)
    fig.savefig(OUT/"tradeoffs.png",dpi=130); plt.close(fig)
    fig,axes=plt.subplots(1,4,figsize=(11,3),layout="constrained")
    for ax,m in zip(axes,("reference","Heun-var","Heun-log","Adaptive-error+uncertainty")):
        x=snapshots[("oracle",m)][0]
        ax.scatter(x[:,0],x[:,1],s=6,alpha=.6)
        ax.scatter(TRUE_MEANS[:,0],TRUE_MEANS[:,1],marker="+",c="black",s=30)
        ax.set(title=m,aspect="equal",xlim=(-3.4,3.4),ylim=(-3.4,3.4))
    fig.suptitle("Oracle samples, seed 11, matched 32 score evaluations (reference excepted)")
    fig.savefig(OUT/"samples.png",dpi=130); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3.6),layout="constrained")
    for m in ("Heun-log","Adaptive-error","Adaptive-error+uncertainty","Adaptive-uncertainty"):
        ts=[r for r in traces if r["setting"]=="ensemble" and r["method"]==m]
        axes[0].plot([r["t"] for r in ts],[r["h"] for r in ts],".-",label=m)
        axes[1].plot([r["t"] for r in ts],[r["defect"] for r in ts],".-",label=m)
    for ax,yl in zip(axes,("Step length","Euler–Heun defect RMS")):
        ax.set(xlabel="log marginal variance",ylabel=yl); ax.invert_xaxis(); ax.grid(alpha=.25)
    axes[0].legend(fontsize=7)
    fig.savefig(OUT/"controller.png",dpi=130); plt.close(fig)


if __name__ == "__main__":
    run()
