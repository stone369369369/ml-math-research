"""Reproducible matched-model Neural ODE posterior experiment (CPU, float64)."""
import csv
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.optimize import least_squares

OUT = Path(__file__).resolve().parent / "results"
P = 6
SIGMA = 0.08
LAMBDA = 1.0
TRUE = np.array([-1.2, -0.45, -0.65, 0.15, 0.45, -0.3])
TRAIN = np.array([[0.35, 0.0], [0.75, 0.0], [-0.55, 0.2]])
TEST = np.array([[0.55, -0.15], [-0.7, 0.1], [1.4, 0.0], [-1.5, 0.35]])
SEEDS = list(range(20))
DT = 0.05
N = 80
TRAIN_N = 40
MC = 1024


def features(z):
    x, v = np.moveaxis(z, -1, 0)
    return np.stack((x, v, np.tanh(x), np.tanh(v),
                     np.tanh(2*x+v), np.tanh(x-2*v)), axis=-1)


def rhs(z, theta):
    acceleration = np.sum(features(z)*theta, axis=-1)
    return np.stack((z[..., 1], acceleration), axis=-1)


def tangent(z, s, theta):
    """A*S+B, where A=df/dz and B=df/dtheta."""
    x, v = np.moveaxis(z, -1, 0)
    u, w = np.tanh(2*x+v), np.tanh(x-2*v)
    ax = theta[0] + theta[2]*(1-np.tanh(x)**2) + 2*theta[4]*(1-u*u) + theta[5]*(1-w*w)
    av = theta[1] + theta[3]*(1-np.tanh(v)**2) + theta[4]*(1-u*u) - 2*theta[5]*(1-w*w)
    ds = np.stack((s[..., 1, :],
                   ax[..., None]*s[..., 0, :] + av[..., None]*s[..., 1, :] + features(z)), axis=-2)
    return rhs(z, theta), ds


def solve(theta, initial, n=N, dt=DT, sensitivity=False):
    """RK4; batched weights have shape [draw,1,P], initial [draw,trajectory,2].
    For sensitivity, theta has shape [P], initial [trajectory,2].
    """
    z = initial.copy()
    states = [z.copy()]
    if sensitivity:
        s = np.zeros(z.shape+(P,))
        sens = [s.copy()]
    for _ in range(n):
        if sensitivity:
            k1, l1 = tangent(z, s, theta)
            k2, l2 = tangent(z+dt*k1/2, s+dt*l1/2, theta)
            k3, l3 = tangent(z+dt*k2/2, s+dt*l2/2, theta)
            k4, l4 = tangent(z+dt*k3, s+dt*l3, theta)
            s = s + dt*(l1+2*l2+2*l3+l4)/6
            sens.append(s.copy())
        else:
            k1 = rhs(z, theta)
            k2 = rhs(z+dt*k1/2, theta)
            k3 = rhs(z+dt*k2/2, theta)
            k4 = rhs(z+dt*k3, theta)
        z = z + dt*(k1+2*k2+2*k3+k4)/6
        states.append(z.copy())
    z = np.stack(states, axis=-2)
    if sensitivity:
        return z, np.stack(sens, axis=-3)
    return z


def truth(initial, n=N):
    # Finer solver for data avoids using the identical numerical mesh.
    return solve(TRUE, initial, n*5, DT/5)[..., ::5, :]


def fit(y):
    def residual(theta, jac=False):
        z, s = solve(theta, TRAIN, TRAIN_N, sensitivity=True)
        if jac:
            return np.vstack((s[:, 1:].reshape(-1, P)/SIGMA,
                              np.sqrt(LAMBDA)*np.eye(P)))
        return np.r_[((z[:, 1:]-y)/SIGMA).ravel(), np.sqrt(LAMBDA)*theta]
    sol = least_squares(residual, np.zeros(P), jac=lambda t: residual(t, True),
                        ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=150)
    assert sol.success, sol.message
    j = residual(sol.x, True)
    ggn = j.T@j
    def grad(t):
        return residual(t, True).T@residual(t)
    delta = 1e-4
    eye = np.eye(P)
    h = np.column_stack([(grad(sol.x+delta*e)-grad(sol.x-delta*e))/(2*delta) for e in eye])
    h = (h+h.T)/2
    return sol.x, ggn, h, np.linalg.norm(grad(sol.x)), sol.nfev


def linvar(s, cov):
    return np.maximum(np.einsum("...i,ij,...j->...", s, cov, s), 0)


def metrics(mean, var, clean, observed):
    v = var+SIGMA**2
    latent_err = clean-mean
    obs_err = observed-mean
    return dict(rmse=float(np.sqrt(np.mean(latent_err**2))),
                nll=float(np.mean(0.5*(np.log(2*np.pi*v)+obs_err**2/v))),
                obs_coverage=float(np.mean(np.abs(obs_err)<=1.959963984540054*np.sqrt(v))),
                latent_coverage=float(np.mean(np.abs(latent_err)<=1.959963984540054*np.sqrt(var))),
                obs_width=float(np.mean(2*1.959963984540054*np.sqrt(v))),
                latent_width=float(np.mean(2*1.959963984540054*np.sqrt(var))))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.hashsalt": "neural-ode-laplace"})
    all_rows, diagnostics = [], []
    regions = {"near_in_window": (slice(0, 2), slice(1, TRAIN_N+1)),
               "near_future": (slice(0, 2), slice(TRAIN_N+1, N+1)),
               "far_in_window": (slice(2, 4), slice(1, TRAIN_N+1)),
               "far_future": (slice(2, 4), slice(TRAIN_N+1, N+1))}
    clean = truth(TEST)
    y_train_clean = truth(TRAIN, TRAIN_N)[:, 1:]
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        train_y = y_train_clean + SIGMA*rng.normal(size=y_train_clean.shape)
        obs = clean + SIGMA*rng.normal(size=clean.shape)
        theta, ggn, h, score, nfev = fit(train_y)
        eig = np.linalg.eigvalsh(h)
        cov = np.linalg.solve(ggn, np.eye(P))
        diag = np.diag(1/np.diag(ggn))
        mean, s = solve(theta, TEST, sensitivity=True)
        normals = rng.normal(size=(MC, P))
        draws = theta+normals@np.linalg.cholesky(cov).T
        paths = solve(draws[:, None, :], np.broadcast_to(TEST, (MC,)+TEST.shape))
        assert np.all(np.isfinite(paths))
        pred = {"MAP": (mean, np.zeros_like(mean)),
                "diagonal_GGN_linear": (mean, linvar(s, diag)),
                "full_GGN_linear": (mean, linvar(s, cov)),
                "full_GGN_MC": (paths.mean(axis=0), paths.var(axis=0, ddof=1))}
        if eig[0] > 0:
            exact_cov = np.linalg.solve(h, np.eye(P))
            pred["full_Hessian_linear"] = (mean, linvar(s, exact_cov))
        else:
            raise RuntimeError(f"Seed {seed}: non-positive exact Hessian {eig}")
        finer = solve(theta, TEST, N*2, DT/2)[..., ::2, :]
        diagnostics.append(dict(seed=seed, gradient_norm=score, nfev=nfev,
                                min_exact_eigenvalue=eig[0], min_ggn_eigenvalue=np.linalg.eigvalsh(ggn)[0],
                                ggn_condition=np.linalg.cond(ggn), relative_curvature_difference=np.linalg.norm(h-ggn)/np.linalg.norm(h),
                                max_step_halving_difference=np.max(np.abs(mean-finer)),
                                relative_MC_512_vs_1024_var=np.linalg.norm(paths[:512].var(axis=0,ddof=1)-pred["full_GGN_MC"][1])/np.linalg.norm(pred["full_GGN_MC"][1]),
                                theta_l2_error=np.linalg.norm(theta-TRUE)))
        for name, (m, v) in pred.items():
            for region, k in regions.items():
                all_rows.append(dict(seed=seed, method=name, region=region, **metrics(m[k], v[k], clean[k], obs[k])))
        if seed == 0:
            t = np.arange(N+1)*DT
            fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, layout="constrained")
            for ax, i, c in zip(axes.flat, [0,0,2,2], [0,1,0,1]):
                m, v = pred["full_GGN_linear"]
                ax.plot(t, clean[i,:,c], color="#15263f", label="True state")
                ax.plot(t, mean[i,:,c], color="#b34e33", ls="--", label="MAP")
                ax.fill_between(t,m[i,:,c]-1.96*np.sqrt(v[i,:,c]), m[i,:,c]+1.96*np.sqrt(v[i,:,c]),
                                alpha=.25,color="#197b86",label="Full GGN latent 95%")
                ax.axvline(2,color="0.5",ls=":")
                ax.set_title(f"{'Near' if i==0 else 'Far'} initial state • {'position' if c==0 else 'velocity'}")
                ax.set_xlabel("Time"); ax.set_ylabel("State")
            axes[0,0].legend(fontsize=8)
            fig.suptitle("Held-out trajectories and parameter uncertainty | seed 0")
            fig.savefig(OUT/"trajectories.svg", metadata={"Date": None})
            plt.close(fig)
            np.savetxt(OUT/"seed0_covariance.csv", cov, delimiter=",")
    write_csv(OUT/"metrics.csv", all_rows)
    write_csv(OUT/"diagnostics.csv", diagnostics)
    summary = []
    for name in pred:
        for region in regions:
            group = [r for r in all_rows if r["method"]==name and r["region"]==region]
            row = dict(method=name, region=region, seeds=len(group))
            for key in metrics(np.array([0.]),np.array([1.]),np.array([0.]),np.array([0.])):
                vals = np.array([r[key] for r in group])
                row[key+"_mean"] = vals.mean()
                row[key+"_sd"] = vals.std(ddof=1)
            summary.append(row)
    write_csv(OUT/"summary.csv", summary)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.0), layout="constrained")
    methods = list(pred); colors = ["#68798e","#de9b4e","#197b86","#5693c7","#8059a6"]
    xx = np.arange(len(regions))
    for i, (name, color) in enumerate(zip(methods, colors)):
        group = [r for r in summary if r["method"]==name]
        offset = (i-2)*.15
        for ax, key in zip(axes, ["obs_coverage", "nll"]):
            ax.bar(xx+offset, [r[key+"_mean"] for r in group], width=.14, color=color,
                   label=name.replace("_"," "))
            ax.set_xticks(xx, ["Near\n0–2","Near\n2–4","Far\n0–2","Far\n2–4"])
    axes[0].axhline(.95,ls="--",color="black",lw=1,label="Nominal 95%")
    axes[0].set_ylabel("Observed pointwise coverage"); axes[0].set_ylim(0,1.05)
    axes[1].set_ylabel("Gaussian marginal NLL (lower is better)")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, loc="outside lower center", ncol=3)
    fig.suptitle("Calibration and predictive score | means over 20 noise seeds")
    fig.savefig(OUT/"calibration.svg",metadata={"Date":None})
    plt.close(fig)
    (OUT/"environment.json").write_text(json.dumps(dict(python=platform.python_version(), numpy=np.__version__,
        scipy=scipy.__version__, matplotlib=matplotlib.__version__, seeds=SEEDS, dt=DT, truth_dt=DT/5,
        samples=MC, sigma=SIGMA, prior_precision=LAMBDA, train_initial=TRAIN.tolist(), test_initial=TEST.tolist(),
        truth_weights=TRUE.tolist(), train_steps=TRAIN_N, test_steps=N),indent=2)+"\n")
    print("Completed", len(all_rows), "method/region/seed evaluations.")
    print("Max gradient norm", max(r["gradient_norm"] for r in diagnostics))
    print("Min exact Hessian eigenvalue", min(r["min_exact_eigenvalue"] for r in diagnostics))


if __name__ == "__main__":
    run()
