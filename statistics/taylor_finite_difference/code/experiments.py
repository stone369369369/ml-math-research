"""
Section 9 of README — experiments. Produces figures/ and results.json.
Run:  python experiments.py
"""
import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import taylor_fd as T

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3})
C = {"fwd": "#3266ad", "cen": "#d1495b", "sec": "#2e933c", "th": "#777777"}
R = {}


def slope(xs, ys):
    return float(np.polyfit(np.log10(xs), np.log10(ys), 1)[0])


# =====================================================================
# E1  Truncation vs rounding error: the V-shaped curve
# =====================================================================
x0 = 1.0
hs = np.logspace(-16, 0, 321)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
R["E1"] = {}
for ax, dtype, u in [(axes[0], np.float64, T.U64), (axes[1], np.float32, T.U32)]:
    f = lambda x: np.exp(dtype(x)).astype(dtype)
    xd = dtype(x0)
    errs = {}
    for key, fn in [("fwd", T.forward_diff), ("cen", T.central_diff), ("sec", T.second_diff)]:
        e = []
        for h in hs:
            hd = dtype(h)
            hd = dtype((xd + hd) - xd)          # make h exactly representable
            if hd == 0:
                e.append(np.nan); continue
            e.append(abs(float(fn(f, xd, hd)) - math.e))
        errs[key] = np.array(e)
    name = np.dtype(dtype).name
    hf, Ef = T.optimal_h_forward(math.e, math.e, u)
    hc, Ec = T.optimal_h_central(math.e, math.e, u)
    ax.loglog(hs, errs["fwd"], ".", ms=2.5, color=C["fwd"], label="forward  $D_h^+$")
    ax.loglog(hs, errs["cen"], ".", ms=2.5, color=C["cen"], label="central  $D_h^0$")
    ax.loglog(hs, errs["sec"], ".", ms=2.5, color=C["sec"], label="2nd diff $D_h^2$ (vs $f''$)")
    ax.loglog(hs, T.total_error_forward(hs, math.e, math.e, u), "--", color=C["fwd"], lw=1)
    ax.loglog(hs, T.total_error_central(hs, math.e, math.e, u), "--", color=C["cen"], lw=1)
    ax.axvline(hf, color=C["fwd"], lw=0.6, ls=":")
    ax.axvline(hc, color=C["cen"], lw=0.6, ls=":")
    ax.set_title(f"{name}: error of finite differences of $e^x$ at $x=1$")
    ax.set_xlabel("step h")
    ax.set_ylim(1e-13, 1e3)
    res = {"theory_h_fwd": hf, "theory_E_fwd": Ef, "theory_h_cen": hc, "theory_E_cen": Ec}
    for key in errs:
        i = int(np.nanargmin(errs[key]))
        res[f"emp_h_{key}"] = float(hs[i]); res[f"emp_E_{key}"] = float(errs[key][i])
    # slopes in the truncation-dominated window
    if dtype is np.float64:
        m = (hs >= 1e-3) & (hs <= 1e-1)
        res["slope_trunc_fwd"] = slope(hs[m], errs["fwd"][m])
        res["slope_trunc_cen"] = slope(hs[m], errs["cen"][m])
        res["slope_trunc_sec"] = slope(hs[m], errs["sec"][m])
        m = (hs >= 1e-14) & (hs <= 1e-11)
        res["slope_round_fwd"] = slope(hs[m], errs["fwd"][m])
        res["slope_round_cen"] = slope(hs[m], errs["cen"][m])
    R["E1"][name] = res
axes[0].set_ylabel("|error|")
axes[1].legend(loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig1_error_vs_h.png"))
plt.close(fig)

# =====================================================================
# E2  Gradient checking a two-layer MLP: tanh vs ReLU
# =====================================================================
rng = np.random.default_rng(1)
X = rng.normal(size=(16, 4))
Y = rng.integers(0, 3, 16)
hs2 = np.logspace(-10, -1, 37)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
R["E2"] = {}
for act, col in [("tanh", C["fwd"]), ("relu", C["cen"])]:
    net = T.MLP(4, 8, 3, act)
    th = net.init(np.random.default_rng(2))
    ga = net.grad(th, X, Y)
    errs = [T.relative_error(ga, T.numerical_grad(lambda t: net.loss(t, X, Y), th, h)) for h in hs2]
    axes[0].loglog(hs2, errs, "o-", ms=3, color=col, label=act)
    R["E2"][f"{act}_curve"] = {f"{h:.1e}": float(e) for h, e in zip(hs2, errs)}
    R["E2"][f"{act}_kink_distance"] = net.kink_distance(th, X)
axes[0].axvline(R["E2"]["relu_kink_distance"], color=C["cen"], ls=":", lw=1)
axes[0].axhline(1e-7, color=C["th"], ls="--", lw=0.8)
axes[0].set_xlabel("step h"); axes[0].set_ylabel("relative error  r")
axes[0].set_title("Gradient check vs h (one fixed init)")
axes[0].legend()

# 300 random initialisations at h = 1e-3 and h = 1e-5
for act, col in [("tanh", C["fwd"]), ("relu", C["cen"])]:
    net = T.MLP(4, 8, 3, act)
    out = {}
    for h in [1e-3, 1e-5]:
        dist, err = [], []
        for s in range(300):
            th = net.init(np.random.default_rng(100 + s))
            dist.append(net.kink_distance(th, X))
            err.append(T.relative_error(net.grad(th, X, Y),
                                        T.numerical_grad(lambda t: net.loss(t, X, Y), th, h)))
        dist, err = np.array(dist), np.array(err)
        out[f"h={h:.0e}"] = {"median": float(np.median(err)), "max": float(err.max()),
                             "frac_gt_1e-6": float(np.mean(err > 1e-6))}
        if act == "relu":
            out[f"h={h:.0e}"]["frac_kink_within_h"] = float(np.mean(dist < h))
            out[f"h={h:.0e}"]["frac_gt_1e-6_given_kink_within_h"] = (
                float(np.mean(err[dist < h] > 1e-6)) if np.any(dist < h) else None)
            out[f"h={h:.0e}"]["frac_gt_1e-6_given_no_kink"] = float(np.mean(err[dist >= h] > 1e-6))
            if h == 1e-3:
                axes[1].loglog(dist / h, err, ".", ms=4, color=col, alpha=0.7, label="ReLU, h=1e-3")
        if act == "tanh" and h == 1e-3:
            axes[1].loglog(dist / h, err, ".", ms=4, color=col, alpha=0.7, label="tanh, h=1e-3")
    R["E2"][f"{act}_300_inits"] = out
axes[1].axvline(1.0, color=C["th"], ls=":", lw=1)
axes[1].set_xlabel("(min |pre-activation|) / h")
axes[1].set_ylabel("relative error r")
axes[1].set_title("300 random inits: failures sit left of 1")
axes[1].legend()
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig2_gradcheck_mlp.png"))
plt.close(fig)

# =====================================================================
# E3  Prediction error of local models on Rosenbrock
# =====================================================================
x = np.array([-1.2, 1.0])
f0, g, H = T.rosenbrock(x), T.rosenbrock_grad(x), T.rosenbrock_hess(x)
rng = np.random.default_rng(3)
d = rng.normal(size=2); d /= np.linalg.norm(d)
ts = np.logspace(-4, 0, 41)
e1 = np.array([abs(T.rosenbrock(x + t * d) - T.linear_model(f0, g, t * d)) for t in ts])
e2 = np.array([abs(T.rosenbrock(x + t * d) - T.quadratic_model(f0, g, H, t * d)) for t in ts])
Deltas = np.logspace(-4, 0, 41)
one_minus_rho = []
for D in Deltas:
    p = T.tr_subproblem_exact(g, H, D)
    r, _, _ = T.rho_ratio(T.rosenbrock, x, p, f0, g, H)
    one_minus_rho.append(abs(1 - r))
one_minus_rho = np.array(one_minus_rho)
m = ts <= 1e-2
R["E3"] = {"x": x.tolist(), "direction": d.tolist(),
           "slope_linear_err": slope(ts[m], e1[m]), "slope_quad_err": slope(ts[m], e2[m]),
           "slope_1_minus_rho": slope(Deltas[m], one_minus_rho[m]),
           "rho_at_Delta": {}}
for D in [1e-4, 1e-3, 1e-2, 1e-1, 3e-1, 1.0]:
    p = T.tr_subproblem_exact(g, H, D)
    r, a, pr = T.rho_ratio(T.rosenbrock, x, p, f0, g, H)
    R["E3"]["rho_at_Delta"][f"{D:g}"] = {"rho": float(r), "ared": float(a), "pred": float(pr)}

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].loglog(ts, e1, "o", ms=3, color=C["fwd"], label=r"$|f - m_1|$ (linear)")
axes[0].loglog(ts, e2, "o", ms=3, color=C["cen"], label=r"$|f - m_2|$ (quadratic)")
axes[0].loglog(ts, e1[0] * (ts / ts[0]) ** 2, "--", color=C["fwd"], lw=0.8, label="slope 2")
axes[0].loglog(ts, e2[0] * (ts / ts[0]) ** 3, "--", color=C["cen"], lw=0.8, label="slope 3")
axes[0].set_xlabel(r"$\|p\|$"); axes[0].set_ylabel("prediction error")
axes[0].set_title("Rosenbrock at (-1.2, 1): local model error")
axes[0].legend(fontsize=8)
axes[1].loglog(Deltas, one_minus_rho, "o", ms=3, color=C["sec"], label=r"$|1-\rho|$")
axes[1].loglog(Deltas, one_minus_rho[0] * (Deltas / Deltas[0]) ** 2, "--", color=C["sec"], lw=0.8,
               label="slope 2")
axes[1].set_xlabel(r"trust radius $\Delta$"); axes[1].set_ylabel(r"$|1-\rho|$")
axes[1].set_title(r"$\rho \to 1$ as $\Delta \to 0$")
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig3_model_error_rho.png"))
plt.close(fig)

# =====================================================================
# E4  Trust-region optimisation: exact subproblem vs Cauchy point
# =====================================================================
x0 = np.array([-1.2, 1.0])
runs = {}
for solver, it in [("exact", 500), ("cauchy", 20000)]:
    xs, hist = T.trust_region(T.rosenbrock, T.rosenbrock_grad, T.rosenbrock_hess, x0,
                              Delta0=1.0, Delta_max=10.0, eta=0.1, solver=solver,
                              tol=1e-8, maxiter=it)
    rho = np.array(hist["rho"])
    runs[solver] = hist
    R.setdefault("E4", {})[solver] = {
        "iterations": len(hist["rho"]), "x_final": xs.tolist(),
        "f_final": float(hist["f"][-1]), "grad_norm_final": float(np.linalg.norm(T.rosenbrock_grad(xs))),
        "rejected_steps": int(np.sum(rho <= 0.1)),
        "frac_rho_gt_0.75": float(np.mean(rho > 0.75)),
        "median_rho": float(np.median(rho)),
    }

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
gx, gy = np.meshgrid(np.linspace(-1.6, 1.4, 300), np.linspace(-0.6, 1.6, 300))
Z = (1 - gx) ** 2 + 100 * (gy - gx ** 2) ** 2
axes[0].contour(gx, gy, np.log10(Z + 1e-3), 25, cmap="Greys", linewidths=0.5)
for solver, col in [("exact", C["cen"]), ("cauchy", C["fwd"])]:
    xsp = runs[solver]["x"]
    axes[0].plot(xsp[:, 0], xsp[:, 1], "-", color=col, lw=1, ms=2,
                 label=f"{solver} ({R['E4'][solver]['iterations']} it)")
axes[0].plot(1, 1, "k*", ms=8)
axes[0].set_title("Trajectories on Rosenbrock"); axes[0].legend(fontsize=8)
for solver, col in [("exact", C["cen"]), ("cauchy", C["fwd"])]:
    axes[1].semilogy(np.maximum(runs[solver]["f"], 1e-30), color=col, label=solver)
axes[1].set_xscale("log"); axes[1].set_xlabel("iteration"); axes[1].set_ylabel("f(x_k)")
axes[1].set_title("Objective"); axes[1].legend(fontsize=8)
h = runs["exact"]
k = np.arange(len(h["rho"]))
axes[2].plot(k, np.clip(h["rho"], -1, 2), "o-", ms=3, color=C["sec"], label=r"$\rho_k$")
axes[2].axhline(0.25, color=C["th"], ls=":", lw=0.8); axes[2].axhline(0.75, color=C["th"], ls=":", lw=0.8)
ax2 = axes[2].twinx()
ax2.semilogy(k, h["Delta"], "s--", ms=2.5, color=C["fwd"], label=r"$\Delta_k$")
ax2.set_ylabel(r"$\Delta_k$"); ax2.grid(False)
axes[2].set_xlabel("iteration"); axes[2].set_ylabel(r"$\rho_k$ (clipped to [-1,2])")
axes[2].set_title(r"Exact TR: $\rho_k$ and $\Delta_k$")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig4_trust_region.png"))
plt.close(fig)

with open(os.path.join(HERE, "..", "results.json"), "w") as fh:
    json.dump(R, fh, indent=2, default=float)
print(json.dumps(R, indent=2, default=float))
