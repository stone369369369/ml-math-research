"""Experiment 04: attention Jacobian spectrum, HVPs, gradient stability and curvature-aware optimization.

E1  Softmax Jacobian spectrum versus logit scale (Theorem 1 checks).
E2  Self-attention input-Jacobian spectrum versus key dimension, with and without 1/sqrt(d_k).
E3  Hessian-vector product accuracy (finite differences versus autograd) and Lanczos convergence.
E4  Full-batch training of an attention classifier: fixed-step GD, curvature-aware GD and Adam.

Run from this directory:  python experiment.py          (full study, writes CSV/JSON/SVG)
                          python experiment.py --quick  (smoke test, writes nothing)
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from torch.func import jacrev

import numpy_impl as npi
import torch_impl as ti

ROOT = Path(__file__).resolve().parent
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
DIVERGENCE_FACTOR = 1e3  # a run is declared divergent once L_t > 1e3 L_0 or L_t is non-finite


def write_csv(name, rows):
    with (ROOT / name).open('w', newline='') as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=fields, restval='')
        w.writeheader()
        w.writerows(rows)


def entropy_ratio(A):
    """Mean row entropy divided by log n (1 = uniform attention, 0 = one-hot)."""
    H = -np.sum(A * np.log(np.clip(A, 1e-300, None)), axis=1)
    return float(np.mean(H) / np.log(A.shape[1]))


# ---------------------------------------------------------------------------
def e1_softmax_spectrum(draws):
    rows, tol = [], 1e-12
    rng = np.random.default_rng(1)
    for n in (2, 4, 8, 16, 64):
        for beta in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
            lmax, amax, a2, viol = [], [], [], dict(psd=0, null=0, trace=0, upper=0, lower=0)
            for _ in range(draws):
                a = npi.softmax(beta * rng.normal(size=n))
                J = npi.softmax_jacobian(a)
                ev = np.linalg.eigvalsh(J)
                viol['psd'] += ev[0] < -tol
                viol['null'] += np.linalg.norm(J @ np.ones(n)) > tol
                viol['trace'] += abs(np.trace(J) - (1 - a @ a)) > tol
                viol['upper'] += ev[-1] > npi.theorem1_upper_bound(a) + tol
                viol['lower'] += ev[-1] < npi.theorem1_lower_bound(a) - tol
                lmax.append(ev[-1]); amax.append(a.max()); a2.append(npi.theorem1_lower_bound(a))
            rows.append(dict(n=n, beta=beta, draws=draws, mean_lambda_max=np.mean(lmax),
                             max_lambda_max=np.max(lmax), mean_max_weight=np.mean(amax),
                             mean_second_weight=np.mean(a2),
                             **{f'violations_{k}': int(v) for k, v in viol.items()}))
    return rows


# ---------------------------------------------------------------------------
def e2_attention_jacobian(seeds):
    rows = []
    n, d, dv = 8, 16, 8
    for dk in (4, 16, 64):
        for scaled in (True, False):
            for seed in range(seeds):
                rng = np.random.default_rng(1000 + seed)
                X = rng.normal(size=(n, d))
                WQ, WK = (rng.normal(size=(d, dk)) / np.sqrt(d) for _ in range(2))
                WV = rng.normal(size=(d, dv)) / np.sqrt(d)
                _, cache = npi.attention_forward(X, WQ, WK, WV, scale=scaled)
                J = npi.attention_input_jacobian(cache)
                Jv = npi.attention_value_path_jacobian(cache)
                sv = np.linalg.svd(J, compute_uv=False)
                bound, _, _, rho = npi.jacobian_upper_bound(cache)
                tW = [torch.tensor(w) for w in (WQ, WK, WV)]
                Ja = jacrev(lambda x: ti.attention(x, *tW, scale=scaled).reshape(-1))(torch.tensor(X))
                rows.append(dict(
                    d_k=dk, scaled=scaled, seed=seed,
                    logit_sd=float(cache['S'].std()),
                    attention_entropy_ratio=entropy_ratio(cache['A']),
                    mean_row_softmax_lambda_max=float(np.mean([npi.softmax_jacobian_eigs(a)[-1] for a in cache['A']])),
                    rho_max=rho,
                    jacobian_sigma_max=float(sv[0]),
                    jacobian_stable_rank=float(np.sum(sv ** 2) / sv[0] ** 2),
                    value_path_sigma_max=float(np.linalg.norm(Jv, 2)),
                    score_path_sigma_max=float(np.linalg.norm(J - Jv, 2)),
                    bound=bound, bound_ratio=bound / float(sv[0]),
                    autograd_max_abs_error=float(np.max(np.abs(J - Ja.reshape(J.shape).numpy())))))
    return rows


def summarize(rows, keys, metrics):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for g, rs in groups.items():
        rec = dict(zip(keys, g))
        rec['n'] = len(rs)
        for m in metrics:
            v = np.array([r[m] for r in rs], dtype=float)
            ok = v[np.isfinite(v)]  # diverged runs (inf/nan) are counted, not averaged
            rec[m + '_mean'] = float(ok.mean()) if len(ok) else float('nan')
            rec[m + '_sd'] = float(ok.std(ddof=1)) if len(ok) > 1 else float('nan')
            if len(ok) < len(v):
                rec[m + '_nonfinite'] = int(len(v) - len(ok))
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
def make_classification(seed, N, n=8, d=8, dk=4, dv=4, C=2, teacher_scale=2.0, flip=0.05, N_test=0):
    """Teacher-student task: labels from a random attention classifier, with label noise."""
    rng = np.random.default_rng(seed)
    shapes = npi.param_shapes(d, dk, dv, C)
    dim = sum(math.prod(s) for _, s in shapes)
    teacher = torch.tensor(rng.normal(size=dim) * teacher_scale)

    def sample(m):
        X = torch.tensor(rng.normal(size=(m, n, d)))
        y = ti.classifier_logits(teacher, X, shapes).argmax(1)
        noise = torch.tensor(rng.random(m) < flip)
        return X, torch.where(noise, 1 - y if C == 2 else (y + 1) % C, y)

    X, y = sample(N)
    Xt, yt = sample(N_test) if N_test else (None, None)
    theta0 = torch.tensor(rng.normal(size=dim) / np.sqrt(d))
    return shapes, X, y, Xt, yt, theta0


def e3_hvp(seeds):
    rows_h, rows_l = [], []
    for seed in range(seeds):
        shapes, X, y, _, _, theta0 = make_classification(200 + seed, N=32, C=3)
        Xn, yn = X.numpy(), y.numpy()
        theta = theta0.numpy()
        f = lambda th: ti.classifier_loss(th, X, y, shapes)
        dim = theta.size
        rng = np.random.default_rng(300 + seed)
        v = rng.normal(size=dim); v /= np.linalg.norm(v)
        ref = ti.hvp(f, torch.tensor(theta), torch.tensor(v)).numpy()
        gfun = lambda th: npi.classifier_loss_grad(th, Xn, yn, shapes)[1]
        g0 = gfun(theta)
        for h in np.logspace(-1, -9, 9):
            cd = npi.central_difference_hvp(gfun, theta, v, h)
            fd = (gfun(theta + h * v) - g0) / h
            nr = np.linalg.norm(ref)
            rows_h.append(dict(seed=seed, h=float(h), central_rel_error=float(np.linalg.norm(cd - ref) / nr),
                               forward_rel_error=float(np.linalg.norm(fd - ref) / nr)))
        H = torch.autograd.functional.hessian(f, torch.tensor(theta)).numpy()
        ev = np.linalg.eigvalsh(H)
        mv = lambda u: ti.hvp(f, torch.tensor(theta), torch.tensor(u)).numpy()
        for m in (5, 10, 20, 40):
            ritz, res = npi.lanczos(mv, dim, m, np.random.default_rng(400 + seed))
            rows_l.append(dict(seed=seed, steps=m, dim=dim, true_lambda_max=float(ev[-1]),
                               true_lambda_min=float(ev[0]), negative_fraction=float(np.mean(ev < -1e-10)),
                               ritz_max=float(ritz[-1]), abs_error=float(abs(ritz[-1] - ev[-1])),
                               rel_error=float(abs(ritz[-1] - ev[-1]) / ev[-1]), ritz_residual=float(res[-1]),
                               power_iteration=float(npi.power_iteration(mv, dim, m, np.random.default_rng(400 + seed)))))
    return rows_h, rows_l


# ---------------------------------------------------------------------------
def sharpness(f, theta, steps, seed):
    ritz, _ = npi.lanczos(lambda u: ti.hvp(f, theta, torch.tensor(u)).numpy(), theta.numel(), steps,
                          np.random.default_rng(seed))
    return float(ritz[-1])


def train(method, f, theta0, T, lanczos_every, lanczos_steps, seed, eta_cap):
    theta = theta0.clone()
    losses, sharp, etas, hvps = [], [], [], 0
    adam = None
    if method['kind'] == 'adam':
        p = theta.clone().requires_grad_(True)
        adam = torch.optim.Adam([p], lr=method['lr'])
    eta = method.get('eta')
    for t in range(T + 1):
        L, g = ti.grad(f, theta)
        losses.append(L)
        if not (math.isfinite(L) and torch.isfinite(g).all()) or L > DIVERGENCE_FACTOR * losses[0]:
            losses[-1] = float('inf')  # divergence rule (Section 9): stop before curvature estimation
            break
        if t % lanczos_every == 0:
            lam = sharpness(f, theta, lanczos_steps, seed * 100000 + t)
            hvps += lanczos_steps
            sharp.append((t, lam))
            if method['kind'] == 'curvature':
                eta = min(method['c'] / lam, eta_cap) if lam > 0 else eta_cap
        etas.append(eta if eta is not None else float('nan'))
        if t == T:
            break
        if adam is None:
            theta = theta - eta * g
        else:
            adam.zero_grad(); p.grad = g.clone(); adam.step(); theta = p.detach().clone()
    return theta, losses, sharp, etas, hvps


def e4_optimization(seeds, T, every=10, lanczos_steps=10):
    methods = [dict(name='GD eta=0.1', kind='gd', eta=0.1), dict(name='GD eta=1', kind='gd', eta=1.0),
               dict(name='GD eta=4', kind='gd', eta=4.0), dict(name='GD eta=8', kind='gd', eta=8.0),
               dict(name='Curvature-aware GD', kind='curvature', c=1.0),
               dict(name='Adam lr=0.01', kind='adam', lr=0.01)]
    rows, traces = [], []
    for seed in range(seeds):
        shapes, X, y, Xt, yt, theta0 = make_classification(500 + seed, N=256, N_test=2048)
        f = lambda th: ti.classifier_loss(th, X, y, shapes)
        for m in methods:
            t0 = time.perf_counter()
            theta, losses, sharp, etas, hvps = train(m, f, theta0, T, every, lanczos_steps, seed, eta_cap=10.0)
            wall = time.perf_counter() - t0
            L = np.array(losses)
            finite = np.isfinite(L).all()
            with np.errstate(invalid='ignore'):
                inc = np.diff(L) > 1e-10 * np.abs(L[:-1])
            with torch.no_grad():
                acc = float((ti.classifier_logits(theta, Xt, shapes).argmax(1) == yt).double().mean()) if finite else float('nan')
                tr_acc = float((ti.classifier_logits(theta, X, shapes).argmax(1) == y).double().mean()) if finite else float('nan')
            final_sharp = sharp[-1][1]
            rows.append(dict(seed=seed, method=m['name'], final_train_loss=float(L[-1]), initial_loss=float(L[0]),
                             train_accuracy=tr_acc, test_accuracy=acc, loss_increases=int(inc.sum()),
                             max_loss_ratio=float(np.max(L[1:] / L[:-1])) if finite else float('inf'),
                             diverged=int(not finite or L[-1] > L[0]), steps_completed=len(L) - 1,
                             final_sharpness=final_sharp, max_sharpness=float(max(s for _, s in sharp)),
                             mean_step=float(np.mean(etas)) if m['kind'] != 'adam' else float('nan'), final_step=float(etas[-1]),
                             two_over_eta_final=float(2 / etas[-1]) if m['kind'] != 'adam' else float('nan'),
                             extra_hvp_calls=hvps if m['kind'] == 'curvature' else 0, wall_seconds=wall))
            traces.append(dict(seed=seed, method=m['name'], loss=[float(x) for x in L],
                               sharpness=sharp, step=[float(e) for e in etas]))
    return rows, traces


def paired(rows, metric, a, b, higher_is_better=False):
    """Paired t interval over seeds for a - b; pairs with a non-finite value (divergence) are excluded and counted."""
    d = {}
    for r in rows:
        d.setdefault(r['seed'], {})[r['method']] = r[metric]
    pairs = [(d[s][a], d[s][b]) for s in sorted(d)]
    ok = [(x, y) for x, y in pairs if math.isfinite(x) and math.isfinite(y)]
    rec = dict(metric=metric, comparison=f'{a} minus {b}', n=len(ok), excluded_nonfinite=len(pairs) - len(ok))
    if len(ok) < 2:
        return dict(rec, mean=float('nan'), ci95_low=float('nan'), ci95_high=float('nan'), a_better=0)
    diff = np.array([x - y for x, y in ok])
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    t = stats.t.ppf(0.975, len(diff) - 1)
    better = diff > 0 if higher_is_better else diff < 0
    return dict(rec, mean=float(diff.mean()), ci95_low=float(diff.mean() - t * se),
                ci95_high=float(diff.mean() + t * se), a_better=int(better.sum()))


# ---------------------------------------------------------------------------
def plots(e1, e2s, e3h, traces):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['svg.hashsalt'] = 'experiment-04'

    fig, ax = plt.subplots(figsize=(6, 4))
    for n in sorted({r['n'] for r in e1}):
        rs = [r for r in e1 if r['n'] == n]
        ax.plot([r['beta'] for r in rs], [r['mean_lambda_max'] for r in rs], marker='o', label=f'n={n}')
    ax.axhline(0.5, color='k', ls='--', lw=1, label='Theorem 1 bound 1/2')
    ax.set_xscale('symlog', linthresh=0.5); ax.set_xlabel(r'logit scale $\beta$'); ax.set_ylabel(r'mean $\lambda_{\max}(J(a))$')
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(ROOT / 'e1_softmax_spectrum.svg', metadata={'Date': None}); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for scaled, mk in ((True, 'o-'), (False, 's--')):
        rs = sorted([r for r in e2s if r['scaled'] == scaled], key=lambda r: r['d_k'])
        lab = r'$c=1/\sqrt{d_k}$' if scaled else r'$c=1$ (unscaled)'
        x = [r['d_k'] for r in rs]
        axes[0].plot(x, [r['attention_entropy_ratio_mean'] for r in rs], mk, label=lab)
        axes[1].plot(x, [r['rho_max_mean'] for r in rs], mk, label=lab)
        axes[2].plot(x, [r['score_path_sigma_max_mean'] for r in rs], mk, label=lab)
    for ax, t in zip(axes, ['attention entropy / log n', r'$\max_i\lambda_{\max}(J(a_i))$', r'score-path $\|\cdot\|_2$']):
        ax.set_xscale('log', base=2); ax.set_xlabel(r'$d_k$'); ax.set_title(t, fontsize=10)
    axes[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(ROOT / 'e2_attention_jacobian.svg', metadata={'Date': None}); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    hs = sorted({r['h'] for r in e3h})
    for key, lab in (('central_rel_error', 'central difference'), ('forward_rel_error', 'forward difference')):
        ax.loglog(hs, [np.median([r[key] for r in e3h if r['h'] == h]) for h in hs], marker='o', label=lab)
    ax.set_xlabel('step h'); ax.set_ylabel('median relative HVP error'); ax.legend(); fig.tight_layout()
    fig.savefig(ROOT / 'e3_hvp_error.svg', metadata={'Date': None}); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    names = list(dict.fromkeys(t['method'] for t in traces))
    for name in names:
        ts = [t for t in traces if t['method'] == name]
        T = max(len(t['loss']) for t in ts)
        done = [t for t in ts if len(t['loss']) == T and np.isfinite(t['loss']).all()]
        if not done:  # every seed diverged: show the per-seed losses until divergence instead of a median
            for i, t in enumerate(ts):
                axes[0].semilogy(np.clip(t['loss'], None, 1e6), color='C3', alpha=.4, lw=.8, label=f'{name} (all diverged)' if i == 0 else None)
            continue
        lab = name if len(done) == len(ts) else f'{name} ({len(done)}/{len(ts)} finite)'
        axes[0].semilogy(np.median([t['loss'] for t in done], axis=0), label=lab)
        s = np.median([[v for _, v in t['sharpness']] for t in done], axis=0)
        axes[1].plot([k for k, _ in done[0]['sharpness']], s, marker='.', label=lab)
    for eta, col in ((1.0, 'C1'), (4.0, 'C2'), (8.0, 'C3')):
        axes[1].axhline(2 / eta, color=col, ls=':', lw=1)
    axes[0].set_xlabel('step'); axes[0].set_ylabel('median training loss'); axes[0].legend(fontsize=8)
    axes[1].set_xlabel('step'); axes[1].set_ylabel(r'median $\lambda_{\max}(\nabla^2 L)$ (dotted: $2/\eta$)'); axes[1].set_yscale('log'); axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(ROOT / 'e4_optimization.svg', metadata={'Date': None}); plt.close(fig)


def main(quick=False):
    t0 = time.perf_counter()
    e1 = e1_softmax_spectrum(20 if quick else 500)
    e2 = e2_attention_jacobian(2 if quick else 20)
    e2s = summarize(e2, ['d_k', 'scaled'], ['logit_sd', 'attention_entropy_ratio', 'mean_row_softmax_lambda_max', 'rho_max',
                                            'jacobian_sigma_max', 'jacobian_stable_rank', 'value_path_sigma_max',
                                            'score_path_sigma_max', 'bound_ratio', 'autograd_max_abs_error'])
    e3h, e3l = e3_hvp(2 if quick else 10)
    e4, traces = e4_optimization(2 if quick else 10, 20 if quick else 300)
    e4s = summarize(e4, ['method'], ['final_train_loss', 'train_accuracy', 'test_accuracy', 'loss_increases',
                                     'max_loss_ratio', 'diverged', 'final_sharpness', 'mean_step', 'extra_hvp_calls', 'wall_seconds'])
    contrasts = [paired(e4, metric, 'Curvature-aware GD', base, metric == 'test_accuracy') for metric in ('final_train_loss', 'test_accuracy')
                 for base in ('GD eta=0.1', 'GD eta=1', 'GD eta=4', 'GD eta=8', 'Adam lr=0.01')]
    if quick:
        return dict(e1=e1, e2=e2s, e3=e3l, e4=e4s, contrasts=contrasts)
    write_csv('e1_softmax_spectrum.csv', e1)
    write_csv('e2_attention_jacobian_raw.csv', e2)
    write_csv('e2_attention_jacobian_summary.csv', e2s)
    write_csv('e3_hvp_finite_difference.csv', e3h)
    write_csv('e3_lanczos.csv', e3l)
    write_csv('e4_optimization_raw.csv', e4)
    write_csv('e4_optimization_summary.csv', e4s)
    write_csv('e4_paired_contrasts.csv', contrasts)
    (ROOT / 'e4_traces.json').write_text(json.dumps(traces) + '\n')
    plots(e1, e2s, e3h, traces)
    meta = dict(numpy=np.__version__, torch=torch.__version__, threads=1, dtype='float64',
                runtime_seconds=round(time.perf_counter() - t0, 1))
    (ROOT / 'run_metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(dict(e2=e2s, e4=e4s, contrasts=contrasts, meta=meta), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--quick', action='store_true')
    a = p.parse_args()
    r = main(a.quick)
    if a.quick:
        print('quick run completed')
