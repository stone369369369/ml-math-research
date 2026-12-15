"""PyTorch verification of every manual NumPy derivative in numpy_impl.py.

Writes verification.json. All comparisons use float64. Each check reports the
maximum absolute error (or relative Frobenius error) between the manual NumPy
result and an independent automatic-differentiation computation.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch.func import jacrev

import numpy_impl as npi
import torch_impl as ti

ROOT = Path(__file__).resolve().parent
torch.set_default_dtype(torch.float64)


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def make_attention(rng, n=6, d=8, dk=4, dv=4, scale_w=1.0):
    X = rng.normal(size=(n, d))
    WQ, WK = (rng.normal(size=(d, dk)) * scale_w / np.sqrt(d) for _ in range(2))
    WV = rng.normal(size=(d, dv)) / np.sqrt(d)
    return X, WQ, WK, WV


def verify(seeds=range(10)):
    out = {'numpy': np.__version__, 'torch': torch.__version__, 'dtype': 'float64', 'seeds': list(seeds)}
    errs = {k: [] for k in ['softmax_jacobian', 'attention_input_jacobian', 'attention_param_grads',
                            'classifier_grad', 'softmax_regression_grad', 'softmax_regression_hvp',
                            'softmax_regression_hessian', 'classifier_hvp_vs_fd', 'lanczos_top_eig',
                            'jacobian_bound_slack_min', 'kron_bound_slack_min']}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        # 1. Softmax Jacobian: J(a) = diag(a) - a a^T against jacrev(softmax).
        s = rng.normal(size=7) * 2
        Jt = jacrev(lambda z: torch.softmax(z, 0))(torch.tensor(s)).numpy()
        errs['softmax_jacobian'].append(float(np.max(np.abs(npi.softmax_jacobian(npi.softmax(s)) - Jt))))

        # 2. Attention input Jacobian assembled from manual JVPs against jacrev.
        X, WQ, WK, WV = make_attention(rng, scale_w=2.0)
        _, cache = npi.attention_forward(X, WQ, WK, WV)
        Jm = npi.attention_input_jacobian(cache)
        tW = [torch.tensor(w) for w in (WQ, WK, WV)]
        Ja = jacrev(lambda x: ti.attention(x, *tW).reshape(-1))(torch.tensor(X)).reshape(Jm.shape).numpy()
        errs['attention_input_jacobian'].append(float(np.max(np.abs(Jm - Ja))))
        bound = npi.jacobian_upper_bound(cache)[0]
        errs['jacobian_bound_slack_min'].append(bound - float(np.linalg.norm(Ja, 2)))

        # 3. Attention parameter and input gradients for L = sum(Y * G).
        G = rng.normal(size=cache['A'].shape[:1] + (WV.shape[1],))
        gm = npi.attention_backward(cache, G)
        tX = torch.tensor(X, requires_grad=True)
        tP = [torch.tensor(w, requires_grad=True) for w in (WQ, WK, WV)]
        (ti.attention(tX, *tP) * torch.tensor(G)).sum().backward()
        e = max(float(np.max(np.abs(gm[k] - t.grad.numpy()))) for k, t in zip(('WQ', 'WK', 'WV'), tP))
        errs['attention_param_grads'].append(max(e, float(np.max(np.abs(gm['X'] - tX.grad.numpy())))))

        # 4. Full classifier gradient (manual) against autograd.
        shapes = npi.param_shapes(8, 4, 4, 3)
        dim = sum(int(np.prod(s)) for _, s in shapes)
        theta = rng.normal(size=dim) * 0.5
        Xs = rng.normal(size=(5, 6, 8))
        ys = rng.integers(0, 3, size=5)
        Lm, gm_flat = npi.classifier_loss_grad(theta, Xs, ys, shapes)
        f = lambda th: ti.classifier_loss(th, torch.tensor(Xs), torch.tensor(ys), shapes)
        Lt, gt = ti.grad(f, torch.tensor(theta))
        errs['classifier_grad'].append(max(abs(Lm - Lt), float(np.max(np.abs(gm_flat - gt.numpy())))))

        # 5. Classifier HVP: autograd double backward against NumPy central differences of the manual gradient.
        v = rng.normal(size=dim)
        v /= np.linalg.norm(v)
        Hv_t = ti.hvp(f, torch.tensor(theta), torch.tensor(v)).numpy()
        gfun = lambda th: npi.classifier_loss_grad(th, Xs, ys, shapes)[1]
        Hv_fd = npi.central_difference_hvp(gfun, theta, v, 1e-5)
        errs['classifier_hvp_vs_fd'].append(rel(Hv_fd, Hv_t))

        # 6. Lanczos (manual NumPy driver on autograd HVPs) against dense autograd Hessian.
        Hd = torch.autograd.functional.hessian(f, torch.tensor(theta)).numpy()
        ritz, _ = npi.lanczos(lambda u: ti.hvp(f, torch.tensor(theta), torch.tensor(u)).numpy(), dim, 40, rng)
        errs['lanczos_top_eig'].append(abs(ritz[-1] - np.linalg.eigvalsh(Hd)[-1]))

        # 7. Softmax regression: closed-form gradient, HVP and Kronecker Hessian against autograd.
        N, d, C, lam = 20, 5, 4, 0.1
        Xr = rng.normal(size=(N, d))
        yr = rng.integers(0, C, size=N)
        Yr = np.eye(C)[yr]
        W = rng.normal(size=(d, C))
        _, gr = npi.softmax_regression_loss_grad(W, Xr, Yr, lam)
        fr = lambda w: torch.nn.functional.cross_entropy(torch.tensor(Xr) @ w.reshape(d, C), torch.tensor(yr)) + 0.5 * lam * (w * w).sum()
        _, grt = ti.grad(fr, torch.tensor(W.reshape(-1)))
        errs['softmax_regression_grad'].append(float(np.max(np.abs(gr.reshape(-1) - grt.numpy()))))
        Vd = rng.normal(size=(d, C))
        hv = npi.softmax_regression_hvp(W, Xr, lam, Vd)
        hvt = ti.hvp(fr, torch.tensor(W.reshape(-1)), torch.tensor(Vd.reshape(-1))).numpy()
        errs['softmax_regression_hvp'].append(float(np.max(np.abs(hv.reshape(-1) - hvt))))
        Hm = npi.softmax_regression_hessian(W, Xr, lam)
        Ht = torch.autograd.functional.hessian(fr, torch.tensor(W.reshape(-1))).numpy()
        errs['softmax_regression_hessian'].append(float(np.max(np.abs(Hm - Ht))))
        kron_bound = 0.5 * np.linalg.eigvalsh(Xr.T @ Xr / N)[-1] + lam
        errs['kron_bound_slack_min'].append(kron_bound - float(np.linalg.eigvalsh(Ht)[-1]))

    out['max_abs_error'] = {k: float(np.max(v)) for k, v in errs.items() if not k.endswith('slack_min')}
    out['bound_slack_min'] = {k: float(np.min(v)) for k, v in errs.items() if k.endswith('slack_min')}
    out['notes'] = {
        'classifier_hvp_vs_fd': 'relative Euclidean error, NumPy central difference of manual gradient with h=1e-5',
        'lanczos_top_eig': 'absolute error of the largest Ritz value after 40 Lanczos steps (parameter dimension 108)',
        'jacobian_bound_slack_min': 'min over seeds of (Proposition 3 bound - exact spectral norm); must be >= 0',
        'kron_bound_slack_min': 'min over seeds of (lambda_max(X^T X/N)/2 + lam - lambda_max(H)); must be >= 0',
    }
    return out


if __name__ == '__main__':
    result = verify()
    (ROOT / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
