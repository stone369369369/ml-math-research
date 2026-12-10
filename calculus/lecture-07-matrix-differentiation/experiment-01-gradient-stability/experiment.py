import csv
from pathlib import Path
import numpy as np
import torch


def loss_grad(W, X, y, v, nonlinear):
    z = X @ W
    a = np.tanh(z) if nonlinear else z
    r = a @ v - y
    loss = np.mean(r * r) / W.dtype.type(2)
    delta = r[:, None] * v[None, :] / W.dtype.type(X.shape[0])
    if nonlinear:
        delta = delta * (1 - a * a)
    return loss, X.T @ delta


def torch_grad(W, X, y, v, nonlinear):
    w = torch.tensor(W, dtype=torch.float64, requires_grad=True)
    z = torch.tensor(X) @ w
    a = torch.tanh(z) if nonlinear else z
    loss = ((a @ torch.tensor(v) - torch.tensor(y)) ** 2).mean() / 2
    loss.backward()
    return w.grad.detach().numpy()


def fd(W, X, y, v, nonlinear, h, method):
    h = W.dtype.type(h)
    g = np.empty_like(W)
    base = loss_grad(W, X, y, v, nonlinear)[0]
    for ij in np.ndindex(W.shape):
        p, m = W.copy(), W.copy()
        p[ij] += h
        m[ij] -= h
        fp = loss_grad(p, X, y, v, nonlinear)[0]
        fm = loss_grad(m, X, y, v, nonlinear)[0] if method == 'central' else base
        g[ij] = (fp - fm) / (2*h if method == 'central' else h)
    return g


def run():
    rows, checks = [], []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        arrays = [rng.normal(size=s) for s in [(4,3),(16,4),(16,),(3,)]]
        for dtype in [np.float32, np.float64]:
            W,X,y,v = [a.astype(dtype) for a in arrays]
            reference = [a.astype(np.float64) for a in (W,X,y,v)]
            for nonlinear in [False, True]:
                model = 'tanh' if nonlinear else 'linear'
                exact = loss_grad(*reference, nonlinear)[1]
                auto = torch_grad(*reference, nonlinear)
                checks.append(float(np.max(np.abs(exact-auto))))
                assert np.allclose(exact, auto, rtol=1e-12, atol=1e-12)
                denom = max(np.linalg.norm(exact), 1e-30)
                for method in ['forward','central']:
                    for exponent in range(1,17):
                        h = 10.**(-exponent)
                        g = fd(W,X,y,v,nonlinear,h,method)
                        err = np.linalg.norm(g.astype(np.float64)-exact)/denom
                        rows.append((seed,model,dtype.__name__,method,h,float(err)))
    print('max analytic/autograd discrepancy:', max(checks))
    out = Path(__file__).parent
    with (out/'raw_results.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['seed','model','dtype','method','h','relative_error']); writer.writerows(rows)
    summary=[]
    for model in ['linear','tanh']:
        for dtype in ['float32','float64']:
            for method in ['forward','central']:
                for exponent in range(1,17):
                    h=10.**(-exponent)
                    vals=[r[-1] for r in rows if r[1:5]==(model,dtype,method,h)]
                    q1,med,q3=np.quantile(vals,[.25,.5,.75])
                    summary.append((model,dtype,method,h,float(med),float(q1),float(q3)))
                group=summary[-16:]; print(model,dtype,method,'best',min(group,key=lambda r:r[4])[3:5])
    with (out/'summary.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['model','dtype','method','h','median','q1','q3']); writer.writerows(summary)
    import matplotlib.pyplot as plt
    for model in ['linear','tanh']:
        fig,ax=plt.subplots()
        for dtype in ['float32','float64']:
            for method in ['forward','central']:
                group=[r for r in summary if r[:3]==(model,dtype,method)]
                h,med,q1,q3=np.array([r[3:] for r in group]).T
                ax.loglog(h,med,'o-',label=f'{dtype} {method}')
                ax.fill_between(h,q1,q3,alpha=.12)
        ax.set(xlabel='Step size h',ylabel='Relative Frobenius error',title=f'{model}: median and IQR over 20 seeds'); ax.grid(True,which='both',alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{model}_error.png',dpi=160); plt.close(fig)


if __name__ == '__main__':
    run()
