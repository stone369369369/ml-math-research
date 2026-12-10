"""Reproduce the worked examples and independent gradient checks."""
from pathlib import Path
import csv
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
X = np.array([[1., 2.], [-1., .5], [.3, -.7]])
W = np.array([[.2, -.4], [.7, .1]])
Y = np.array([[.4, -.1], [.2, .8], [-.3, .2]])
A = np.array([[1., 2.], [3., 4.]])
STEPS = [10.0**(-k) for k in range(1, 11)]

def loss(x, w, y):
    return w.dtype.type(.5) * np.sum((np.tanh(x @ w) - y)**2)

def manual(x, w, y):
    z = x @ w
    h = np.tanh(z)
    r = h - y
    s = 1 - h**2
    delta = r * s
    return z, h, r, s, delta, x.T @ delta

def fd(x, w, y, h):
    step = w.dtype.type(h)
    f, c = np.zeros_like(w), np.zeros_like(w)
    l = loss(x, w, y)
    for i, j in np.ndindex(w.shape):
        plus, minus = w.copy(), w.copy()
        plus[i, j] += step
        minus[i, j] -= step
        lp, lm = loss(x, plus, y), loss(x, minus, y)
        f[i, j] = (lp - l) / step
        c[i, j] = (lp - lm) / (2 * step)
    return f, c

def main():
    np.set_printoptions(precision=15)
    print("Trace product:", A @ W, "loss:", np.trace(A @ W), "gradient:", A.T)
    r = X @ W - Y
    print("Linear residual:", r, "loss:", .5 * np.sum(r*r), "gradient:", X.T @ r)
    for name, value in zip(("Z", "H", "R", "S", "Delta", "G"), manual(X, W, Y)):
        print(name, value)
    print("Tanh loss:", loss(X, W, Y))
    g = manual(X, W, Y)[-1]
    t = torch.tensor(W, requires_grad=True)
    l = .5 * ((torch.tanh(torch.tensor(X) @ t) - torch.tensor(Y))**2).sum()
    l.backward()
    print("PyTorch gradient:", t.grad.numpy(), "relative error:", np.linalg.norm(t.grad.numpy()-g)/np.linalg.norm(g))
    assert np.allclose(t.grad.numpy(), g, atol=1e-14, rtol=1e-13)
    for i, j in np.ndindex(W.shape):
        plus, minus = W.copy(), W.copy()
        plus[i, j] += 1e-5
        minus[i, j] -= 1e-5
        lp, lm = loss(X, plus, Y), loss(X, minus, Y)
        print("Coordinate", i+1, j+1, "L+", lp, "L-", lm, "central", (lp-lm)/2e-5)
    rows = []
    for dtype in (np.float32, np.float64):
        x,w,y = [a.astype(dtype) for a in (X,W,Y)]
        g = manual(x,w,y)[-1]
        for step in STEPS:
            f,c = fd(x,w,y,step)
            rows.append((dtype.__name__,step,float(np.linalg.norm(f-g)/np.linalg.norm(g)),float(np.linalg.norm(c-g)/np.linalg.norm(g))))
    with (ROOT/"worked-results.csv").open("w",newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["dtype","h","forward_relative_error","central_relative_error"])
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(8,5))
    for dt in ("float32","float64"):
        vals = [r for r in rows if r[0]==dt]
        for col,method in ((2,"forward"),(3,"central")):
            ax.loglog([r[1] for r in vals],[r[col] for r in vals],marker="o",label=f"{dt} {method}")
    ax.set(xlabel="Step size h",ylabel="Relative Frobenius error",title="Coordinate finite-difference verification")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(ROOT/"worked-error-curves.svg")
    plt.close(fig)

if __name__=="__main__":
    main()
