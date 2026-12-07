"""Independent numerical checks for Experiment 06.

Run: python verify.py
Checks are deterministic; these are not neural-network training experiments.
"""
import numpy as np
import torch


def pcg(mv, g, diagonal, cap=128, tol=0.01, alpha=1.0):
    """Return quadratic lower bound, upper bound, HVP count and certificate."""
    u = np.zeros_like(g)
    r = g.copy()
    z = r / diagonal
    p = z.copy()
    rz = r @ z
    calls = 0
    for _ in range(cap):
        lower = g @ u + u @ r
        if lower > 0 and r @ r / alpha <= tol * lower:
            break
        if r @ r < 1e-28:
            break
        hp = mv(p)
        calls += 1
        eta = rz / (p @ hp)
        u += eta * p
        r -= eta * hp
        z = r / diagonal
        next_rz = r @ z
        p = z + (next_rz / rz) * p
        rz = next_rz
    hu = mv(u)
    calls += 1
    r = g - hu
    lower = 2 * (g @ u) - u @ hu
    upper = lower + r @ r / alpha
    return lower, upper, calls, lower > 0 and upper - lower <= tol * lower


def main():
    # Hand-computed example from the mathematical derivation.
    H2 = np.array([[4., 1.], [1., 3.]])
    g2 = np.array([1., 2.])
    lo, hi, calls, cert = pcg(lambda x: H2 @ x, g2, np.ones(2), cap=1)
    np.testing.assert_allclose([lo, hi], [1.25, 1.5625])
    assert calls == 2 and not cert
    lo, hi, calls, cert = pcg(lambda x: H2 @ x, g2, np.ones(2), cap=2)
    np.testing.assert_allclose([lo, hi], [15/11, 15/11])
    assert cert

    rng = np.random.default_rng(7)
    for dimension in (16, 64):
        for ratio in (100., 10000.):
            d = np.geomspace(1., ratio, dimension)
            v = rng.normal(size=dimension) * np.sqrt(d) / np.sqrt(dimension)
            H = np.diag(d) + np.outer(v, v)
            def mv(x):
                return d*x + v*(v@x)
            for _ in range(4):
                g = rng.normal(size=dimension)
                np.testing.assert_allclose(mv(g), H@g)
                u = np.linalg.solve(H, g)
                truth = g@u
                oracle = np.sum(g*g/d)-np.sum(g*v/d)**2/(1+np.sum(v*v/d))
                np.testing.assert_allclose(truth, oracle)
                for diagonal in (np.ones(dimension), np.diag(H)):
                    lo, hi, calls, cert = pcg(mv, g, diagonal)
                    assert lo-1e-9 <= truth <= hi+1e-9
                    if cert:
                        assert abs(lo-truth)/truth <= .01+1e-9
                for t in (0., .5, 1.):
                    approx = t*u
                    r = g-mv(approx)
                    lo = 2*g@approx-approx@mv(approx)
                    hi = lo+r@r
                    assert lo-1e-9 <= truth <= hi+1e-9
                    np.testing.assert_allclose(truth-lo, r@np.linalg.solve(H,r), atol=1e-9)
                T = torch.tensor(H, dtype=torch.float64)
                x = torch.tensor(u, dtype=torch.float64, requires_grad=True)
                direction = torch.tensor(g, dtype=torch.float64)
                loss = (x@(T@x))/2
                gradient, = torch.autograd.grad(loss,x,create_graph=True)
                hvp, = torch.autograd.grad(gradient@direction,x)
                np.testing.assert_allclose(hvp.detach().numpy(),mv(g))
    print("NumPy and PyTorch checks passed")


if __name__ == "__main__":
    main()
