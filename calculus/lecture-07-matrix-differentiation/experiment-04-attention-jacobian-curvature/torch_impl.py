"""Independent PyTorch implementation: same forward equations, derivatives by autograd only."""
import math
import torch


def attention(X, WQ, WK, WV, beta=1.0, scale=True):
    c = beta / math.sqrt(WQ.shape[1]) if scale else beta
    S = c * (X @ WQ) @ (X @ WK).transpose(-1, -2)
    return torch.softmax(S, dim=-1) @ (X @ WV)


def unflatten(theta, shapes):
    out, i = {}, 0
    for name, shp in shapes:
        m = math.prod(shp)
        out[name] = theta[i:i + m].reshape(shp)
        i += m
    return out


def classifier_logits(theta, X, shapes, beta=1.0):
    """X has shape (N, n, d); returns (N, C) logits of mean-pooled attention followed by W_O."""
    P = unflatten(theta, shapes)
    return attention(X, P['WQ'], P['WK'], P['WV'], beta).mean(dim=1) @ P['WO']


def classifier_loss(theta, X, y, shapes, beta=1.0):
    return torch.nn.functional.cross_entropy(classifier_logits(theta, X, shapes, beta), y)


def hvp(loss_fn, theta, v):
    """Pearlmutter HVP by double backward: H v = grad_theta <grad_theta L, v>."""
    theta = theta.detach().requires_grad_(True)
    g, = torch.autograd.grad(loss_fn(theta), theta, create_graph=True)
    Hv, = torch.autograd.grad(g @ v, theta)
    return Hv.detach()


def grad(loss_fn, theta):
    theta = theta.detach().requires_grad_(True)
    L = loss_fn(theta)
    g, = torch.autograd.grad(L, theta)
    return float(L.detach()), g.detach()
