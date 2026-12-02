import numpy as np


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


def onehot(y, k):
    return np.eye(k)[y]


class NaiveBayes:
    def fit(self, x, y, alpha=1.):
        if alpha <= 0:
            raise ValueError('alpha must be positive')
        counts = onehot(y, 2).T
        n = counts.sum(1)
        self.prior = (n + alpha) / (len(y) + 2 * alpha)
        self.p = (counts @ x + alpha) / (n[:, None] + 2 * alpha)
        return self

    def predict_proba(self, x):
        return softmax(x @ np.log(self.p).T + (1-x) @ np.log1p(-self.p).T + np.log(self.prior))


class Logistic:
    def __init__(self, d):
        self.w = np.zeros(d)

    def loss_grad(self, x, y, lam=0.):
        z = x @ self.w
        p = sigmoid(z)
        return (np.mean(np.logaddexp(0, z)-y*z) + lam*(self.w @ self.w)/2,
                x.T @ (p-y)/len(y) + lam*self.w)

    def hessian(self, x, lam=0.):
        p = sigmoid(x @ self.w)
        return (x.T * (p*(1-p))) @ x / len(x) + lam*np.eye(x.shape[1])


def normalize(x):
    centered=x-x.mean(-1,keepdims=True)
    inv=1/np.sqrt((centered**2).mean(-1,keepdims=True)+1e-5)
    return centered*inv,inv


def norm_backward(g,y,inv):
    return inv*(g-g.mean(-1,keepdims=True)-y*(g*y).mean(-1,keepdims=True))


class AttentionLM:
    """One decoder block with causal attention, residuals, layer normalization and MLP."""
    def __init__(self, k, d, rng):
        self.params = {n: rng.normal(0, .2, shape) for n, shape in
                       [('E',(k,d)), ('P',(16,d)), ('Q',(d,d)), ('K',(d,d)), ('V',(d,d)), ('F1',(d,2*d)), ('F2',(2*d,d)), ('O',(d,k))]}

    def loss_grad(self, tokens, targets):
        p = self.params
        b,t = tokens.shape
        x = p['E'][tokens] + p['P'][:t]
        q,k,v = [x @ p[n] for n in ('Q','K','V')]
        scale = np.sqrt(q.shape[-1])
        mask = np.triu(np.ones((t,t), bool), 1)
        a = softmax(np.where(mask, -np.inf, q @ k.swapaxes(-1,-2) / scale))
        u,inv1=normalize(x+a@v)
        f=np.tanh(u@p['F1'])
        h,inv2=normalize(u+f@p['F2'])
        prob = softmax(h @ p['O'])
        y = onehot(targets, prob.shape[-1])
        loss = -(y*np.log(np.maximum(prob, 1e-30))).sum()/(b*t)
        dz = (prob-y)/(b*t)
        g = {'O': h.reshape(-1,h.shape[-1]).T @ dz.reshape(-1,dz.shape[-1])}
        dr=norm_backward(dz@p['O'].T,h,inv2)
        g['F2']=f.reshape(-1,f.shape[-1]).T@dr.reshape(-1,dr.shape[-1])
        df=(dr@p['F2'].T)*(1-f**2)
        g['F1']=u.reshape(-1,u.shape[-1]).T@df.reshape(-1,df.shape[-1])
        dh=norm_backward(dr+df@p['F1'].T,u,inv1)
        da = dh @ v.swapaxes(-1,-2)
        dv = a.swapaxes(-1,-2) @ dh
        ds = a*(da-(da*a).sum(-1,keepdims=True))/scale
        dq,dk = ds @ k, ds.swapaxes(-1,-2) @ q
        dx = dh.copy()
        for n, grad in zip(('Q','K','V'),(dq,dk,dv)):
            g[n] = x.reshape(-1,x.shape[-1]).T @ grad.reshape(-1,grad.shape[-1])
            dx += grad @ p[n].T
        g['E'] = np.zeros_like(p['E'])
        np.add.at(g['E'],tokens,dx)
        g['P'] = np.zeros_like(p['P'])
        g['P'][:t] = dx.sum(0)
        return loss,g,prob


class VAE:
    """Linear Gaussian encoder/decoder; unit observation variance."""
    def __init__(self,d,k,rng):
        self.params = {n:rng.normal(0,.1,s) for n,s in [('M',(d,k)),('L',(d,k)),('D',(k,d))]}

    def loss_grad(self,x,eps,beta=1.):
        p=self.params
        mu,lv=x@p['M'],x@p['L']
        std=np.exp(.5*lv)
        z=mu+std*eps
        residual=z@p['D']-x
        recon=.5*np.mean((residual**2).sum(1))
        kl=.5*np.mean((np.exp(lv)+mu**2-1-lv).sum(1))
        dz=residual@p['D'].T
        n=len(x)
        g={'D':z.T@residual/n,'M':x.T@(dz+beta*mu)/n,
           'L':x.T@(.5*dz*std*eps+.5*beta*(np.exp(lv)-1))/n}
        return recon+beta*kl,g,recon,kl


def policy_gradient(w, x, a, adv, old=None, clip=.2):
    """REINFORCE or exact piecewise PPO clipped surrogate gradient."""
    p=softmax(x@w)
    chosen=p[np.arange(len(a)),a]
    if old is None:
        loss=-np.mean(adv*np.log(chosen))
        weight=adv
    else:
        ratio=chosen/old
        loss=-np.mean(np.minimum(ratio*adv,np.clip(ratio,1-clip,1+clip)*adv))
        active=~(((adv>0)&(ratio>1+clip))|((adv<0)&(ratio<1-clip)))
        weight=ratio*adv*active
    return loss,x.T@((p-onehot(a,p.shape[1]))*weight[:,None])/len(a)


def step(params, grads, lr):
    for name in params:
        params[name] -= lr*grads[name]
