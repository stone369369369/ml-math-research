import torch
import torch.nn.functional as F


def tensor(x, grad=False):
    return torch.tensor(x, dtype=torch.float64, requires_grad=grad)


def naive_bayes(x,y,alpha=1.):
    counts=F.one_hot(y,2).to(x.dtype).T
    n=counts.sum(1)
    prior=(n+alpha)/(len(y)+2*alpha)
    p=(counts@x+alpha)/(n[:,None]+2*alpha)
    return prior,p


def nb_predict(x,prior,p):
    return torch.softmax(x@p.log().T+(1-x)@torch.log1p(-p).T+prior.log(),dim=-1)


def logistic(x,y,w,lam=0.):
    return F.binary_cross_entropy_with_logits(x@w,y)+lam*w.square().sum()/2


def attention(tokens,p):
    x=p['E'][tokens]+p['P'][:tokens.shape[1]]
    q,k,v=[x@p[n] for n in ('Q','K','V')]
    scores=q@k.transpose(-1,-2)/q.shape[-1]**.5
    mask=torch.ones(scores.shape[-2:],dtype=torch.bool).triu(1)
    a=scores.masked_fill(mask,-torch.inf).softmax(-1)
    u=F.layer_norm(x+a@v,(x.shape[-1],))
    h=F.layer_norm(u+torch.tanh(u@p['F1'])@p['F2'],(x.shape[-1],))
    return h@p['O']


def lm_loss(tokens,targets,p):
    z=attention(tokens,p)
    return F.cross_entropy(z.flatten(0,1),targets.flatten())


def vae(x,eps,p,beta=1.):
    mu,lv=x@p['M'],x@p['L']
    z=mu+(.5*lv).exp()*eps
    recon=.5*((z@p['D']-x).square().sum(1)).mean()
    kl=.5*(lv.exp()+mu.square()-1-lv).sum(1).mean()
    return recon+beta*kl


def policy(w,x,a,adv,old=None,clip=.2):
    logp=F.log_softmax(x@w,dim=-1).gather(1,a[:,None]).flatten()
    if old is None:
        return -(adv*logp).mean()
    ratio=logp.exp()/old
    return -torch.minimum(ratio*adv,ratio.clamp(1-clip,1+clip)*adv).mean()
