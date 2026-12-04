import csv, copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
OUT=Path(__file__).parent

def write(name, rows):
    with (OUT/name).open('w',newline='') as f:
        csv.writer(f).writerows(rows)

def scalar():
    rng=np.random.default_rng(42); rows=[['n','sigma','prior_error','method','bias','variance','mse','se']]
    for n in (10,50,200):
        for sigma in (1.,3.):
            x=rng.normal(2,sigma,(20000,n)); m=x.mean(1); s=x.var(1,ddof=1)
            for d in (0.,1.,4.):
                mu=2+d; a=s/np.maximum((m-mu)**2-s/n,s/(100*n)); raw=s/np.maximum((m-mu)**2,s/(100*n))
                for name,k in [('MLE',0),('fixed',10),('oracle',sigma**2/d**2 if d else np.inf),('adaptive',a),('no_correction',raw)]:
                    t=np.full_like(m,mu) if np.isinf(k).all() else m+(mu-m)*k/(n+k)
                    b=t.mean()-2; v=t.var(); loss=(t-2)**2; mse=loss.mean()
                    assert abs(mse-b*b-v)<1e-10
                    rows.append([n,sigma,d,name,b,v,mse,loss.std(ddof=1)/np.sqrt(len(m))])
    return rows

def ridge():
    rng=np.random.default_rng(43); rows=[['prior_error','method','mse','se']]; eig=np.geomspace(.5,100,12); R=20000
    for d in (.2,2.):
        delta=np.tile([d,.1],6); m=1+rng.normal(size=(R,12))/np.sqrt(eig); mu=1+delta
        q=np.maximum((m-mu)**2-1/eig,.05/eig); pooled=np.maximum(((m-mu)**2-1/eig).mean(1,keepdims=True),.05*(1/eig).mean())
        for name,k in [('OLS',0),('fixed',1),('oracle',1/delta**2),('adaptive_scalar',1/pooled),('spectral',1/q),('no_correction',1/np.maximum((m-mu)**2,.05/eig))]:
            t=m+(mu-m)*k/(eig+k); loss=((t-1)**2).mean(1); rows.append([d,name,loss.mean(),loss.std(ddof=1)/np.sqrt(R)])
    return rows

class Model(nn.Module):
    def __init__(self,kind):
        super().__init__(); self.kind=kind; self.emb=nn.Embedding(12,8); self.pos=nn.Parameter(torch.randn(1,6,8)*.1)
        self.enc=nn.TransformerEncoderLayer(8,2,16,dropout=0,batch_first=True) if kind=='Transformer' else nn.Sequential(nn.Linear(48,16),nn.Tanh(),nn.Linear(16,8))
        self.head=nn.Linear(8,1,bias=False)
    def features(self,x):
        h=self.emb(x)+self.pos
        return self.enc(h).mean(1) if self.kind=='Transformer' else self.enc(h.flatten(1))
    def forward(self,x): return self.head(self.features(x)).flatten()

def data(n):
    x=torch.randint(0,12,(n,6)); p=torch.sigmoid(((x[:,0]%3==0).float()+(x[:,1]==x[:,4]).float()*2+(x%2==0).float().sum(1)-3.5)*1.5)
    return x,torch.bernoulli(p)

def train(model,x,y,steps,prior=None,P=None,wd=0):
    opt=torch.optim.AdamW(model.parameters(),lr=.015,weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad(); loss=F.binary_cross_entropy_with_logits(model(x),y)
        if P is not None:
            d=model.head.weight.flatten()-prior; loss=loss+.5*d@P@d
        loss.backward(); opt.step()

def neural():
    torch.set_num_threads(1); rows=[['seed','model','corruption','method','nll','brier','accuracy']]; I=torch.eye(8)
    for seed in range(10):
        torch.manual_seed(seed); xs,ys=data(512); x,y=data(64); xt,yt=data(1024)
        for kind in ('MLP','Transformer'):
            source=Model(kind); train(source,xs,ys,60); direction=torch.randn(8); direction/=direction.norm()
            for corruption in (0.,2.):
                prior=source.head.weight.detach().flatten()+corruption*direction
                pilot=copy.deepcopy(source); pilot.head.weight.data.copy_(prior[None]); train(pilot,x,y,10)
                with torch.no_grad():
                    h=pilot.features(x); p=pilot(x).sigmoid(); H=h.T@((p*(1-p))[:,None]*h)/len(x); eig,Q=torch.linalg.eigh(H); v=1/(len(x)*eig.clamp_min(.01)); gap=Q.T@(pilot.head.weight.flatten()-prior); d2=(gap.square()-v).clamp_min(.05); weights=(1/(len(x)*d2)).clamp(.001,.3); scalar=(1/(len(x)*(gap.square().mean()-v.mean()).clamp_min(.05))).clamp(.001,.3); raw=(1/(len(x)*gap.square().clamp_min(.05))).clamp(.001,.3)
                for name,P in [('AdamW',None),('fixed',.05*I),('adaptive',scalar*I),('spectral',(Q*weights)@Q.T),('no_correction',(Q*raw)@Q.T)]:
                    model=copy.deepcopy(pilot); train(model,x,y,35,prior,P,wd=.01 if P is None else 0.)
                    with torch.no_grad():
                        l=model(xt); pr=l.sigmoid(); nll=F.binary_cross_entropy_with_logits(l,yt).item(); brier=(pr-yt).square().mean().item(); acc=((pr>=.5)==yt.bool()).float().mean().item()
                    rows.append([seed,kind,corruption,name,nll,brier,acc])
    return rows

def verify():
    k=torch.tensor(3.,dtype=torch.float64,requires_grad=True); r=(k*k+90)/(10+k)**2; g,=torch.autograd.grad(r,k,create_graph=True); h,=torch.autograd.grad(g,k)
    assert torch.allclose(g,20*(k-9)/(10+k)**3); assert torch.allclose(h,20*(37-2*k)/(10+k)**4)
    x=torch.randn(20,4,dtype=torch.float64); w=torch.randn(4,dtype=torch.float64,requires_grad=True); y=torch.zeros(20,dtype=torch.float64); p=(x@w).sigmoid(); H=x.T@((p*(1-p))[:,None]*x)/20
    auto=torch.autograd.functional.hessian(lambda z:F.binary_cross_entropy_with_logits(x@z,y),w); assert torch.allclose(H,auto)
    print('Gradient and Hessian assertions passed')

if __name__=='__main__':
    verify(); write('scalar.csv',scalar()); write('ridge.csv',ridge()); write('neural.csv',neural()); print('All experiments completed')
