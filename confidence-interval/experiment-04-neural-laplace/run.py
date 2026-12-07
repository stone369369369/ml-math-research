import torch, numpy as np, csv
from pathlib import Path
from torch import nn
from scipy.special import expit
from scipy.optimize import minimize

torch.set_num_threads(1)
class Encoder(nn.Module):
    def __init__(self, kind):
        super().__init__(); self.kind=kind
        if kind=='MLP': self.net=nn.Sequential(nn.Flatten(),nn.Linear(8,24),nn.Tanh(),nn.Linear(24,16),nn.Tanh())
        else:
            self.proj=nn.Linear(2,16); self.pos=nn.Parameter(torch.randn(4,16)*.1)
            self.net=nn.TransformerEncoderLayer(16,2,32,dropout=0,batch_first=True)
    def forward(self,x):
        return self.net(x) if self.kind=='MLP' else self.net(self.proj(x)+self.pos).mean(1)

def data(rng,n,shift=0):
    x=rng.normal(size=(n,4,2))+shift
    z=1.5*x[:,0,0]*x[:,1,1]+x[:,2,0]-.7*x[:,3,1]
    return torch.tensor(x,dtype=torch.float32),rng.binomial(1,expit(z))

def metrics(y,p):
    p=np.clip(p,1e-9,1-1e-9); ece=0.
    for k in range(10):
        m=(p>=k/10)&(p<(k+1)/10)
        if m.any(): ece+=m.mean()*abs(p[m].mean()-y[m].mean())
    return np.mean(-(y*np.log(p)+(1-y)*np.log1p(-p))),np.mean((p-y)**2),ece,np.mean((p>=.5)==y)

def main():
    rows=[]
    for seed in [7,17,27]:
      for kind in ['MLP','Transformer']:
        rng=np.random.default_rng(seed); torch.manual_seed(seed)
        x,y=data(rng,600); xc,yc=data(rng,300); xt,yt=data(rng,1000); xo,yo=data(rng,1000,1.5)
        enc=Encoder(kind); head=nn.Linear(16,1); opt=torch.optim.Adam(list(enc.parameters())+list(head.parameters()),lr=.01)
        for epoch in range(100):
            opt.zero_grad(); loss=nn.functional.binary_cross_entropy_with_logits(head(enc(x)).flatten(),torch.tensor(y,dtype=torch.float32));loss.backward();opt.step()
        enc.eval()
        def features(a):
            with torch.no_grad(): f=enc(a).numpy().astype(float)
            return np.column_stack([f,np.ones(len(f))])
        X=features(xc); alpha=1.; d=X.shape[1]
        def fun(b):
            z=X@b;return np.logaddexp(0,z).sum()-yc@z+alpha*(b@b)/2
        def grad(b):return X.T@(expit(X@b)-yc)+alpha*b
        fit=minimize(fun,np.zeros(d),jac=grad,method='BFGS',options={'gtol':1e-8}); b=fit.x
        assert np.linalg.norm(grad(b),np.inf)<1e-5
        p=expit(X@b); w=p*(1-p); G=X.T@(w[:,None]*X); H=G+alpha*np.eye(d)
        e,Q=np.linalg.eigh(G); v=rng.normal(size=d); hv=X.T@(w*(X@v))+alpha*v
        assert np.allclose(hv,H@v)
        h=1e-5; assert np.allclose((grad(b+h*v)-grad(b-h*v))/(2*h),hv,rtol=1e-5,atol=1e-7)
        bt=torch.tensor(b,requires_grad=True); XX=torch.tensor(X); yy=torch.tensor(yc,dtype=torch.float64)
        ht=torch.autograd.functional.hessian(lambda t: (nn.functional.softplus(XX@t)-yy*(XX@t)).sum()+alpha*(t@t)/2,bt).detach().numpy();assert np.allclose(H,ht)
        full=np.linalg.inv(H); covs={'MAP':np.zeros_like(H),'Diagonal':np.diag(1/np.diag(H)),'Full':full}
        for k in [4,8]:
            U=Q[:,-k:]; l=e[-k:]; covs[f'LowRank{k}']=np.eye(d)/alpha-(U*(l/(alpha*(alpha+l))))@U.T
        noise=rng.normal(size=(512,d))
        for method,C in covs.items():
            samples=b+noise@np.linalg.cholesky(C).T if method!='MAP' else b[None,:]
            for split,a,t in [('ID',xt,yt),('Shift',xo,yo)]:
                F=features(a); preds=expit(F@samples.T); mean=preds.mean(1)
                rows.append([seed,kind,method,split,*metrics(t,mean),np.mean(preds.var(1)),np.linalg.norm(C-full,'fro')/np.linalg.norm(full,'fro'),np.linalg.cond(H),np.linalg.norm(grad(b),np.inf)])
    with Path(__file__).with_name('results.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow('seed,model,method,split,nll,brier,ece,accuracy,epistemic_variance,cov_relative_error,condition,map_grad_inf'.split(','));writer.writerows(rows)
if __name__=='__main__':main()
