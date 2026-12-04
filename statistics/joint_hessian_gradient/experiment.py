import csv, math, pathlib, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector as vec

torch.set_num_threads(1)
ROOT=pathlib.Path(__file__).resolve().parent
METHODS=['none','isotropic','hessian','noise','joint']
def data(n,spurious,seed):
    r=torch.Generator().manual_seed(seed); y=torch.randint(0,2,(n,),generator=r)
    def noisy(p): return y ^ (torch.rand(n,generator=r)>p).long()
    return torch.stack([noisy(.8),noisy(spurious),torch.randint(0,2,(n,),generator=r),torch.randint(0,2,(n,),generator=r)],1),y
class TinyTransformer(nn.Module):
    def __init__(self,d=8):
        super().__init__(); self.emb=nn.Embedding(2,d); self.pos=nn.Parameter(torch.randn(4,d)*.1)
        self.q=nn.Linear(d,d); self.k=nn.Linear(d,d); self.v=nn.Linear(d,d); self.out=nn.Linear(d,d)
        self.n1=nn.LayerNorm(d); self.n2=nn.LayerNorm(d); self.ff=nn.Sequential(nn.Linear(d,16),nn.GELU(),nn.Linear(16,d)); self.head=nn.Linear(d,2)
    def forward(self,x):
        z=self.emb(x)+self.pos; a=(self.q(z)@self.k(z).transpose(-1,-2)/math.sqrt(z.shape[-1])).softmax(-1)
        z=self.n1(z+self.out(a@self.v(z))); z=self.n2(z+self.ff(z)); return self.head(z.mean(1))
def flat(xs): return torch.cat([x.reshape(-1) for x in xs])
def hvp(model,x,y,v):
    p=tuple(model.parameters()); g=flat(torch.autograd.grad(F.cross_entropy(model(x),y),p,create_graph=True)); return flat(torch.autograd.grad(g@v,p)).detach()
def lanczos(op,dim,k,seed,dtype=torch.float32):
    q=torch.randn(dim,generator=torch.Generator().manual_seed(seed),dtype=dtype); q=q/q.norm(); Q=[]; al=[]; be=[]; prev=torch.zeros_like(q); beta=0.
    for i in range(k):
        Q.append(q); z=op(q)-beta*prev; a=q@z; z=z-a*q
        for _ in range(2):
            for u in Q: z=z-(u@z)*u
        b=z.norm(); al.append(a)
        if i==k-1 or b<1e-8: break
        be.append(b); prev,q,beta=q,z/b,b
    T=torch.diag(torch.stack(al))
    if be:
        off=torch.stack(be); T=T+torch.diag(off,1)+torch.diag(off,-1)
    eig,V=torch.linalg.eigh(T); return eig,torch.stack(Q,1)@V

def diagnostics(model,x,y,seed):
    p=tuple(model.parameters()); dim=sum(z.numel() for z in p)
    eig,U=lanczos(lambda v:hvp(model,x,y,v),dim,12,seed)
    idx=torch.where(eig>1e-5)[0][-4:]; eig=eig[idx]; U=U[:,idx]
    r=torch.Generator().manual_seed(seed+500); rows=[]
    for _ in range(16):
        ix=torch.randint(len(y),(8,),generator=r); g=flat(torch.autograd.grad(F.cross_entropy(model(x[ix]),y[ix]),p)).detach(); rows.append(g@U)
    G=torch.stack(rows); G=G-G.mean(0); C=G.T@G/(len(G)-1)
    inv=1/(eig+.1); S=inv[:,None]*C*inv[None,:]
    return eig,U,C,S

def train(model,x,y,method,anchor,seed,epochs=24):
    opt=torch.optim.AdamW(model.parameters(),lr=.005,weight_decay=0.); r=torch.Generator().manual_seed(seed+900)
    for e in range(epochs):
        if e%8==0 and method!='none':
            eig,U,C,S=diagnostics(model,x,y,seed+e+1000)
            w={'isotropic':torch.ones_like(eig),'hessian':1/(eig+.1)**2,'noise':C.diag(),'joint':S.diag()}[method]
            if len(w): w=(w+1e-12)/(w.mean()+1e-12)
        for ix in torch.randperm(len(y),generator=r).split(32):
            loss=F.cross_entropy(model(x[ix]),y[ix])
            if method!='none' and len(w):
                delta=vec(model.parameters())-anchor; loss=loss+.15/2*(w*(U.T@delta)**2).sum()
            opt.zero_grad(); loss.backward(); opt.step()

def metrics(model,x,y):
    with torch.no_grad():
        p=model(x).softmax(-1); c,pred=p.max(-1); correct=(pred==y).float(); ece=0.
        for i in range(10):
            mask=(c>=i/10)&(c< (i+1)/10 if i<9 else c<=1)
            if mask.any(): ece+=mask.float().mean().item()*abs(c[mask].mean().item()-correct[mask].mean().item())
        return dict(acc=correct.mean().item(),nll=F.nll_loss(p.clamp_min(1e-12).log(),y).item(),brier=((p[:,1]-y.float())**2).mean().item(),ece=ece)

def verify():
    H=np.diag([2.,.5]); C=np.array([[1.,.3],[.3,4.]]); inv=np.linalg.inv(H); target=inv@C@inv.T
    eps=np.random.default_rng(2026).multivariate_normal(np.zeros(2),C,100000); empirical=np.cov((-eps@inv.T).T)
    A=torch.diag(torch.tensor([1.,2.,4.],dtype=torch.float64)); t=torch.tensor([.2,.3,.4],dtype=torch.float64,requires_grad=True); v=torch.tensor([2.,3.,1.],dtype=torch.float64)
    g=torch.autograd.grad(t@A@t/2,t,create_graph=True)[0]; out=torch.autograd.grad(g@v,t)[0]; ev,_=lanczos(lambda z:A@z,3,3,0,torch.float64)
    torch.manual_seed(19); m=TinyTransformer().double(); x,y=data(12,.9,123); p=tuple(m.parameters()); theta=vec(p).detach().clone(); v2=torch.randn_like(theta); v2/=v2.norm(); exact=hvp(m,x,y,v2)
    from torch.nn.utils import vector_to_parameters
    grads=[]
    for sign in (1,-1):
        vector_to_parameters((theta+sign*1e-5*v2).clone(),p); grads.append(flat(torch.autograd.grad(F.cross_entropy(m(x),y),p)).detach())
    fd=(grads[0]-grads[1])/(2e-5); err=(exact-fd).norm()/exact.norm()
    return f'Analytic covariance:\n{target}\nEmpirical covariance:\n{empirical}\nRelative Frobenius error: {np.linalg.norm(empirical-target)/np.linalg.norm(target):.6f}\nQuadratic HVP max error: {(out-A@v).abs().max().item():.3g}\nLanczos max eigenvalue error: {(ev-A.diag()).abs().max().item():.3g}\nFull Transformer HVP relative FD error: {err.item():.3g}\n'

def main():
    start=time.time(); (ROOT/'verification.txt').write_text(verify()); rows=[]
    for seed in range(5):
        torch.manual_seed(seed); model=TinyTransformer(); x,y=data(192,.95,100+seed); xi,yi=data(2000,.95,200+seed); xo,yo=data(2000,.50,300+seed)
        train(model,x,y,'none',None,seed,epochs=8); anchor=vec(model.parameters()).detach().clone(); base={k:v.detach().clone() for k,v in model.state_dict().items()}
        for method in METHODS:
            m=TinyTransformer(); m.load_state_dict(base); train(m,x,y,method,anchor,seed)
            row={'seed':seed,'method':method}; row.update({'id_'+k:v for k,v in metrics(m,xi,yi).items()}); row.update({'ood_'+k:v for k,v in metrics(m,xo,yo).items()}); rows.append(row)
        print('seed',seed,'complete',flush=True)
    with (ROOT/'results.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    for method in METHODS:
        subset=[r for r in rows if r['method']==method]; print(method, ' '.join(f'{k}={np.mean([r[k] for r in subset]):.4f}±{np.std([r[k] for r in subset],ddof=1):.4f}' for k in ['id_acc','ood_acc','ood_nll','ood_brier','ood_ece']))
    print('seconds',time.time()-start)
if __name__=='__main__': main()
