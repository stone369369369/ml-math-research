"""All-parameter binary Transformer: joint residual stopping for Fisher solves."""
import argparse, csv, math, time
import numpy as np
import torch
from torch import nn
from torch.func import functional_call, jvp, vjp, grad, jacrev
from torch.nn import functional as F

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)

class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Linear(2,4); self.pos=nn.Parameter(torch.randn(4,4)*.1)
        self.qkv=nn.Linear(4,12); self.out=nn.Linear(4,4)
        self.ff=nn.Sequential(nn.Linear(4,8),nn.Tanh(),nn.Linear(8,4))
        self.head=nn.Linear(4,1)
    def forward(self,x):
        z=self.embed(x)+self.pos
        q,k,v=self.qkv(z).reshape(-1,4,3,2,2).permute(2,0,3,1,4).unbind(0)
        z=z+self.out(((q@k.transpose(-1,-2)/math.sqrt(2)).softmax(-1)@v).transpose(1,2).reshape(-1,4,4))
        z=z+self.ff(z)
        return self.head(z.mean(1)).squeeze(-1)

def data(seed,n,shift=0.):
    rng=torch.Generator().manual_seed(seed)
    x=torch.randn(n,4,2,generator=rng)+shift
    signal=1.5*x[:,0,0]*x[:,2,1]+x[:,1,0]-x[:,3,1]
    y=(torch.rand(n,generator=rng)<signal.sigmoid()).double()
    return x,y

def flatten(model):
    names,params=zip(*model.named_parameters()); shapes=[p.shape for p in params]; sizes=[p.numel() for p in params]
    w=torch.cat([p.detach().flatten() for p in params])
    def f(w,x): return functional_call(model,{k:v.reshape(s) for k,v,s in zip(names,w.split(sizes),shapes)},(x,))
    return w,f

class Fisher:
    def __init__(self,f,w,x,alpha):
        self.fn=lambda z:f(z,x); self.w=w; self.alpha=alpha; self.calls=0
        logits,self.pull=vjp(self.fn,w); p=logits.detach().sigmoid(); self.weight=p*(1-p)
    def __call__(self,v):
        self.calls+=1
        a=jvp(self.fn,(self.w,),(v,))[1]
        return (self.pull(self.weight*a)[0]+self.alpha*v).detach()

def cg(op,b,budget,tol=None,variance_tol=None,min_steps=0):
    """Independent CG columns; count every operator product, including true residual checks."""
    x=torch.zeros_like(b); r=b.clone(); d=r.clone(); rr=r@r
    scale=b.norm().clamp_min(1e-15); steps=0
    for _ in range(budget):
        if rr.sqrt() <= 1e-12*scale: break
        ad=op(d); step=rr/(d@ad); x=x+step*d; r=r-step*ad
        new=r@r; steps+=1
        if tol is not None and steps >= min_steps and new.sqrt()/scale <= tol:
            if variance_tol is None or scale*new.sqrt()/op.alpha <= variance_tol*(b@x).abs().clamp_min(1e-15): break
        d=r+(new/rr)*d; rr=new
    residual=b-op(x)
    return x,float(residual.norm()/scale),float(scale*residual.norm()/op.alpha),steps

def spectrum(hvp,w,seed=0,budget=8):
    g=torch.Generator().manual_seed(seed); q=torch.randn(w.shape,generator=g); q=q/q.norm(); Q=[]; HQ=[]
    for _ in range(budget):
        Q.append(q); h=hvp(q); HQ.append(h); V=torch.stack(Q,1)
        r=h-V@(V.T@h); r=r-V@(V.T@r)
        if r.norm()<1e-12: break
        q=r/r.norm()
    T=V.T@torch.stack(HQ,1); e=torch.linalg.eigvalsh((T+T.T)/2)
    return float(e[0]),float(e[-1])

def metrics(logits,y,var=None):
    if var is None: p=logits.sigmoid()
    else:
        nodes,weights=np.polynomial.hermite.hermgauss(24)
        p=((logits[:,None]+(2*var.clamp_min(0))[:,None].sqrt()*torch.tensor(nodes)).sigmoid()*torch.tensor(weights)).sum(1)/math.sqrt(math.pi)
    p=p.clamp(1e-12,1-1e-12)
    ece=0.
    for a in torch.arange(10)/10:
        mask=(p>=a)&(p<a+.1)
        if mask.any(): ece+=float(mask.double().mean()*(p[mask].mean()-y[mask].mean()).abs())
    return dict(nll=float(F.binary_cross_entropy(p,y)),brier=float(((p-y)**2).mean()),accuracy=float(((p>=.5)==y.bool()).double().mean()),ece=ece)

def run(seed,epochs=16):
    torch.manual_seed(seed); w0,f=flatten(Transformer()); alpha=1.
    X,y=data(seed*10+100,96); Q,_=data(seed*10+101,4); T,t=data(seed*10+102,32); O,o=data(seed*10+103,32,1.)
    loss=lambda w:F.binary_cross_entropy_with_logits(f(w,X),y,reduction='sum')+alpha*w.square().sum()/2
    rows=[]
    for method in ['adam','fixed4','fixed8','residual','joint']:
        w=w0.clone(); products=0; accepted=0; queries=0; start=time.perf_counter()
        if method=='adam':
            w.requires_grad_(); opt=torch.optim.Adam([w],lr=.03)
        for _ in range(epochs):
            if method=='adam':
                opt.zero_grad(); loss(w).backward(); opt.step(); accepted+=1; continue
            g=grad(loss)(w).detach(); op=Fisher(f,w,X,alpha)
            if method=='joint':
                # Query is an unlabeled validation logit gradient. Its certified absolute
                # covariance error controls whether extra gradient iterations are spent.
                b=grad(lambda z:f(z,Q).mean())(w).detach(); queries+=1
                _,_,_,qsteps=cg(op,b,8,tol=.1,variance_tol=.1)
                d,_,_,_=cg(op,g,8,tol=.1,min_steps=qsteps)
            else:
                d,_,_,_=cg(op,g,4 if method=='fixed4' else 8,tol=.1 if method=='residual' else None)
            products+=op.calls
            old=loss(w).detach(); rate=1.
            for _ in range(12):
                candidate=w-rate*d
                if loss(candidate)<=old-1e-4*rate*(g@d):
                    w=candidate.detach(); accepted+=1; break
                rate*=.5
        w=w.detach(); seconds=time.perf_counter()-start
        op=Fisher(f,w,X,alpha)
        hvp=lambda v:jvp(grad(loss),(w,),(v,))[1].detach()
        lo,hi=spectrum(hvp,w,seed); flo,fhi=spectrum(op,w,seed)
        # Dense Fisher only for evaluation reference; not used by optimizer or CG.
        J=jacrev(lambda z:f(z,X))(w).detach(); A=J.T@(op.weight[:,None]*J)+alpha*torch.eye(len(w))
        V=jacrev(lambda z:f(z,torch.cat([T,O])))(w).detach(); exact=(V*torch.linalg.solve(A,V.T).T).sum(1)
        common=dict(seed=seed,optimizer=method,parameters=len(w),epochs=epochs,train_objective=float(loss(w)),train_products=products,train_seconds=seconds,accepted=accepted,query_count=queries,hessian_ritz_min=lo,hessian_ritz_max=hi,fisher_ritz_min=flo,fisher_ritz_max=fhi)
        for posterior in ['map','fixed4','fixed8','certified','dense_reference']:
            before=op.calls; bounds=[]; variances=[]
            if posterior not in ['map','dense_reference']:
                for b in V:
                    z,_,bound,_=cg(op,b,4 if posterior=='fixed4' else 8,tol=.1 if posterior=='certified' else None,variance_tol=.1 if posterior=='certified' else None)
                    variances.append(b@z); bounds.append(bound)
                var=torch.stack(variances); assert torch.all((var-exact).abs()<=torch.tensor(bounds)+1e-9)
            else: var=None if posterior=='map' else exact
            for label,x,yy,sl in [('iid',T,t,slice(0,32)),('shift',O,o,slice(32,64))]:
                rows.append(dict(**common,posterior=posterior,split=label,inference_products_total=op.calls-before,variance_rel_error=float(((var[sl]-exact[sl]).abs()/exact[sl].clamp_min(1e-12)).mean()) if var is not None else float('nan'),certificate_met=float((torch.tensor(bounds)[sl]<=.1*var[sl].abs()).double().mean()) if bounds else float('nan'),**metrics(f(w,x),yy,None if var is None else var[sl])))
    return rows

def main():
    p=argparse.ArgumentParser(); p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]); p.add_argument('--epochs',type=int,default=16); p.add_argument('--output',default='results.csv'); a=p.parse_args()
    rows=[r for s in a.seeds for r in run(s,a.epochs)]
    with open(a.output,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print('Rows:',len(rows))
if __name__=='__main__': main()
