import json
import numpy as np
import torch
from torch import nn
from scipy.stats import wilcoxon
torch.set_num_threads(1)
DT=torch.float64
METHODS=('none','l2','adaptive')
N=30; STEPS=60; LAM=.003
class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.emb=nn.Linear(4,16); self.qkv=nn.Linear(16,48); self.out=nn.Linear(16,16); self.n1=nn.LayerNorm(16); self.n2=nn.LayerNorm(16); self.ff=nn.Sequential(nn.Linear(16,32),nn.GELU(),nn.Linear(32,16)); self.head=nn.Linear(16,1)
    def forward(self,x,mask=None,ret=False):
        z=self.emb(x); B,T,D=z.shape
        q,k,v=self.qkv(z).reshape(B,T,3,4,4).permute(2,0,3,1,4)
        h=(q@k.transpose(-1,-2)/2).softmax(-1)@v
        if mask is not None: h=h*mask[None,:,None,None]
        z=self.n1(z+self.out(h.transpose(1,2).reshape(B,T,D))); y=self.head(self.n2(z+self.ff(z)).mean(1)).squeeze(-1)
        return (y,h) if ret else y

def data(seed,n):
    r=np.random.default_rng(seed); x=r.normal(size=(n,6,4)); f=x[:,:,0].mean(1)+.4*np.sin(x[:,:,1]).mean(1)+.3*(x[:,:,2]*x[:,:,3]).mean(1)
    return tuple(torch.tensor(v,dtype=DT) for v in (x,f,f+r.normal(0,.2,n)))
def flat(xs): return torch.cat([x.reshape(-1) for x in xs])
def jac(m,x):
    y=m(x); j=torch.autograd.grad(y,tuple(m.parameters()),grad_outputs=torch.eye(len(x),dtype=DT),is_grads_batched=True)
    return torch.cat([v.reshape(len(x),-1) for v in j],1).detach()
def weights(m,x):
    d=jac(m,x).square().mean(0); w=1/(d+d.mean().clamp_min(1e-8)); w=(w/w.mean()).clamp(.1,10); return w/w.mean()
def train(seed,method,x,y):
    torch.manual_seed(seed+700); m=Model().to(DT); opt=torch.optim.Adam(m.parameters(),lr=.005); w=torch.ones_like(flat(m.parameters()))
    for t in range(STEPS):
        if method=='adaptive' and t%30==0: w=weights(m,x)
        opt.zero_grad(); loss=(m(x)-y).square().mean()/2
        if method!='none': loss=loss+LAM/2*(w*flat(m.parameters()).square()).sum()
        loss.backward(); opt.step()
    return m

def curvature(m,x,y):
    p=tuple(m.parameters()); g=flat(torch.autograd.grad((m(x)-y).square().mean()/2,p,create_graph=True)); dim=g.numel()
    def hv(v): return flat(torch.autograd.grad(g@v,p,retain_graph=True)).detach()
    rng=torch.Generator().manual_seed(123); v=torch.randn(dim,generator=rng,dtype=DT); v=v/v.norm(); q=v; Q=[]; al=[]; be=[]; prev=torch.zeros_like(q); beta=0.
    for j in range(20):
        Q.append(q); z=hv(q)-beta*prev; a=q@z; z=z-a*q
        for u in Q: z=z-(u@z)*u
        al.append(float(a)); beta=float(z.norm())
        if j==19 or beta<1e-12: break
        be.append(beta); prev,q=q,z/beta
    eig=np.linalg.eigvalsh(np.diag(al)+np.diag(be,1)+np.diag(be,-1)); probes=[torch.randint(0,2,(dim,),generator=rng).to(DT)*2-1 for _ in range(8)]; trace=float(np.mean([float(z@hv(z)) for z in probes])); hv0=hv(v)
    theta=flat(p).detach().clone(); eps=1e-5
    def setvec(a):
        with torch.no_grad():
            i=0
            for t in p: t.copy_(a[i:i+t.numel()].reshape_as(t)); i+=t.numel()
    def grad(a):
        setvec(a); return flat(torch.autograd.grad((m(x)-y).square().mean()/2,p)).detach()
    fd=(grad(theta+eps*v)-grad(theta-eps*v))/(2*eps); setvec(theta)
    J=jac(m,x); G=J*(m(x).detach()-y)[:,None]; G=G-G.mean(0)
    return dict(ritz_min=float(eig[0]),ritz_max=float(eig[-1]),trace=trace,hvp_relative_error=float((fd-hv0).norm()/hv0.norm().clamp_min(1e-12)),gradient_cov_trace=float(G.square().sum()/(len(x)-1)),ggn_trace=float(J.square().sum()/len(x)))
def ablate(m,v,t,ft):
    with torch.no_grad():
        _,h=m(v,ret=True); h=h.transpose(0,1).reshape(4,-1); h=h-h.mean(1,keepdim=True); h=nn.functional.normalize(h,dim=1); sim=(h@h.T).abs(); sim.fill_diagonal_(0); chosen=int(sim.mean(1).argmax()); b=float((m(t)-ft).square().mean()); errors=[]
        for j in range(4):
            mask=torch.ones(4,dtype=DT); mask[j]=0; errors.append(float((m(t,mask)-ft).square().mean())-b)
        return dict(chosen=chosen,similarity=float(sim.sum()/12),selected_delta=errors[chosen],uniform_delta=float(np.mean(errors)),all_deltas=errors)
def paired(a,b):
    d=np.asarray(a)-np.asarray(b); r=np.random.default_rng(2026); boot=d[r.integers(0,len(d),(20000,len(d)))].mean(1)
    return dict(mean_delta=float(d.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),wilcoxon_p=float(wilcoxon(d).pvalue))
def main():
    T,F,_=data(9000,512); rows=[]; preds={k:[] for k in METHODS}
    for seed in range(N):
        x,f,y=data(seed,48); v,fv,yv=data(seed+1000,128); row={'seed':seed}
        for method in METHODS:
            m=train(seed,method,x,y)
            with torch.no_grad():
                pred=m(T); preds[method].append(pred.numpy()); item=dict(test_mse=float((pred-F).square().mean()),train_mse=float((m(x)-y).square().mean()),val_mse=float((m(v)-yv).square().mean()))
            item['ablation']=ablate(m,v,T,F)
            if seed<5: item['curvature']=curvature(m,x,y)
            row[method]=item
        rows.append(row)
    summary={}
    for k in METHODS:
        p=np.array(preds[k]); f=F.numpy(); summary[k]=dict(bias2=float(np.mean((p.mean(0)-f)**2)),variance=float(p.var(0).mean()),mse=float(np.mean((p-f)**2)),train_mse=float(np.mean([r[k]['train_mse'] for r in rows])),ablation_selected_delta=float(np.mean([r[k]['ablation']['selected_delta'] for r in rows])),ablation_uniform_delta=float(np.mean([r[k]['ablation']['uniform_delta'] for r in rows])),curvature={key:float(np.mean([r[k]['curvature'][key] for r in rows[:5]])) for key in rows[0][k]['curvature']})
    tests={'adaptive_vs_l2':paired([r['adaptive']['test_mse'] for r in rows],[r['l2']['test_mse'] for r in rows]),'adaptive_vs_none':paired([r['adaptive']['test_mse'] for r in rows],[r['none']['test_mse'] for r in rows]),'adaptive_head_selection':paired([r['adaptive']['ablation']['selected_delta'] for r in rows],[r['adaptive']['ablation']['uniform_delta'] for r in rows])}
    print(json.dumps(dict(config=dict(seeds=N,steps=STEPS,lambda_=LAM,parameters=sum(p.numel() for p in Model().parameters()),numpy=np.__version__,torch=torch.__version__),summary=summary,tests=tests,rows=rows),indent=2))
if __name__=='__main__': main()
