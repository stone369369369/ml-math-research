"""Tiny ViT all-parameter linearized Laplace, matrix-free GGN and adaptive Krylov."""
import argparse,csv,math,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call,jvp,vjp,jacrev,vmap,grad
from torchvision import datasets
from scipy.sparse.linalg import LinearOperator,cg


class TinyViT(nn.Module):
    def __init__(self,channels=1,width=12):
        super().__init__(); self.width=width; self.patch=nn.Linear(channels*16,width); self.pos=nn.Parameter(torch.zeros(1,16,width)); self.norm1=nn.LayerNorm(width); self.qkv=nn.Linear(width,3*width); self.proj=nn.Linear(width,width); self.norm2=nn.LayerNorm(width); self.ff=nn.Sequential(nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width)); self.norm3=nn.LayerNorm(width); self.head=nn.Linear(width,10)
        nn.init.normal_(self.pos,std=.02)
    def forward(self,x):
        n,c,_,_=x.shape; z=x.reshape(n,c,4,4,4,4).permute(0,2,4,1,3,5).reshape(n,16,c*16)
        z=self.patch(z)+self.pos; q,k,v=self.qkv(self.norm1(z)).reshape(n,16,3,2,self.width//2).permute(2,0,3,1,4).unbind(0)
        a=(q@k.transpose(-2,-1)/math.sqrt(self.width//2)).softmax(-1); z=z+self.proj((a@v).transpose(1,2).reshape(n,16,self.width)); z=z+self.ff(self.norm2(z)); return self.head(self.norm3(z).mean(1))


def flat_function(model):
    names=[]; shapes=[]; sizes=[]; values=[]
    for name,p in model.named_parameters(): names.append(name); shapes.append(p.shape); sizes.append(p.numel()); values.append(p.detach().flatten())
    theta=torch.cat(values)
    def f(w,x):
        params={name:a.reshape(shape) for name,a,shape in zip(names,w.split(sizes),shapes)}
        return functional_call(model,params,(x,))
    return theta,f


def helmert(device,dtype):
    B=torch.zeros(10,9,device=device,dtype=dtype)
    for j in range(9): B[:j+1,j]=1/math.sqrt((j+1)*(j+2)); B[j+1,j]=-(j+1)/math.sqrt((j+1)*(j+2))
    return B


class GGN:
    def __init__(self,f,w,X,scale=1.):
        self.fn=lambda z:f(z,X); self.w=w; self.scale=scale; self.calls=0
        logits,self.pull=vjp(self.fn,w); self.p=logits.detach().softmax(-1)
    def __call__(self,v):
        self.calls+=1; _,a=jvp(self.fn,(self.w,),(v,)); Sa=self.p*(a-(self.p*a).sum(-1,keepdim=True)); return (self.scale*self.pull(Sa)[0]).detach()


def exact_hvp(f,w,X,y,v,alpha):
    loss=lambda z:F.cross_entropy(f(z,X),y,reduction='sum')+alpha*z.square().sum()/2
    return jvp(grad(loss),(w,),(v,))[1]


def jacobian(f,w,X,B=None):
    fn=lambda z,x:f(z,x.unsqueeze(0))[0] if B is None else f(z,x.unsqueeze(0))[0]@B
    return vmap(jacrev(fn,argnums=0),in_dims=(None,0))(w,X).detach()


def curvature_factor(J,p,scale):
    S=torch.diag_embed(p)-p[:,:,None]*p[:,None,:]; e,U=torch.linalg.eigh(S); R=(U*e.clamp_min(0).sqrt()[:,None,:])@U.transpose(-2,-1)
    return (math.sqrt(scale)*(R@J)).flatten(0,1)


def dual_reference(A,alpha):
    # C=(alpha I+A^T A)^-1 via an output-space factor, no dense parameter Hessian.
    L=torch.linalg.cholesky(torch.eye(len(A),device=A.device,dtype=A.dtype)+A@A.T/alpha)
    def solve(Q): return Q/alpha-(torch.cholesky_solve((A@Q)/alpha,L).T@A).T/alpha
    return solve


def joint_reference(op,J,alpha,rtol=1e-5):
    d=J.shape[-1]; calls=op.calls; w=op.w
    H=LinearOperator((d,d),matvec=lambda v:(op(torch.as_tensor(v,device=w.device,dtype=w.dtype))+alpha*torch.as_tensor(v,device=w.device,dtype=w.dtype)).cpu().numpy(),dtype=np.float64)
    out=[]; residuals=[]
    for j in J:
        cols=[]
        for q in j:
            b=q.cpu().numpy().astype(np.float64); sol,info=cg(H,b,rtol=rtol,atol=0,maxiter=400)
            if info: raise RuntimeError(f'CG did not converge: {info}')
            residuals.append(float(np.linalg.norm(H@sol-b)/max(np.linalg.norm(b),1e-12))); cols.append(torch.as_tensor(sol,device=w.device,dtype=w.dtype))
        C=j@torch.stack(cols,dim=1); out.append((C+C.T)/2)
    return torch.stack(out),op.calls-calls,max(residuals)


def matrix_free_dual_diagnostic(op,J,alpha):
    """Shared output-space solve from JVP/VJP, without materializing A or H."""
    S=torch.diag_embed(op.p)-op.p[:,:,None]*op.p[:,None,:]; e,U=torch.linalg.eigh(S)
    R=(U*e.clamp_min(0).sqrt()[:,None,:])@U.transpose(-2,-1)*math.sqrt(op.scale)
    m=op.p.numel(); dtype=op.w.dtype; device=op.w.device; jvp_calls=vjp_calls=0
    def A(v):
        nonlocal jvp_calls
        jvp_calls+=1; _,z=jvp(op.fn,(op.w,),(v,)); return (R@z.unsqueeze(-1)).flatten().detach()
    def AT(u):
        nonlocal vjp_calls
        vjp_calls+=1; return op.pull((R@u.reshape_as(op.p).unsqueeze(-1)).squeeze(-1))[0].detach()
    E=torch.eye(m,device=device,dtype=dtype); K=torch.stack([A(AT(q)) for q in E],dim=1); K=(K+K.T)/2
    L=torch.linalg.cholesky(E+K/alpha); out=[]
    for Q in J:
        AQ=torch.stack([A(q) for q in Q],dim=1)
        C=Q@Q.T/alpha-AQ.T@torch.cholesky_solve(AQ,L)/(alpha*alpha); out.append((C+C.T)/2)
    return torch.stack(out),jvp_calls,vjp_calls,m*m*8


def project(J,U): return J@U


def covariance(J,U,values,alpha,tail):
    Z=project(J,U); return tail*(J@J.transpose(-2,-1))+(Z*(1/(alpha+values)-tail))@Z.transpose(-2,-1)


def fit_tail(J,ref,U,values,alpha):
    Z=J@U; head=(Z/(alpha+values))@Z.transpose(-2,-1); tail=J@J.transpose(-2,-1)-Z@Z.transpose(-2,-1)
    norm=ref.norm(dim=(1,2)).clamp_min(1e-12)[:,None,None]; a=tail/norm; b=(ref-head)/norm
    return float((a.mul(b).sum()/a.square().sum().clamp_min(1e-20)).clamp(1/(alpha+values[-1]),1/alpha))


def rel_error(C,R): return float(((C-R).norm(dim=(1,2))/R.norm(dim=(1,2)).clamp_min(1e-12)).mean())


def synchronize(device):
    if device.type=='cuda': torch.cuda.synchronize(device)


def lanczos(op,cal,calref,val,valref,alpha,budget,seed,adaptive,target=.10):
    """Fully reorthogonalized incremental Krylov sequence; true early stop."""
    device=op.w.device; generator=torch.Generator(device=device).manual_seed(seed); q=torch.randn(op.w.shape,generator=generator,device=device,dtype=op.w.dtype); q/=q.norm()
    Q=[]; AQ=[]; checkpoints=[]; start=time.perf_counter(); prior_calls=op.calls
    for step in range(1,budget+1):
        Q.append(q); Aq=op(q); AQ.append(Aq); V=torch.stack(Q,dim=1); AV=torch.stack(AQ,dim=1)
        if step in (4,8,16,32,64) or step==budget:
            T=V.T@AV; vals,Z=torch.linalg.eigh((T+T.T)/2); order=torch.argsort(vals,descending=True); vals=vals[order].clamp_min(0); Z=Z[:,order]; U=V@Z
            r=(AV@Z-U*vals).norm(dim=0)/vals.clamp_min(1e-9); tail=fit_tail(cal,calref,U,vals,alpha); err=rel_error(covariance(val,U,vals,alpha,tail),valref)
            checkpoints.append(dict(step=step,validation_error=err,top_ritz_residual=float(r[0]),max_ritz_residual=float(r.max()),tail=tail))
            if adaptive and err<=target: break
        q=Aq
        for _ in range(2): q=q-V@(V.T@q)
        if q.norm()<1e-10:
            # Exact breakdown: use the last checkpoint if present, otherwise evaluate here.
            if not checkpoints or checkpoints[-1]['step']!=step:
                T=V.T@AV; vals,Z=torch.linalg.eigh((T+T.T)/2); vals=vals.flip(0).clamp_min(0); U=V@Z.flip(1); tail=fit_tail(cal,calref,U,vals,alpha); err=rel_error(covariance(val,U,vals,alpha,tail),valref); checkpoints.append(dict(step=step,validation_error=err,top_ritz_residual=0.,max_ritz_residual=0.,tail=tail))
            break
        q=q/q.norm()
    synchronize(device); return U,vals,tail,checkpoints,time.perf_counter()-start,op.calls-prior_calls


def ella(J,A,alpha,k,seed):
    # ELLA Algorithms 1-2 on the shared curvature subset: random (image, output) anchors.
    gen=torch.Generator(device=J.device).manual_seed(seed); J=J.flatten(0,1); ids=torch.randperm(len(J),generator=gen,device=J.device)[:min(2*k,len(J))]; anchors=J[ids]; e,V=torch.linalg.eigh(anchors@anchors.T); idx=torch.argsort(e,descending=True)[:k]; idx=idx[e[idx]>1e-10]; U=anchors.T@V[:,idx]/e[idx].sqrt(); AU=A@U
    R=torch.linalg.cholesky(AU.T@AU+alpha*torch.eye(len(idx),device=A.device,dtype=A.dtype)); return torch.linalg.solve_triangular(R,U.T,upper=False).T


def faller(Jval,solve,k):
    J=Jval.flatten(0,1); A=solve(J.T); K=J@A; values,U=torch.linalg.eigh((K+K.T)/2); ids=torch.argsort(values,descending=True)[:k]; ids=ids[values[ids]>1e-10]; return A@U[:,ids]/values[ids].sqrt()


def predict(logits,Jcov,B,noise):
    if Jcov is None: return logits.softmax(-1)
    e,V=torch.linalg.eigh((Jcov+Jcov.transpose(-2,-1))/2); root=(V*e.clamp_min(0).sqrt()[:,None,:])@V.transpose(-2,-1); z=logits[:,None,:]+(root@noise.T).transpose(1,2)@B.T; return z.softmax(-1).mean(1)


def metrics(p,y):
    conf,pred=p.max(1); good=pred==y; ece=0.
    for i in range(10):
        mask=(conf>=i/10)&(conf<((i+1)/10 if i<9 else 1.000001))
        if mask.any(): ece+=float(mask.float().mean()*abs(conf[mask].mean()-good[mask].float().mean()))
    return dict(nll=float(-p[torch.arange(len(y),device=y.device),y].clamp_min(1e-12).log().mean()),brier=float((p-F.one_hot(y,10)).square().sum(-1).mean()),accuracy=float(good.float().mean()),ece=ece)


def load(name,root,seed,n,test_n,device):
    D={'MNIST':datasets.MNIST,'FashionMNIST':datasets.FashionMNIST,'CIFAR10':datasets.CIFAR10}[name]
    train=D(root,train=True,download=True); test=D(root,train=False,download=True); gen=torch.Generator().manual_seed(seed)
    def take(ds,idx):
        x=torch.as_tensor(ds.data)[idx].float()/255; y=torch.as_tensor(ds.targets)[idx].long()
        x=x.unsqueeze(1) if x.ndim==3 else x.permute(0,3,1,2)
        return (F.interpolate(x,size=(16,16),mode='bilinear',align_corners=False)*2-1).to(device),y.to(device)
    idx=torch.randperm(len(train),generator=gen); T,y=take(train,idx[:n]); V,_=take(train,idx[n:n+16]); X,Y=take(test,torch.randperm(len(test),generator=gen)[:test_n]); return T,y,V,X,Y


def experiment(args,name,seed):
    torch.manual_seed(seed); device=torch.device(args.device); alpha=args.alpha; X,y,V,T,t=load(name,args.data,seed,args.train,args.test,device)
    model=TinyViT(X.shape[1],args.width).to(device); optimizer=torch.optim.Adam(model.parameters(),lr=.003)
    for epoch in range(args.epochs):
        for ids in torch.randperm(len(X),device=device).split(64):
            optimizer.zero_grad(); loss=F.cross_entropy(model(X[ids]),y[ids])+alpha/(2*len(X))*sum(p.square().sum() for p in model.parameters()); loss.backward(); optimizer.step()
    model=model.eval().double(); X=X.double(); V=V.double(); T=T.double(); w,f=flat_function(model); B=helmert(device,w.dtype); S=X[:args.curvature]; scale=len(X)/len(S); op=GGN(f,w,S,scale)
    # Explicit Jacobians only for finite pilot benchmarks/diagnostic query rows, never d-by-d precision.
    synchronize(device); start=time.perf_counter(); J=jacobian(f,w,S); A=curvature_factor(J,op.p,scale); solve=dual_reference(A,alpha); JV=jacobian(f,w,V,B); JT=jacobian(f,w,T,B); logits=f(w,T).detach(); ref=JT@solve(JT.flatten(0,1).T).T.reshape_as(JT).transpose(-2,-1); synchronize(device); ref_seconds=time.perf_counter()-start
    # Two images for calibration, two independent images for stopping; all 9 contrast rows per image.
    synchronize(device); start=time.perf_counter(); dual_jvp=dual_vjp=dual_bytes=0
    if args.diagnostic=='cg':
        calref,cal_calls,cal_res=joint_reference(op,JV[:2],alpha); valref,val_calls,val_res=joint_reference(op,JV[2:4],alpha); diagnostics=cal_calls+val_calls; cg_res=max(cal_res,val_res)
    else:
        K,dual_jvp,dual_vjp,dual_bytes=matrix_free_dual_diagnostic(op,JV[:4],alpha); calref=K[:2]; valref=K[2:]; diagnostics=0; cg_res=''
    synchronize(device); diagnostic_seconds=time.perf_counter()-start
    check=JV[:4]@solve(JV[:4].flatten(0,1).T).T.reshape_as(JV[:4]).transpose(-2,-1); diagnostic_error=rel_error(torch.cat((calref,valref)),check)
    gen=torch.Generator(device=device).manual_seed(seed+1000); noise=torch.randn(128,9,generator=gen,device=device,dtype=w.dtype); noise=torch.cat((noise,-noise)); rp=predict(logits,ref,B,noise); rows=[]; traces=[]
    def row(method,k,C,secs,products,storage,met=True,ve=0.,peak=None):
        p=predict(logits,C,B,noise); uses_diag='Adaptive' in method or 'Calibrated' in method
        r=dict(dataset=name,seed=seed,train=len(X),curvature=len(S),test=len(T),parameters=w.numel(),method=method,rank=k,cov_error=1. if C is None else rel_error(C,ref),pred_mae=float((p-rp).abs().mean()),build_seconds=secs,hvp_calls=products,diagnostic_calls=diagnostics if uses_diag else 0,storage_bytes=storage,validation_error=ve,target_met=met,cuda_peak_bytes=peak if peak is not None else '',cg_max_residual=cg_res,dual_diagnostic_jvp=dual_jvp if uses_diag else 0,dual_diagnostic_vjp=dual_vjp if uses_diag else 0,dual_workspace_bytes=dual_bytes if uses_diag else 0,diagnostic_reference_error=diagnostic_error); r.update(metrics(p,t)); rows.append(r)
    row('MAP',0,None,0.,0,0); row('DualReference',w.numel(),ref,ref_seconds,0,A.numel()*8+len(A)**2*8)
    D=alpha+A.square().sum(0); row('Diagonal',0,(JT/D)@JT.transpose(-2,-1),ref_seconds,0,D.numel()*8)
    adaptive_rank=None
    for mode in ((True,False) if args.diagnostic=='cg' else (True,)):
        if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
        U,e,c,trace,secs,calls=lanczos(op,JV[:2],calref,JV[2:4],valref,alpha,args.budget,seed+7,mode,args.target); peak=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None
        label=('DualAdaptiveJoint' if args.diagnostic=='dual' else 'AdaptiveJoint') if mode else 'FixedCalibrated'; k=len(e); last=trace[-1]; row(label,k,covariance(JT,U,e,alpha,c),secs+diagnostic_seconds,calls+diagnostics,(U.numel()+e.numel()+1)*8,last['validation_error']<=args.target,last['validation_error'],peak)
        for item in trace: traces.append(dict(dataset=name,seed=seed,method=label,**item))
        if mode:
            adaptive_rank=k
            if args.diagnostic=='dual': row('MatchedPriorTail',k,covariance(JT,U,e,alpha,1/alpha),secs,calls,(U.numel()+e.numel()+1)*8)
        else: row('FixedPriorTail',k,covariance(JT,U,e,alpha,1/alpha),secs,calls,(U.numel()+e.numel()+1)*8)
    for k in (sorted(set((adaptive_rank,args.budget))) if args.diagnostic=='cg' else []):
        start=time.perf_counter(); L=ella(J,A,alpha,k,seed+9); C=(JT@L)@(JT@L).transpose(-2,-1); synchronize(device); row('ELLA_subset',L.shape[1],C,time.perf_counter()-start+ref_seconds,0,L.numel()*8)
        start=time.perf_counter(); L=faller(JV[4:],solve,k); C=(JT@L)@(JT@L).transpose(-2,-1); synchronize(device); row('Faller_oracle',L.shape[1],C,time.perf_counter()-start+ref_seconds,0,L.numel()*8)
    print(name,seed,'parameters',w.numel(),'rows',len(rows),'adaptive rank',adaptive_rank,'GGN calls',op.calls,flush=True)
    return rows,traces


def write(path,rows):
    with path.open('w',newline='') as f: writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='datasets'); p.add_argument('--datasets',nargs='+',default=['MNIST','FashionMNIST','CIFAR10']); p.add_argument('--seeds',nargs='+',type=int,default=[0]); p.add_argument('--train',type=int,default=1200); p.add_argument('--test',type=int,default=64); p.add_argument('--curvature',type=int,default=12); p.add_argument('--epochs',type=int,default=15); p.add_argument('--width',type=int,default=12); p.add_argument('--budget',type=int,default=96); p.add_argument('--alpha',type=float,default=20.); p.add_argument('--target',type=float,default=.10); p.add_argument('--device',default='cpu'); p.add_argument('--threads',type=int,default=1); p.add_argument('--tag',default=''); p.add_argument('--diagnostic',choices=['cg','dual'],default='cg'); a=p.parse_args(); torch.set_num_threads(a.threads); rows=[]; traces=[]; root=Path(__file__).parent
    for name in a.datasets:
        for seed in a.seeds:
            r,t=experiment(a,name,seed); rows.extend(r); traces.extend(t); suffix='_'+a.tag if a.tag else ''; write(root/f'results{suffix}.csv',rows); write(root/f'krylov{suffix}.csv',traces)


if __name__=='__main__': main()
