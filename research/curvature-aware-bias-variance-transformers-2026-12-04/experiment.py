import numpy as np
import torch
from torch import nn
import json

torch.set_num_threads(1)
DT = torch.float64
SEEDS = range(12)
GRID = [0.0001, 0.001, 0.01, 0.1, 1.0]

def stats():
    rng = np.random.default_rng(0)
    x = rng.normal(2, 1, (20000, 10))
    mle = x.mean(1)
    map_ = 10*mle/11
    return {k: [float(np.mean(v)-2), float(np.var(v)), float(np.mean((v-2)**2))] for k,v in [('MLE',mle),('MAP',map_)]}

def descent():
    out = {}
    for p in [8,16,24,30,32,34,40,64,128]:
        rows=[]
        for seed in SEEDS:
            rng=np.random.default_rng(seed)
            X=rng.normal(size=(32,p)); T=rng.normal(size=(512,p))
            b=np.zeros(p); b[:4]=0.5
            y=X@b+rng.normal(0,0.3,32)
            w=np.linalg.pinv(X)@y
            rows.append([np.mean((X@w-y)**2),np.mean((T@(w-b))**2)])
        out[p]=np.median(rows,axis=0).tolist()
    return out

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Linear(4,48)
        self.att=nn.MultiheadAttention(48,4,batch_first=True)
        self.norm=nn.LayerNorm(48)
        self.ff=nn.Sequential(nn.Linear(48,96),nn.GELU(),nn.Linear(96,48))
        self.norm2=nn.LayerNorm(48)
    def forward(self,x):
        z=self.emb(x); a,_=self.att(z,z,z,need_weights=False)
        z=self.norm(z+a)
        return self.norm2(z+self.ff(z)).mean(1)

def lanczos(A, v, m):
    q=v/np.linalg.norm(v); Q=[]; al=[]; be=[]; beta=0.; prev=np.zeros_like(q)
    for j in range(m):
        Q.append(q); z=A(q)-beta*prev; alpha=q@z; z=z-alpha*q
        for u in Q: z-=u*(u@z)
        al.append(alpha); beta=np.linalg.norm(z)
        if j==m-1 or beta<1e-12: break
        be.append(beta); prev,q=q,z/beta
    return np.linalg.eigvalsh(np.diag(al)+np.diag(be,1)+np.diag(be,-1))

def transformer():
    torch.manual_seed(7); encoder=Encoder().to(dtype=DT).eval()
    def data(seed,n):
        rng=np.random.default_rng(seed); x=rng.normal(size=(n,6,4))
        y=x[:,:,0].mean(1)+0.4*np.sin(x[:,:,1]).mean(1)+0.3*(x[:,:,2]*x[:,:,3]).mean(1)
        with torch.no_grad(): X=encoder(torch.tensor(x,dtype=DT)).numpy()
        return X,y,rng.normal(0,0.2,n)
    T,f,_=data(5000,512); preds={k:[] for k in ['ridgeless','ridge','adaptive']}; checks={}; selected=[]
    for seed in SEEDS:
        X,y,e=data(seed,32); V,g,ev=data(seed+1000,128); y=y+e; g=g+ev
        mu=X.mean(0); ym=y.mean(); X=X-mu; V=V-mu; TT=T-mu; z=y-ym
        H=X.T@X/len(X); s,U=np.linalg.eigh(H); s=np.maximum(s,0); rhs=U.T@X.T@z/len(X)
        # Scale-dependent anisotropy: freeze penalties from training features only.
        delta=max(s.mean(),1e-8); weights=1/(s+delta); weights=weights/weights.mean()
        preds['ridgeless'].append(TT@(np.linalg.pinv(X)@z)+ym)
        choice=[]
        for name,a in [('ridge',np.ones_like(s)),('adaptive',weights)]:
            candidates=[U@(rhs/(s+lam*a)) for lam in GRID]
            i=int(np.argmin([np.mean((V@w+ym-g)**2) for w in candidates])); choice.append(GRID[i]); preds[name].append(TT@candidates[i]+ym)
        selected.append(choice)
        if seed==0:
            Xt=torch.tensor(X,dtype=DT); yt=torch.tensor(z,dtype=DT); w=torch.zeros(X.shape[1],dtype=DT,requires_grad=True)
            v=np.random.default_rng(99).normal(size=X.shape[1]); vt=torch.tensor(v,dtype=DT)
            loss=((Xt@w-yt)**2).mean()/2; grad=torch.autograd.grad(loss,w,create_graph=True)[0]
            hv=torch.autograd.grad(grad@vt,w)[0].numpy()
            ritz=lanczos(lambda a:H@a,v,24)
            checks={'hvp_max_abs_error':float(np.max(np.abs(hv-H@v))), 'largest_eigenvalue_exact':float(s[-1]),'largest_eigenvalue_lanczos':float(ritz[-1]),'numerical_rank':int(np.linalg.matrix_rank(X))}
    metrics={}
    for k,p in preds.items():
        p=np.array(p); b=np.mean((p.mean(0)-f)**2); v=np.var(p,axis=0).mean(); mse=np.mean((p-f)**2)
        metrics[k]={'bias_squared':float(b),'variance':float(v),'noiseless_mse':float(mse),'decomposition_error':float(abs(mse-b-v))}
    return {'metrics':metrics,'checks':checks,'selected_lambdas':selected,'encoder_parameters':sum(p.numel() for p in encoder.parameters())}

if __name__=='__main__':
    print(json.dumps({'versions':{'numpy':np.__version__,'torch':torch.__version__},'stats_bias_var_mse':stats(),'double_descent_median_train_test':descent(),'transformer':transformer()},indent=2))
