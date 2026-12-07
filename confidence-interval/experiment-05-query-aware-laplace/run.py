import numpy as np, torch, csv
from torch import nn
from scipy.special import expit
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, cg
from pathlib import Path
torch.set_num_threads(1)
def lanczos(mv,d,m,rng):
    q=rng.normal(size=d); q/=np.linalg.norm(q); Q=[]; a=[]; b=[]; prev=np.zeros(d); beta=0.
    for j in range(m):
        Q.append(q); z=mv(q)-beta*prev; a.append(q@z); z-=a[-1]*q
        B=np.column_stack(Q); z-=B@(B.T@z); z-=B@(B.T@z)
        beta=np.linalg.norm(z)
        if beta<1e-11 or j==m-1: break
        b.append(beta); prev,q=q,z/beta
    T=np.diag(a)+np.diag(b,1)+np.diag(b,-1); l,V=np.linalg.eigh(T); return l[::-1],np.column_stack(Q)@V[:,::-1]
def main():
 rows=[]
 for seed in [7,17,27,37,47]:
    rng=np.random.default_rng(seed); torch.manual_seed(seed)
    enc=nn.Sequential(nn.Linear(2,32),nn.TransformerEncoderLayer(32,4,64,dropout=0,batch_first=True)); head=nn.Linear(32,1); pos=torch.randn(4,32)*.1
    def data(n,shift=0):
        x=rng.normal(size=(n,4,2))+shift; y=rng.binomial(1,expit(1.5*x[:,0,0]*x[:,1,1]+x[:,2,0]-.7*x[:,3,1])); return torch.tensor(x,dtype=torch.float32),y
    def f(x):return enc[1](enc[0](x)+pos).mean(1)
    x,y=data(400); opt=torch.optim.Adam(list(enc.parameters())+list(head.parameters()),lr=.01)
    for _ in range(60):
        opt.zero_grad(); loss=nn.functional.binary_cross_entropy_with_logits(head(f(x)).flatten(),torch.tensor(y,dtype=torch.float32));loss.backward();opt.step()
    def feat(n,shift=0):
        x,y=data(n,shift)
        with torch.no_grad(): X=f(x).numpy().astype(float)
        return np.column_stack([X,np.ones(n)]),y
    X,y=feat(300); V,_=feat(40); T,yt=feat(500); O,yo=feat(500,1.5); d=X.shape[1]; alpha=1.
    def obj(b):z=X@b;return np.logaddexp(0,z).sum()-y@z+b@b/2
    def grad(b):return X.T@(expit(X@b)-y)+b
    b=minimize(obj,np.zeros(d),jac=grad,method='BFGS').x; assert np.max(np.abs(grad(b)))<1e-4
    p=expit(X@b); w=p*(1-p); calls=[0]
    def mv(v):calls[0]+=1;return X.T@(w*(X@v))
    H=LinearOperator((d,d),matvec=lambda v:mv(v)+v,dtype=float)
    def solve(q):
        s,info=cg(H,q,rtol=1e-10,atol=0,maxiter=200);assert info==0;return s
    l,U=lanczos(mv,d,24,rng); l=np.maximum(l,0); lanczos_calls=calls[0]; diag=1+(X*X).T@w
    # independent probes for trace; independent validation queries for CG tail regression
    probes=rng.choice([-1.,1.],size=(32,d)); trace=np.mean([z@mv(z) for z in probes]); refV=np.array([q@solve(q) for q in V]); refcalls=calls[0]-lanczos_calls-32
    G=X.T@(w[:,None]*X); C=np.linalg.inv(G+np.eye(d)); assert np.allclose(refV,np.einsum('ij,jk,ik->i',V,C,V),rtol=1e-7)
    def parts(F,k):
        a=F@U[:,:k]; return (a*a)@(1/(1+l[:k])),np.maximum(0,(F*F).sum(1)-(a*a).sum(1))
    configs=[]
    for k in [2,4,8,12,16]:
        a,t=parts(V,k); c=np.clip(t@(refV-a)/max(t@t,1e-20),1e-10,1.); tau=1/c-1
        err=np.mean(np.abs(a+c*t-refV)/refV); configs.append((k,c,err))
    chosen=next((z for z in configs if z[2]<=.05),min(configs,key=lambda z:z[2]))
    for split,F in [('ID',T),('Shift',O)]:
        exact=np.einsum('ij,jk,ik->i',F,C,F)
        for k,c,ve in configs:
            a,t=parts(F,k); trtau=max(0,(trace-l[:k].sum())/(d-k))
            for method,pred in [('PriorTail',a+t),('TraceTail',a+t/(1+trtau)),('QueryTail',a+c*t)]:
                rows.append([seed,split,k,method,1/c-1 if method=='QueryTail' else trtau if method=='TraceTail' else 0,ve,np.mean(np.abs(pred-exact)/exact),int(k==chosen[0]),lanczos_calls,refcalls])
        rows.append([seed,split,0,'Diagonal',0,0,np.mean(np.abs((F*F)@(1/diag)-exact)/exact),0,lanczos_calls,refcalls])
 with Path(__file__).with_name('results.csv').open('w') as f:
    wr=csv.writer(f);wr.writerow('seed,split,rank,method,tau,query_validation_error,test_relative_error,selected_rank,lanczos_calls,validation_cg_calls'.split(','));wr.writerows(rows)
if __name__=='__main__':main()
