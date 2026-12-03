"""Real-image multiclass last-layer Laplace: matched and held-out corruption tests."""
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.linalg import helmert, cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
from scipy.sparse.linalg import LinearOperator, eigsh, cg
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier


B=helmert(10,full=False).T  # ten class logits, nine orthonormal contrasts


def fit_head(X,y,alpha):
    def loss(w):
        W=w.reshape(9,-1); z=X@W.T@B.T; p=softmax(z,axis=1)
        value=np.sum(logsumexp(z,axis=1)-z[np.arange(len(y)),y])+alpha*(w@w)/2
        p[np.arange(len(y)),y]-=1
        g=((p@B).T@X).ravel()+alpha*w
        return value,g
    r=minimize(loss,np.zeros(9*X.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-13,'gtol':1e-8})
    if np.linalg.norm(loss(r.x)[1],np.inf)/len(y)>1e-7: raise RuntimeError('Head did not converge')
    return r.x.reshape(9,-1)


class Curvature:
    def __init__(self,X,W,alpha):
        self.X=X; self.alpha=alpha; self.f=X.shape[1]; self.d=9*self.f; self.calls=0
        p=softmax(X@W.T@B.T,axis=1); pb=p@B
        self.S=np.einsum('nc,ca,cb->nab',p,B,B)-pb[:,:,None]*pb[:,None,:]
        self.diag=np.einsum('na,nf->af',np.diagonal(self.S,axis1=1,axis2=2),X*X).ravel()
    def product(self,v):
        self.calls+=1; q=self.X@v.reshape(9,self.f).T
        return (np.einsum('nab,nb->na',self.S,q).T@self.X).ravel()
    def H(self,v): return self.product(v)+self.alpha*v
    def dense(self):
        return np.einsum('nab,nf,ng->afbg',self.S,self.X,self.X,optimize=True).reshape(self.d,self.d)+self.alpha*np.eye(self.d)
    def reference_queries(self,Q):
        op=LinearOperator((self.d,self.d),matvec=self.H,dtype=float)
        M=LinearOperator((self.d,self.d),matvec=lambda v:v/(self.diag+self.alpha),dtype=float)
        out=[]
        for q in Q:
            x,info=cg(op,q,M=M,rtol=1e-9,atol=0.,maxiter=10*self.d)
            if info: raise RuntimeError('CG did not converge')
            out.append(q@x)
        return np.asarray(out)

    def reference_covariances(self,X):
        op=LinearOperator((self.d,self.d),matvec=self.H,dtype=float)
        M=LinearOperator((self.d,self.d),matvec=lambda v:v/(self.diag+self.alpha),dtype=float)
        out=[]
        for x in X:
            J=np.kron(np.eye(9),x[None,:]); cols=[]
            for q in J:
                sol,info=cg(op,q,M=M,rtol=1e-9,atol=0.,maxiter=10*self.d)
                if info: raise RuntimeError('CG did not converge')
                cols.append(J@sol)
            C=np.column_stack(cols); out.append((C+C.T)/2)
        return np.asarray(out)


def queries(X,rng):
    v=rng.normal(size=(len(X),9)); v/=np.linalg.norm(v,axis=1,keepdims=True)
    return (v[:,:,None]*X[:,None,:]).reshape(len(X),-1)


def tail_fit(Q,reference,values,U,alpha):
    z=(Q@U)**2; head=z@(1/(alpha+values)); tail=np.maximum(np.sum(Q*Q,axis=1)-z.sum(axis=1),0)
    a=tail/reference; b=(reference-head)/reference
    return float(np.clip((a@b)/max(a@a,1e-20),1/(alpha+values[-1]),1/alpha))


def tail_queries(Q,values,U,alpha,tail):
    z=(Q@U)**2
    return z@(1/(alpha+values))+tail*np.maximum(np.sum(Q*Q,axis=1)-z.sum(axis=1),0)


def dense_logits(X,C):
    f=X.shape[1]
    return np.einsum('nf,afbg,ng->nab',X,C.reshape(9,f,9,f),X,optimize=True)


def spectral_logits(X,values,U,alpha,tail):
    projected=np.einsum('nf,afk->nak',X,U.reshape(9,X.shape[1],-1))
    delta=1/(alpha+values)-tail
    return tail*np.sum(X*X,axis=1)[:,None,None]*np.eye(9)+np.einsum('nak,k,nbk->nab',projected,delta,projected)


def diagonal_logits(X,diagonal):
    return np.eye(9)*(X*X@diagonal.reshape(9,-1).T)[:,:,None]


def residual_logits(X,curv,values,U):
    D=curv.alpha+np.maximum(curv.diag-(U*U)@values,0.)
    A=U*np.sqrt(values); V=A/D[:,None]; chol=cho_factor(np.eye(len(values))+A.T@V)
    Z=np.einsum('nf,afk->nak',X,V.reshape(9,X.shape[1],-1)); P=cho_solve(chol,Z.reshape(-1,len(values)).T).T.reshape(Z.shape)
    return diagonal_logits(X,1/D)-np.einsum('nak,nbk->nab',Z,P)


def optimal_subspace(C,V,k):
    """Dense validation-set oracle inspired by Faller & Martin (2026), Eq. 18."""
    J=np.einsum('ab,nf->na bf',np.eye(9),V).reshape(len(V)*9,-1)
    A=C@J.T; K=J@A
    eig,U=np.linalg.eigh((K+K.T)/2); keep=np.argsort(eig)[-k:]
    return (A@U[:,keep])/np.sqrt(np.maximum(eig[keep],1e-15))


def subspace_logits(X,L):
    proj=np.einsum('nf,afk->nak',X,L.reshape(9,X.shape[1],-1))
    return proj@proj.transpose(0,2,1)


def error(C,ref):
    # Mean per-image relative Frobenius error in the identifiable logit contrast space.
    return float(np.mean(np.linalg.norm(C-ref,axis=(1,2))/np.maximum(np.linalg.norm(ref,axis=(1,2)),1e-12)))


def predict(X,W,C,noise):
    mean=X@W.T
    if C is None: p=softmax(mean@B.T,axis=1); return p,np.zeros(len(X))
    # Principal symmetric root; common random numbers across methods.
    v,U=np.linalg.eigh((C+C.transpose(0,2,1))/2)
    root=(U*np.sqrt(np.maximum(v,0))[:,None,:])@U.transpose(0,2,1)
    z=mean[:,None,:]+np.einsum('nij,sj->nsi',root,noise)
    p=softmax(z@B.T,axis=-1); avg=p.mean(axis=1)
    return avg,np.sum(np.maximum((p*p).mean(axis=1)-avg*avg,0),axis=1)


def scores(p,y):
    pred=p.argmax(axis=1); confidence=p.max(axis=1); correct=pred==y
    ece=sum(np.mean(mask)*abs(confidence[mask].mean()-correct[mask].mean()) for i in range(10) if np.any(mask:=(confidence>=i/10)&(confidence<((i+1)/10 if i<9 else 1.000001))))
    return dict(nll=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-12)).mean()),brier=float(np.mean(np.sum((p-np.eye(10)[y])**2,axis=1))),accuracy=float(correct.mean()),ece=float(ece))


def network_features(model,X):
    h=X
    for W,b in zip(model.coefs_[:-1],model.intercepts_[:-1]): h=np.tanh(h@W+b)
    return np.column_stack((h,np.ones(len(h))))


def trial(seed,n):
    data=load_digits(); X=data.data/16.; y=data.target
    train,test=train_test_split(np.arange(len(y)),test_size=.2,random_state=seed,stratify=y)
    train,val=train_test_split(train,test_size=.15,random_state=seed+100,stratify=y[train])
    train,_=train_test_split(train,train_size=n,random_state=seed+200,stratify=y[train])
    rng=np.random.default_rng(seed+400); val=rng.permutation(val)
    model=MLPClassifier(hidden_layer_sizes=(64,64),activation='tanh',solver='lbfgs',alpha=2.,max_iter=500,random_state=seed)
    model.fit(X[train],y[train])
    F=network_features(model,X[train]); V=network_features(model,X[val[:48]])
    T=network_features(model,X[test]); corrupted=np.clip(X[test]+rng.normal(0,.35,X[test].shape),0,1)
    Tcor=network_features(model,corrupted)
    W=fit_head(F,y[train],2.); c=Curvature(F,W,2.)
    start=perf_counter(); C=cho_solve(cho_factor(c.dense()),np.eye(c.d)); full_time=perf_counter()-start
    start=perf_counter(); Kfac=cho_solve(cho_factor(np.kron(c.S.mean(axis=0),F.T@F)+2*np.eye(c.d)),np.eye(c.d)); kron_time=perf_counter()-start
    start=perf_counter(); oracle=optimal_subspace(C,V[24:],64); oracle_time=perf_counter()-start+full_time
    start=perf_counter(); values,U=eigsh(LinearOperator((c.d,c.d),matvec=c.product,dtype=float),k=64,which='LA',tol=1e-8,v0=rng.normal(size=c.d)); idx=np.argsort(values)[::-1]; values=values[idx]; U=U[:,idx]; lanczos_time=perf_counter()-start; lanczos_calls=c.calls
    Qc=queries(V[:24],rng); Qv=queries(V[24:],rng)
    calls=c.calls; start=perf_counter(); rc=c.reference_queries(Qc); calibration_time=perf_counter()-start; calibration_calls=c.calls-calls
    calls=c.calls; start=perf_counter(); rv=c.reference_queries(Qv); selection_time=perf_counter()-start; selection_calls=c.calls-calls
    calls=c.calls; start=perf_counter(); joint_ref=c.reference_covariances(V[24:28]); joint_time=perf_counter()-start; joint_calls=c.calls-calls
    noise=rng.normal(size=(256,9)); noise=np.vstack((noise,-noise)) # antithetic 512 draws
    rows=[]; variants=[('MAP',0,None,0,0.,0,0.,True),('Full',c.d,None,c.d*c.d*8,full_time,0,0.,True),('Diagonal',0,None,c.d*8,0.,0,0.,True),('KFAC_dense',c.d,None,9*9*8+F.shape[1]**2*8,kron_time,0,0.,True)]
    candidates=[]
    for k in (8,16,32,64):
        vals,vecs=values[:k],U[:,:k]
        for m in (4,24):
            tail=tail_fit(Qc[:m],rc[:m],vals,vecs,2.); ve=float(np.mean(abs(tail_queries(Qv,vals,vecs,2.,tail)-rv)/rv))
            name=f'Calibrated{m}'; storage=vecs.nbytes+vals.nbytes+8
            # All fixed variants use shared 24-query calibration run; conservative charge.
            variants.append((name,k,tail,storage,lanczos_time+calibration_time,lanczos_calls+calibration_calls,ve,ve<=.1))
            if m==24: candidates.append((k,tail,storage,ve))
        variants.extend([('PriorTail',k,.5,U[:,:k].nbytes+values[:k].nbytes+8,lanczos_time,lanczos_calls,0.,True),('DiagResidual',k,None,c.d*8+c.d*k*8+k*k*8,lanczos_time,lanczos_calls,0.,True)])
        variants.append(('OracleSubspace',k,None,c.d*k*8,oracle_time,0,0.,True))
    k,t,storage,ve=next((a for a in candidates if a[-1]<=.1),candidates[-1]); variants.append(('Adaptive24',k,t,storage,lanczos_time+calibration_time+selection_time,lanczos_calls+calibration_calls+selection_calls,ve,ve<=.1))
    joint_candidates=[(k,t,storage,error(spectral_logits(V[24:28],values[:k],U[:,:k],2.,t),joint_ref)) for k,t,storage,_ in candidates]
    k,t,storage,ve=next((a for a in joint_candidates if a[-1]<=.1),joint_candidates[-1]); variants.append(('JointAdaptive24',k,t,storage,lanczos_time+calibration_time+joint_time,lanczos_calls+calibration_calls+joint_calls,ve,ve<=.1))
    for domain,Z in [('clean',T),('corrupt',Tcor)]:
        ref=dense_logits(Z,C); rp,re=predict(Z,W,ref,noise)
        for name,k,tail,storage,seconds,hvp,ve,met in variants:
            if name=='MAP': cov=None
            elif name=='Full': cov=ref
            elif name=='Diagonal': cov=diagonal_logits(Z,1/(c.diag+2.))
            elif name=='KFAC_dense': cov=dense_logits(Z,Kfac)
            elif name=='OracleSubspace': cov=subspace_logits(Z,oracle[:,-k:])
            elif name=='DiagResidual': cov=residual_logits(Z,c,values[:k],U[:,:k])
            else: cov=spectral_logits(Z,values[:k],U[:,:k],2.,tail)
            p,e=predict(Z,W,cov,noise); result=dict(seed=seed,n=n,domain=domain,method=name,rank=k,storage_bytes=storage,build_seconds=seconds,hvp_calls=hvp,validation_error=ve,target_met=met,cov_error=1. if cov is None else error(cov,ref),pred_mae=float(np.mean(abs(p-rp))),epistemic_mae=float(np.mean(abs(e-re))))
            result.update(scores(p,y[test])); rows.append(result)
    return rows


def write(name,rows):
    with Path(__file__).with_name(name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def summarize(rows):
    groups={}
    for r in rows: groups.setdefault((r['n'],r['domain'],r['method'],-1 if 'Adaptive' in r['method'] else r['rank']),[]).append(r)
    out=[]
    for (n,domain,method,rank),rs in groups.items():
        s=dict(n=n,domain=domain,method=method,rank=rank,seeds=len(rs))
        for k in rs[0]:
            if k not in ('seed','n','domain','method'): s['mean_'+k]=float(np.mean([r[k] for r in rs]))
        out.append(s)
    return out


if __name__=='__main__':
    rows=[]
    for n in (200,1000):
        for seed in range(5):
            rows.extend(trial(seed,n)); print('Completed',n,seed,flush=True)
    write('raw.csv',rows); write('summary.csv',summarize(rows)); print('Evaluations',len(rows))
