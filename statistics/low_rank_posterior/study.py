"""Matrix-free Laplace approximation with prior/diagonal residual curvature."""
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator, eigsh, cg
from numpy.polynomial.hermite import hermgauss


def sigmoid(z): return np.exp(-np.logaddexp(0,-z))


def fit(X,y,alpha):
    def objective(w):
        z=X@w; p=sigmoid(z)
        return np.sum(np.logaddexp(0,z)-y*z)+alpha*(w@w)/2, X.T@(p-y)+alpha*w
    result=minimize(objective,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'gtol':1e-8,'ftol':1e-13,'maxiter':1000})
    if np.linalg.norm(objective(result.x)[1],np.inf)/len(y)>1e-7:
        raise RuntimeError('MAP optimizer did not converge')
    return result.x


class Curvature:
    def __init__(self,X,w,alpha):
        p=sigmoid(X@w); self.X=X; self.s=p*(1-p); self.alpha=alpha; self.calls=0
        self.d=X.shape[1]; self.diag=np.sum((X*X)*self.s[:,None],axis=0)
    def product(self,v):
        self.calls+=1
        return self.X.T@(self.s*(self.X@v))
    def precision(self,v): return self.product(v)+self.alpha*v
    def operator(self,posterior=False):
        return LinearOperator((self.d,self.d),matvec=self.precision if posterior else self.product,dtype=np.float64)


def lanczos(curv,k,seed):
    rng=np.random.default_rng(seed)
    values,U=eigsh(curv.operator(),k=k,which='LA',tol=1e-8,v0=rng.normal(size=curv.d))
    idx=np.argsort(values)[::-1]
    return np.maximum(values[idx],0),U[:,idx]


def diagonal_variance(T,diag): return (T*T)@(1/diag)


def low_rank_model(alpha,diag,values,U,residual):
    """Precision D+U diag(values) U.T; return variance-query closure and storage."""
    if residual=='prior': D=np.full(U.shape[0],alpha)
    elif residual=='diagonal': D=alpha+np.maximum(diag-(U*U)@values,0.)
    else: raise ValueError(residual)
    # Woodbury using A=U sqrt(Lambda), avoiding division by zero eigenvalues.
    A=U*np.sqrt(values); B=A/D[:,None]
    chol=cho_factor(np.eye(len(values))+A.T@B)
    def covariance_query(T):
        V=T@B
        return np.maximum((T*T)@(1/D)-np.sum(V*cho_solve(chol,V.T).T,axis=1),0.)
    return covariance_query,D.nbytes+B.nbytes+chol[0].nbytes


def cg_variance(curv,T):
    v=[]
    D=curv.alpha+curv.diag
    M=LinearOperator((curv.d,curv.d),matvec=lambda x:x/D,dtype=np.float64)
    H=curv.operator(posterior=True)
    for x in T:
        sol,info=cg(H,x,rtol=1e-9,atol=0.,M=M,maxiter=10*curv.d)
        if info!=0: raise RuntimeError('CG did not converge')
        v.append(x@sol)
    return np.asarray(v)


def calibrated_tail(alpha,values,U,V,reference):
    """Fit isotropic residual covariance from independent, unlabeled CG queries."""
    def components(T):
        proj=(T@U)**2
        return proj@(1/(alpha+values)),np.maximum(np.sum(T*T,axis=1)-proj.sum(axis=1),0.)
    head,tail=components(V)
    # Minimize relative squared error, with spectral bounds for exact leading eigenpairs.
    a=tail/np.maximum(reference,1e-12); b=(reference-head)/np.maximum(reference,1e-12)
    scale=np.clip((a@b)/max(a@a,1e-20),1/(alpha+values[-1]),1/alpha)
    def query(T):
        head,tail=components(T); return head+scale*tail
    return query, U.nbytes+values.nbytes+8


def predict(T,w,var):
    nodes,weights=hermgauss(32); p=sigmoid((T@w)[:,None]+np.sqrt(2*np.maximum(var,0))[:,None]*nodes)
    mean=p@weights/np.sqrt(np.pi); epi=(p*p)@weights/np.sqrt(np.pi)-mean**2
    return mean,np.maximum(epi,0)


def metrics(y,p):
    q=np.clip(p,1e-12,1-1e-12)
    ece=0.
    for mask in np.array_split(np.argsort(q),10):
        ece+=len(mask)/len(y)*abs(q[mask].mean()-y[mask].mean())
    return dict(nll=float(np.mean(-y*np.log(q)-(1-y)*np.log1p(-q))),brier=float(np.mean((q-y)**2)),ece=float(ece))


def data(seed,n,d,structure):
    rng=np.random.default_rng(seed)
    # Orthogonal rotations hide the spiked covariance from diagonal methods.
    if structure=='spiked':
        Q,_=np.linalg.qr(rng.normal(size=(d,8)))
        def draw(m): return .25*rng.normal(size=(m,d))+rng.normal(size=(m,8))@Q.T*np.sqrt(d/8)
    else:
        def draw(m): return rng.normal(size=(m,d))
    truth=rng.normal(size=d)/np.sqrt(d)
    X=draw(n); y=rng.binomial(1,sigmoid(X@truth)); V=draw(24); T=draw(256); t=rng.binomial(1,sigmoid(T@truth))
    return X,y,V,T,t


def relative_error(a,b): return float(np.mean(np.abs(a-b)/np.maximum(b,1e-12)))


def trial(seed,n,d,structure,alpha=2.,stress=False):
    X,y,V,T,t=data(seed,n,d,structure); w=fit(X,y,alpha); c=Curvature(X,w,alpha)
    if stress:
        T=T[:24]; t=t[:24]
        start=perf_counter(); full=cg_variance(c,T); ref_time=perf_counter()-start; ref_calls=c.calls
    else:
        start=perf_counter(); H=X.T@(c.s[:,None]*X)+alpha*np.eye(d); factor=cho_factor(H); full=np.sum(T*cho_solve(factor,T.T).T,axis=1); ref_time=perf_counter()-start; ref_calls=0
    refp,refepi=predict(T,w,full)
    rows=[]
    def row(name,rank,var,storage,seconds,calls,valid_error=0.,target_met=True):
        p,epi=predict(T,w,var)
        out=dict(seed=seed,n=n,d=d,structure=structure,method=name,rank=rank,variance_error=relative_error(var,full),
            variance_signed_error=float(np.mean((var-full)/full)),predictive_mae=float(np.mean(abs(p-refp))),
            epistemic_mae=float(np.mean(abs(epi-refepi))),storage_bytes=storage,seconds=seconds,hvp_calls=calls,
            validation_error=valid_error,target_met=target_met)
        out.update(metrics(t,p)); rows.append(out)
    row('CGReference' if stress else 'Full',d,full,0 if stress else d*d*8,ref_time,ref_calls)
    start=perf_counter(); diagonal=diagonal_variance(T,alpha+c.diag)
    row('Diagonal',0,diagonal,d*8,perf_counter()-start,0)
    calls=c.calls; start=perf_counter(); values,U=lanczos(c,32,seed); lanczos_seconds=perf_counter()-start; lanczos_calls=c.calls-calls
    # Same maximum-rank Lanczos run reused across ranks; costs are not per-rank independent timings.
    calls=c.calls; start=perf_counter(); cal_ref=cg_variance(c,V[:12]); cal_time=perf_counter()-start; cal_calls=c.calls-calls
    calls=c.calls; start=perf_counter(); valid_ref=cg_variance(c,V[12:]); diagnostic_time=perf_counter()-start; diagnostic_calls=c.calls-calls
    for residual in ('prior','diagonal','calibrated'):
        candidates=[]
        for k in (4,8,16,32):
            start=perf_counter()
            if residual=='calibrated': query,storage=calibrated_tail(alpha,values[:k],U[:,:k],V[:12],cal_ref)
            else: query,storage=low_rank_model(alpha,c.diag,values[:k],U[:,:k],residual)
            var=query(T); valid_error=relative_error(query(V[12:]),valid_ref); local_time=perf_counter()-start
            candidates.append((k,var,storage,local_time,valid_error))
            row('LR_'+residual,k,var,storage,lanczos_seconds+local_time+(cal_time if residual=='calibrated' else 0),lanczos_calls+(cal_calls if residual=='calibrated' else 0),valid_error,valid_error<=.1)
        chosen=next((x for x in candidates if x[-1]<=.1),candidates[-1]); k,var,storage,local_time,valid_error=chosen
        # Include cost of CG diagnostics and all candidate queries. No test labels select rank.
        row('Adaptive_'+residual,k,var,storage,lanczos_seconds+diagnostic_time+sum(x[3] for x in candidates)+(cal_time if residual=='calibrated' else 0),lanczos_calls+diagnostic_calls+(cal_calls if residual=='calibrated' else 0),valid_error,valid_error<=.1)
    return rows


def write(name,rows):
    with Path(__file__).with_name(name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def summarize(rows):
    groups={}
    for r in rows:
        key=(r['n'],r['d'],r['structure'],r['method'],r['rank'] if not r['method'].startswith('Adaptive') else -1)
        groups.setdefault(key,[]).append(r)
    out=[]
    for (n,d,structure,method,rank),rs in groups.items():
        s=dict(n=n,d=d,structure=structure,method=method,rank=rank,seeds=len(rs))
        for k in ('rank','variance_error','variance_signed_error','predictive_mae','epistemic_mae','storage_bytes','seconds','hvp_calls','validation_error','target_met','nll','brier','ece'):
            s['mean_'+k]=float(np.mean([r[k] for r in rs]))
        out.append(s)
    return out


if __name__=='__main__':
    rows=[]
    for d,n in ((128,256),(512,256)):
        for structure in ('spiked','diffuse'):
            for seed in range(6): rows.extend(trial(100+seed,n,d,structure))
    stress=[]
    for structure in ('spiked','diffuse'):
        for seed in range(3): stress.extend(trial(900+seed,512,2048,structure,stress=True))
    write('raw.csv',rows+stress); write('summary.csv',summarize(rows+stress))
    print('Completed',len(rows+stress),'method evaluations across',24+6,'datasets')
