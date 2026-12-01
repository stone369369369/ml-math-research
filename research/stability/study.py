from pathlib import Path
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
WIDTH, DEPTH, STEPS, LR = 4, 6, 120, .03
OUT = Path(__file__).resolve().parent

def hidden(theta, x, skip, scale):
    c = DEPTH**(-.5) if scale else 1.
    for W in theta[:-WIDTH].reshape(DEPTH, WIDTH, WIDTH):
        x = skip*x + c*torch.tanh(x @ W.T)
    return x

def loss(theta, x, y, skip, scale):
    return .5*((hidden(theta,x,skip,scale) @ theta[-WIDTH:]-y)**2).mean()

def measure(theta, x, y, skip, scale):
    f=lambda t: loss(t,x,y,skip,scale)
    H=torch.func.hessian(f)(theta)
    eig=torch.linalg.eigvalsh((H+H.T)/2).detach().numpy()
    J=torch.func.vmap(torch.func.jacrev(lambda z: hidden(theta,z,skip,scale)))(x[:8])
    sv=torch.linalg.svdvals(J).detach().numpy()
    v=torch.ones_like(theta)/np.sqrt(theta.numel())
    _, hv=torch.func.jvp(torch.func.grad(f),(theta,),(v,))
    torch.testing.assert_close(hv,H@v,atol=1e-9,rtol=1e-8)
    return {'singular_values':sv.tolist(),'hessian_eigenvalues':eig.tolist(),
            'mean_abs_log_sv':float(np.abs(np.log(np.maximum(sv,1e-30))).mean()),
            'lambda_max':float(eig[-1]),'lambda_min':float(eig[0]),'negative_fraction':float(np.mean(eig < -1e-8))}

def run(seed, skip, scale):
    rng=np.random.default_rng(seed)
    X=torch.tensor(rng.normal(size=(192,WIDTH)))
    y=torch.sin(X[:,0])+0.5*X[:,1]*X[:,2]+0.2*X[:,3]
    train,target=X[:128],y[:128]
    w=torch.tensor(np.r_[rng.normal(size=DEPTH*WIDTH*WIDTH)*.7/np.sqrt(WIDTH),rng.normal(size=WIDTH)*.5],requires_grad=True)
    first=measure(w,train,target,skip,scale)
    trace=[]; ratios=[]
    for _ in range(STEPS):
        L=loss(w,train,target,skip,scale); g,=torch.autograd.grad(L,w)
        trace.append(float(L.detach()))
        norms=torch.linalg.vector_norm(g[:-WIDTH].reshape(DEPTH,-1),dim=1)
        ratios.append(float(norms[0]/norms[-1].clamp_min(1e-30)))
        with torch.no_grad(): w-=LR*g
    trace.append(float(loss(w,train,target,skip,scale).detach()))
    final=measure(w,train,target,skip,scale)
    test=float(loss(w,X[128:],y[128:],skip,scale).detach())
    assert np.isfinite(trace).all() and np.isfinite(test)
    return {'seed':seed,'initial':first,'final':final,'train_trace':trace,'test_half_mse':test,
            'loss_increase_steps':int(np.sum(np.diff(trace)>1e-10)),'first_last_gradient_ratio':ratios}

def main():
    results={}; fig,axes=plt.subplots(2,2,figsize=(10,7)); ax=axes.ravel()
    for skip in [0,1]:
        for scale in [False,True]:
            name=f'skip={skip}, scale={scale}'; runs=[run(s,skip,scale) for s in range(6)]
            summary={k:float(np.median([r[k] for r in runs])) for k in ['test_half_mse','loss_increase_steps']}
            for phase in ['initial','final']:
                summary[phase]={k:float(np.median([r[phase][k] for r in runs])) for k in ['mean_abs_log_sv','lambda_max','lambda_min','negative_fraction']}
            results[name]={'summary':summary,'runs':runs}
            traces=np.array([r['train_trace'] for r in runs]); line,=ax[0].semilogy(np.median(traces,axis=0),label=name)
            ax[0].fill_between(np.arange(STEPS+1),*np.quantile(traces,[.25,.75],axis=0),alpha=.12,color=line.get_color())
            sv=np.concatenate([np.array(r['initial']['singular_values']).ravel() for r in runs]); ax[1].hist(np.log10(np.maximum(sv,1e-30)),bins=20,histtype='step',label=name)
            eig=np.concatenate([r['final']['hessian_eigenvalues'] for r in runs]); ax[2].hist(eig,bins=40,histtype='step',label=name)
            ax[3].scatter([r['initial']['mean_abs_log_sv'] for r in runs],[r['test_half_mse'] for r in runs],label=name)
    for a,title,xlabel,ylabel in zip(ax,['Training dynamics','Initial hidden Jacobian','Final parameter Hessian','Initial isometry vs held-out loss'],['Update','log10 singular value','Eigenvalue','Mean |log singular value|'],['Half MSE','Count','Count','Test half MSE']):
        a.set(title=title,xlabel=xlabel,ylabel=ylabel); a.legend(fontsize=7); a.grid(alpha=.15)
    fig.tight_layout(); fig.savefig(OUT/'stability.png',dpi=130); plt.close(fig)
    (OUT/'results.json').write_text(json.dumps({'config':{'width':WIDTH,'depth':DEPTH,'steps':STEPS,'learning_rate':LR,'seeds':list(range(6))},'conditions':results},indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v['summary'] for k,v in results.items()},indent=2))

if __name__=='__main__': main()
