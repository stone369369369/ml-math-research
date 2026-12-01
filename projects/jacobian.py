import numpy as np


def softmax_jacobian(z):
    s=np.exp(z-np.max(z)); s/=s.sum(); return np.diag(s)-np.outer(s,s)


def gradients(depth, seed, residual=False, width=16):
    rng=np.random.default_rng(seed)
    h=rng.normal(size=width); J=np.eye(width)
    for _ in range(depth):
        W=rng.normal(size=(width,width))/np.sqrt(width)*.7
        a=np.tanh(W@h); D=(1-a*a)[:,None]*W
        if residual:
            h=h+a/np.sqrt(depth); J=(np.eye(width)+D/np.sqrt(depth))@J
        else:
            h=a; J=D@J
    return np.linalg.norm(J,2)


def run(plt,out):
    depths=[1,5,10,20,40,80]; results={}; fig,ax=plt.subplots(figsize=(7,4))
    for residual in [False,True]:
        label='Residual (scaled)' if residual else 'Plain tanh'
        vals=np.array([[gradients(d,s,residual) for s in range(10)] for d in depths]); med=np.median(vals,axis=1); lo,hi=np.quantile(vals,[.25,.75],axis=1)
        ax.semilogy(depths,med,'o-',label=label); ax.fill_between(depths,lo,hi,alpha=.2); results[label]={'depths':depths,'median_spectral_norm':med.tolist(),'q25':lo.tolist(),'q75':hi.tolist()}
    ax.legend(); ax.set(xlabel='depth',ylabel='input-output Jacobian spectral norm',title='Ten paired seeds, width 16'); fig.tight_layout(); fig.savefig(out/'jacobian.png',dpi=160); plt.close(fig)
    J=softmax_jacobian(np.array([1.,2.,3.])); results['softmax_row_sum_max']=float(np.max(np.abs(J.sum(axis=1))))
    return results
