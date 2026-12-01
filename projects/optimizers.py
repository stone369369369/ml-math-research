import numpy as np


def optimize(kind, seed, steps=800, lr=.02):
    rng = np.random.default_rng(seed)
    # Finite-sum least squares with condition number about 30.
    X = rng.normal(size=(512, 2))*np.array([1., np.sqrt(30)])
    y = X @ np.array([2., -1.]) + rng.normal(0,.15,512)
    target = np.linalg.lstsq(X,y,rcond=None)[0]
    w = np.zeros(2); m = np.zeros(2); v = np.zeros(2)
    optimal = np.mean((X@target-y)**2)/2
    history = []
    for t in range(1, steps+1):
        idx = rng.integers(0,len(y),32)
        g = X[idx].T@(X[idx]@w-y[idx])/len(idx)
        if kind == 'SGD': update = g
        elif kind == 'Momentum':
            m = .9*m + .1*g; update = m
        elif kind == 'Adam':
            m = .9*m + .1*g; v = .999*v + .001*g*g
            update = (m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        else: raise ValueError(kind)
        w -= lr*update
        history.append(max(1e-16, np.mean((X@w-y)**2)/2-optimal))
    return np.asarray(history)


def run(plt, out):
    fig, ax = plt.subplots(figsize=(7,4)); metrics = {}
    for method in ['SGD','Momentum','Adam']:
        for lr in [.002,.02,.05]:
            curves = np.array([optimize(method,s,lr=lr) for s in range(5)])
            med = np.median(curves,axis=0)
            key = f'{method} lr={lr}'
            metrics[key] = {'median_final_gap': float(med[-1]), 'final_gap_iqr': np.quantile(curves[:,-1],[.25,.75]).tolist()}
            if lr == .02:
                ax.semilogy(med,label=method)
                ax.fill_between(np.arange(len(med)),*np.quantile(curves,[.25,.75],axis=0),alpha=.15)
    ax.set(xlabel='update',ylabel='objective gap',title='Five paired seeds; learning rate 0.02'); ax.legend(); fig.tight_layout(); fig.savefig(out/'optimizers.png',dpi=160); plt.close(fig)
    return metrics
