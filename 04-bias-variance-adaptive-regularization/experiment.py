import numpy as np
import csv
from pathlib import Path
import matplotlib.pyplot as plt

def map_estimate(xbar,n,k,mu):
    return (n*xbar+k*mu)/(n+k)

def run():
    rng=np.random.default_rng(42)
    rows=[]
    for n in [10,50,200]:
        x=rng.normal(2,3,(20000,n)).mean(1)
        for d in [0,1,4]:
            for k in [0,10,9/d**2 if d else 1000000]:
                y=map_estimate(x,n,k,2+d)
                b=y.mean()-2
                v=y.var()
                mse=((y-2)**2).mean()
                assert np.isclose(mse,b*b+v)
                rows.append([n,d,k,b,v,mse,(k*k*d*d+n*9)/(n+k)**2])
    out=Path(__file__).parent
    with (out/'results.csv').open('w') as f:
        w=csv.writer(f); w.writerow(['n','prior_error','strength','bias','variance','mse','theory_mse']); w.writerows(rows)
    k=np.logspace(-2,3,300)
    for d in [0,1,4]:
        plt.plot(k,(k*k*d*d+90)/(10+k)**2,label=f'prior error={d}')
    plt.xscale('log'); plt.xlabel('Prior strength'); plt.ylabel('Theoretical MSE'); plt.legend(); plt.tight_layout(); plt.savefig(out/'risk.png')
    return rows

def adaptive_strength(x,mu):
    # plug-in heuristic; independent validation is required
    s2=x.var(ddof=1)
    d2=max((x.mean()-mu)**2-s2/len(x),s2/(100*len(x)),1e-12)
    return s2/d2

def verify_torch():
    import torch
    k=torch.tensor(3.,dtype=torch.float64,requires_grad=True)
    risk=(k*k+90)/(10+k)**2
    g,=torch.autograd.grad(risk,k,create_graph=True)
    h,=torch.autograd.grad(g,k)
    assert torch.allclose(g,20*(k-9)/(10+k)**3)
    assert torch.allclose(h,20*(37-2*k)/(10+k)**4)
    print('Gradient and Hessian checks passed')

if __name__=='__main__':
    run()
    verify_torch()
