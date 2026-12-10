import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import numpy as np, torch, csv, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
torch.set_num_threads(1)
ROOT=Path(__file__).resolve().parent
SIZES=(32,128,512,1024); SEEDS=(0,1,2); STEPS=10.**(-np.arange(1,11,dtype=float))
def forward(x,ws,y,grad=False):
    a=[x]
    for w in ws: a.append(np.tanh(a[-1]@w))
    r=a[-1]-y; loss=np.mean(r*r)*x.dtype.type(.5)
    if not grad: return loss
    delta=r/x.dtype.type(r.size); gs=[]
    for k in range(len(ws)-1,-1,-1):
        delta=delta*(1-a[k+1]**2); gs.append(a[k].T@delta); delta=delta@ws[k].T
    return loss,gs[::-1]
def dot(gs,vs): return sum(float(np.sum(g.astype(np.float64)*v.astype(np.float64))) for g,v in zip(gs,vs))
def norm(gs): return np.sqrt(dot(gs,gs))
def torch_grad(x,ws,y):
    t=[torch.tensor(w,requires_grad=True) for w in ws]; a=torch.from_numpy(x)
    for w in t: a=torch.tanh(a@w)
    loss=.5*(a-torch.from_numpy(y)).square().mean(); loss.backward()
    return [w.grad.numpy() for w in t]
def save(name,header,rows):
    with (ROOT/name).open('w') as f:
        w=csv.writer(f); w.writerow(header.split(',')); w.writerows(rows)
def main():
    rows=[]; checks=[]; summary=[]; curves=[]
    for d in SIZES:
        for seed in SEEDS:
            rng=np.random.default_rng(seed); x=rng.normal(size=(16,d)); y=rng.normal(size=(16,16))
            ws=[rng.normal(size=(d,d))/np.sqrt(d),rng.normal(size=(d,d))/np.sqrt(d),rng.normal(size=(d,16))/np.sqrt(d)]
            _,ref=forward(x,ws,y,True); vs=[[rng.normal(size=w.shape) for w in ws],ref]; vs=[[v/norm(vlist) for v in vlist] for vlist in vs]
            for dtype in (np.float32,np.float64):
                xx=x.astype(dtype); yy=y.astype(dtype); ww=[w.astype(dtype) for w in ws]; l,gs=forward(xx,ww,yy,True); tg=torch_grad(xx,ww,yy); gn=norm(gs)
                checks.append((d,seed,dtype.__name__,norm([g-t for g,t in zip(gs,tg)])/norm(tg)))
                for direction,v0 in zip(('random','gradient'),vs):
                    vv=[v.astype(dtype) for v in v0]; exact=dot(gs,vv)
                    for h in STEPS:
                        step=dtype(h); plus=forward(xx,[w+step*v for w,v in zip(ww,vv)],yy); minus=forward(xx,[w-step*v for w,v in zip(ww,vv)],yy)
                        for method,estimate in [('forward',(float(plus)-float(l))/float(step)),('central',(float(plus)-float(minus))/(2*float(step)))]:
                            rows.append((d,2*d*d+16*d,seed,dtype.__name__,direction,method,h,exact,estimate,abs(estimate-exact)/gn))
    save('results.csv','width,parameters,seed,dtype,direction,method,h,reference,estimate,normalized_error',rows)
    save('autograd.csv','width,seed,dtype,relative_error',checks)
    for direction in ('random','gradient'):
        fig,axs=plt.subplots(2,2,figsize=(10,7),sharex=True)
        for d,ax in zip(SIZES,axs.flat):
            for dtype in ('float32','float64'):
                for method in ('forward','central'):
                    vals=np.array([[r[-1] for r in rows if r[0]==d and r[3:6]==(dtype,direction,method) and r[6]==h] for h in STEPS]); med=np.median(vals,axis=1);i=np.argmin(med)
                    summary.append((d,dtype,direction,method,STEPS[i],med[i],max(vals[i])))
                    curves.extend((d,dtype,direction,method,h,m) for h,m in zip(STEPS,med))
                    ax.loglog(STEPS,np.maximum(med,1e-20),marker='o',label=f'{dtype} {method}'); ax.fill_between(STEPS,np.maximum(vals.min(1),1e-20),np.maximum(vals.max(1),1e-20),alpha=.1)
            ax.set_title(f'Width {d}');ax.grid(alpha=.25);ax.set_xlabel('Step size');ax.set_ylabel('Normalized error')
        axs[0,0].legend(fontsize=8);fig.tight_layout();fig.savefig(ROOT/f'{direction}.svg');plt.close(fig)
    save('summary.csv','width,dtype,direction,method,best_h,median_error,worst_seed_error_at_best_h',summary)
    save('curves.csv','width,dtype,direction,method,h,median_error',curves)
    print('Rows',len(rows),'Checks',len(checks),'Python',sys.version.split()[0],'NumPy',np.__version__,'Torch',torch.__version__)
    print('Max autograd errors',[(dt,max(c[-1] for c in checks if c[2]==dt)) for dt in ('float32','float64')])
if __name__=='__main__': main()
