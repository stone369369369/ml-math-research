"""Paired descriptive SEs and comparison figure, derived from raw results."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.fonttype']='none'
import matplotlib.pyplot as plt
root=Path(__file__).parent
with (root/'raw.csv').open() as f: raw=list(csv.DictReader(f))
with (root/'summary.csv').open() as f: rows=list(csv.DictReader(f))
for n in (200,1000):
    for domain in ('clean','corrupt'):
        subset=[r for r in raw if int(r['n'])==n and r['domain']==domain]
        with (root/f'raw_{n}_{domain}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(subset[0])); w.writeheader(); w.writerows(subset)
out=[]
for n in (200,1000):
    for domain in ('clean','corrupt'):
        for method,rank,baseline,brank in [('Calibrated24',16,'PriorTail',16),('Calibrated24',16,'Calibrated4',16),('JointAdaptive24',None,'Adaptive24',None),('JointAdaptive24',None,'Full',585),('JointAdaptive24',None,'MAP',0)]:
            a={r['seed']:r for r in raw if int(r['n'])==n and r['domain']==domain and r['method']==method and (rank is None or int(r['rank'])==rank)}
            b={r['seed']:r for r in raw if int(r['n'])==n and r['domain']==domain and r['method']==baseline and (brank is None or int(r['rank'])==brank)}
            result=dict(n=n,domain=domain,method=method,baseline=baseline,seeds=len(a))
            for metric in ('cov_error','nll','ece'):
                delta=np.array([float(a[s][metric])-float(b[s][metric]) for s in a]); result[metric+'_delta']=float(delta.mean()); result[metric+'_se']=float(delta.std(ddof=1)/np.sqrt(len(delta)))
            out.append(result)
with (root/'paired.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ax,domain in zip(axes,('clean','corrupt')):
    for name,label in [('PriorTail','Prior tail'),('DiagResidual','Diagonal residual'),('OracleSubspace','Dense subspace oracle'),('Calibrated4','4 CG probes'),('Calibrated24','24 CG probes')]:
        rs=[r for r in rows if int(r['n'])==1000 and r['domain']==domain and r['method']==name]
        ax.plot([int(r['rank']) for r in rs],[float(r['mean_cov_error'])*100 for r in rs],'o-',label=label)
    ax.set(xscale='log',xticks=[8,16,32,64],xticklabels=['8','16','32','64'],yscale='log',xlabel='Retained rank',ylabel='Mean joint covariance error (%)',title=domain.capitalize()+' images (n=1000)')
    ax.axhline(10,color='gray',linestyle='--'); ax.grid(alpha=.2); ax.legend(fontsize=7)
fig.savefig(root/'comparison.svg',metadata={'Date':None})
