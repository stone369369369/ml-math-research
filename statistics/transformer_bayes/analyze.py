"""Aggregate pilot measurements and produce the comparison plot."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.fonttype']='none'
import matplotlib.pyplot as plt
root=Path(__file__).parent
def read(name):
    with (root/name).open() as f: return list(csv.DictReader(f))
r=read('results.csv')+read('results_dual.csv')
groups={}
for x in r:
    key=(x['dataset'],x['method'],x['rank']); groups.setdefault(key,[])
    # Avoid duplicate baseline measurements in the dual replay.
    if any(y['seed']==x['seed'] for y in groups[key]): continue
    groups[key].append(x)
summary=[]
for (dataset,method,rank),xs in groups.items():
    s=dict(dataset=dataset,method=method,rank=rank,seeds=len(xs))
    for key in ('cov_error','pred_mae','nll','accuracy','brier','ece','build_seconds','hvp_calls','diagnostic_calls','storage_bytes','validation_error'):
        s['mean_'+key]=float(np.mean([float(x[key]) for x in xs]))
    s['mean_ad_passes']=float(np.mean([2*float(x['hvp_calls'])+float(x.get('dual_diagnostic_jvp',0))+float(x.get('dual_diagnostic_vjp',0)) for x in xs]))
    s['target_successes']=sum(x['target_met']=='True' for x in xs); summary.append(s)
with (root/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
datasets=['MNIST','FashionMNIST','CIFAR10']; x=np.arange(3); fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for i,(name,label) in enumerate([('AdaptiveJoint','CG joint'),('DualAdaptiveJoint','Dual joint'),('FixedCalibrated','Fixed 96'),('MatchedPriorTail','Prior tail at selected rank')]):
    a=[next(s for s in summary if s['dataset']==d and s['method']==name) for d in datasets]; offset=(i-1.5)*.19
    ax[0].bar(x+offset,[100*s['mean_cov_error'] for s in a],.18,label=label); ax[1].bar(x+offset,[s['mean_build_seconds'] for s in a],.18,label=label)
ax[0].axhline(10,color='gray',linestyle='--'); ax[0].set(ylabel='Held-out covariance error (%)',title='Fidelity to shared sketch'); ax[1].set(yscale='log',ylabel='CPU build seconds (log scale)',title='Diagnostic overhead')
for a in ax:a.set_xticks(x,datasets,rotation=15); a.grid(axis='y',alpha=.2); a.legend(fontsize=7)
fig.savefig(root/'comparison.svg',metadata={'Date':None})
