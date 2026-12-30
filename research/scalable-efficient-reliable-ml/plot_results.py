"""Visualize the executed NumPy results; requires matplotlib."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).parent
s = json.loads((root/'results.json').read_text())['summary']
plt.rcParams.update({'font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
fig, axes = plt.subplots(1,3,figsize=(12,3.7),layout='constrained')
m = [1,3,5,13]
err = [max(s['ritz'][str(k)]['relative_top_error']['mean'],1e-15) for k in m]
axes[0].plot(m,err,'o-',color='#007d89',lw=2)
axes[0].set(yscale='log',xticks=m,xlabel='HVP products',ylabel='Mean relative top-eigenvalue error',title='A. Krylov accuracy')
axes[0].annotate('roundoff floor',xy=(13,1e-15),xytext=(5,1e-12),arrowprops={'arrowstyle':'->','color':'#555'})
methods=['safe_gd','ritz_gd','newton_cg']
names=['Safe GD','Ritz GD','Newton-CG']
for name,k,c in zip(names,methods,['#547098','#007d89','#b86b34']):
    a=s['optimization'][k]
    axes[1].scatter(a['hvp_calls']['mean'],a['final_grad_norm']['mean'],s=75,label=name,color=c)
axes[1].set(yscale='log',xlabel='Mean HVP calls (optimization)',ylabel='Mean final gradient norm',title='B. Work vs stationarity')
axes[1].legend(frameon=False,fontsize=9)
methods=['point','temperature','laplace_full','laplace_diag','laplace_cg5']
names=['Point','Temp.','Full','Diag.','CG5']
x=np.arange(len(names)); width=.36
for i,(split,c) in enumerate([('reference','#547098'),('shift','#b86b34')]):
    vals=[s['evaluation'][split][k]['nll']['mean'] for k in methods]
    axes[2].bar(x+(i-.5)*width,vals,width,label=split.capitalize(),color=c)
axes[2].set(xticks=x,xticklabels=names,ylabel='Mean test NLL (lower is better)',ylim=(0,.62),title='C. Predictive reliability')
axes[2].legend(frameon=False,fontsize=9)
fig.suptitle('Frozen attention head • five synthetic seeds • simulated shards',fontsize=13)
fig.savefig(root/'results.svg')
