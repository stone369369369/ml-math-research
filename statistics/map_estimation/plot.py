"""Recreate the experiment comparison figure from the published CSV tables."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.fonttype']='none'
import matplotlib.pyplot as plt

root=Path(__file__).parent
with (root/'parameter_results.csv').open() as f:
    parameter=list(csv.DictReader(f))
with (root/'logistic_summary.csv').open() as f:
    logistic=list(csv.DictReader(f))
fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
for center,label in [(.2,'Mismatched prior'),(.7,'Matched prior')]:
    rows=[r for r in parameter if r['distribution']=='bernoulli' and float(r['center'])==center and int(r['n'])==5]
    axes[0].plot([float(r['strength']) for r in rows],[float(r['mse']) for r in rows],'o-',label=label)
axes[0].set(xlabel='Prior strength',ylabel='Empirical MSE',title='Bernoulli: n=5, p=0.7',yscale='log')
axes[0].legend(fontsize=8)
for n in (60,200,1000):
    rows=[r for r in logistic if float(r['rho'])==.9 and int(r['n'])==n]
    axes[1].errorbar(range(len(rows)),[float(r['paired_delta_nll']) for r in rows],yerr=[float(r['paired_delta_se']) for r in rows],marker='o',label=f'n={n}')
axes[1].axhline(0,color='gray',linestyle='--')
axes[1].set(xticks=range(5),xticklabels=['0','0.1','1','10','100'],xlabel='Prior precision',ylabel='Test NLL difference vs MLE',title='Logistic: correlation=0.9')
axes[1].legend(fontsize=8)
for ax in axes:
    ax.grid(alpha=.2)
fig.savefig(root/'comparison.svg',metadata={'Date':None})
