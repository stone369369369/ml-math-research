import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.fonttype']='none'
import matplotlib.pyplot as plt

root=Path(__file__).parent
with (root/'summary.csv').open() as f: rows=list(csv.DictReader(f))
fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for rho in (0.,.98):
    r=[x for x in rows if float(x['rho'])==rho and float(x['alpha'])==.2]
    n=[int(x['n']) for x in r]
    ax[0].plot(n,[float(x['cov_error']) for x in r],'o-',label=f'rho={rho}')
    ax[1].errorbar(n,[float(x['paired_delta_nll']) for x in r],yerr=[float(x['paired_delta_se']) for x in r],marker='o',label=f'rho={rho}')
ax[0].set(xscale='log',yscale='log',xlabel='Training sample size',ylabel='Relative covariance error',title='Laplace vs quadrature')
ax[1].set(xscale='log',xlabel='Training sample size',ylabel='Test NLL difference ± SE',title='Laplace minus MAP')
ax[1].axhline(0,linestyle='--',color='gray')
for a in ax: a.legend(); a.grid(alpha=.2)
fig.savefig(root/'comparison.svg',metadata={'Date':None})
