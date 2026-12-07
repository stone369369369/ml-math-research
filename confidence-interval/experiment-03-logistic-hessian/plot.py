import csv
from pathlib import Path
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
rows=list(csv.DictReader((root/'results.csv').open()))
for d in [2,10,50]:
    fig,ax=plt.subplots()
    for alpha in [0,1]:
        for rho in [0,.5,.95]:
            r=[x for x in rows if int(x['d'])==d and int(x['alpha'])==alpha and float(x['rho'])==rho]
            ax.plot([int(x['n']) for x in r],[float(x['coverage_with_failures_as_misses']) for x in r],marker='o',label=f'alpha={alpha}, rho={rho}')
    ax.axhline(.95,ls='--'); ax.set(xscale='log',xlabel='n',ylabel='Coverage including failures as misses',title=f'd={d}');ax.legend(fontsize=7)
    fig.savefig(root/f'coverage_d{d}.png',dpi=150);plt.close(fig)
