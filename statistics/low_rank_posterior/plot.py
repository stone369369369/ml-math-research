import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.fonttype']='none'
import matplotlib.pyplot as plt
root=Path(__file__).parent
with (root/'summary.csv').open() as f: rows=list(csv.DictReader(f))
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ax,structure in zip(axes,('spiked','diffuse')):
    for method,label in [('LR_prior','Prior tail'),('LR_diagonal','Diagonal residual'),('LR_calibrated','CG-calibrated tail')]:
        r=[x for x in rows if int(x['d'])==512 and x['structure']==structure and x['method']==method]
        ax.plot([int(x['rank']) for x in r],[100*float(x['mean_variance_error']) for x in r],'o-',label=label)
    ax.axhline(10,color='gray',linestyle='--',label='10% reference threshold')
    ax.set(xscale='log',xticks=[4,8,16,32],xticklabels=['4','8','16','32'],yscale='log',xlabel='Retained rank',ylabel='Test variance error (%)',title=f'd=512: {structure}')
    ax.legend(fontsize=7); ax.grid(alpha=.2)
fig.savefig(root/'comparison.svg',metadata={'Date':None})
