import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
rows=list(csv.DictReader((root/'results.csv').open()))
methods=['MAP','Diagonal','Full','LowRank4','LowRank8']
for model in ['MLP','Transformer']:
    for metric in ['nll','brier','ece','epistemic_variance','cov_relative_error']:
        fig,ax=plt.subplots()
        for split in ['ID','Shift']:
            vals=[np.mean([float(r[metric]) for r in rows if r['model']==model and r['split']==split and r['method']==m]) for m in methods]
            ax.plot(methods,vals,marker='o',label=split)
        ax.set(title=model+' '+metric,ylabel=metric);ax.legend();fig.tight_layout()
        fig.savefig(root/f'{model}_{metric}.png',dpi=150);plt.close(fig)
