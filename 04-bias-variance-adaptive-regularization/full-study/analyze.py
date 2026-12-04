from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent
s=pd.read_csv(P/'scalar.csv'); r=pd.read_csv(P/'ridge.csv'); n=pd.read_csv(P/'neural.csv')
summary=n.groupby(['model','corruption','method'])[['nll','brier','accuracy']].agg(['mean','std']); summary.columns=['_'.join(c) for c in summary.columns]; summary.to_csv(P/'neural_summary.csv')
p=n.pivot(index=['model','corruption','seed'],columns='method',values='nll'); contrasts=[]
for (model,c),d in p.groupby(level=[0,1]):
    for method in ['adaptive','spectral','no_correction']:
        diff=d[method]-d.fixed; se=diff.std(ddof=1)/np.sqrt(len(diff)); contrasts.append([model,c,method,diff.mean(),diff.mean()-2.262*se,diff.mean()+2.262*se])
pd.DataFrame(contrasts,columns=['model','corruption','method','paired_nll_diff_vs_fixed','ci95_low','ci95_high']).to_csv(P/'paired_contrasts.csv',index=False)
fig,ax=plt.subplots(figsize=(8,4)); s[(s.n==10)&(s.sigma==3)].pivot(index='prior_error',columns='method',values='mse').plot.bar(ax=ax); ax.set_ylabel('Parameter MSE'); ax.set_xlabel('Prior error'); fig.tight_layout(); fig.savefig(P/'scalar_risk.svg'); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4)); r.pivot(index='prior_error',columns='method',values='mse').plot.bar(ax=ax); ax.set_ylabel('Parameter MSE'); ax.set_xlabel('Large-coordinate prior error'); fig.tight_layout(); fig.savefig(P/'ridge_risk.svg'); plt.close(fig)
fig,ax=plt.subplots(figsize=(9,4)); n[n.model=='Transformer'].groupby(['corruption','method']).nll.mean().unstack().plot.bar(ax=ax); ax.set_ylabel('Held-out NLL (lower is better)'); ax.set_xlabel('Head prior perturbation norm'); fig.tight_layout(); fig.savefig(P/'transformer_nll.svg'); plt.close(fig)
