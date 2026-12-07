from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
rows=np.genfromtxt(root/'results.csv',delimiter=',',names=True)
for metric,title,log in [('min_eigenvalue','Mean minimum curvature eigenvalue',True),('condition','Mean Hessian condition number',True),('width','Mean interval width (successful fits)',True),('marginal_coverage','Conditional marginal coverage',False),('coverage_with_failures_as_misses','Coverage counting failures as misses',False),('success','Numerical fit success rate',False),('beta0_coverage','First coefficient coverage (successful fits)',False),('mse','Mean coefficient squared error (successful fits)',True)]:
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
    for ax,d in zip(axes,[2,10,50]):
        for a in [0,1]:
            for rho in [0,.5,.95]:
                r=rows[(rows['d']==d)&(rows['alpha']==a)&(rows['rho']==rho)]
                y=r[metric]/r['reps'] if metric=='success' else r[metric]
                ax.plot(r['n'],y,marker='o',linestyle='-' if a==0 else '--',label=f'{"MLE" if a==0 else "MAP"}, ρ={rho:g}')
        ax.set(xscale='log',xticks=[100,300,1000],xticklabels=['100','300','1000'],xlabel='Sample size n',title=f'd = {d}')
        if log: ax.set_yscale('log')
        if 'coverage' in metric: ax.axhline(.95,ls=':',color='gray'); ax.set_ylim(0,1.04)
        if metric=='success': ax.set_ylim(0,1.04)
        ax.grid(alpha=.2)
    axes[0].set_ylabel(title); handles,labels=axes[0].get_legend_handles_labels(); fig.legend(handles[:6],labels[:6],loc='lower center',ncol=3,fontsize=9);fig.suptitle(title);fig.tight_layout(rect=(0,.16,1,.95));fig.savefig(root/f'{metric}.png',dpi=160);plt.close(fig)
