"""Budget ablations, paired differences, raw checkpoints and figures."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment import run, write_csv, METHODS

def read(p): return list(csv.DictReader(open(p)))
def main():
    out=Path('results')
    runs=read(out/'runs.csv'); traces=read(out/'trace.csv')
    # Publish run-level data and probe-level traces; full per-step traces regenerate.
    write_csv(out/'probe_trace.csv',[r for r in traces if r['probe']=='1'])
    rows=[]
    for kind in ('gelu','tanh'):
        for m in METHODS:
            rs=[r for r in runs if r['activation']==kind and r['method']==m]
            ok=[r for r in rs if r['status']=='completed']
            row=dict(activation=kind,method=m,completed=len(ok),total=len(rs))
            for key in ('train_loss','test_loss','test_acc','loss_increases','mean_eta','peak_grad'):
                v=np.array([float(r[key]) for r in ok]); row[key+'_mean']=float(v.mean()) if len(v) else ''; row[key+'_sd']=float(v.std(ddof=1)) if len(v)>1 else ''
            rows.append(row)
    write_csv(out/'completed_summary.csv',rows)
    paired=[]
    for kind in ('gelu','tanh'):
        for base in ('spectral','joint_static','fixed_conservative'):
            for seed in range(5):
                a=next(r for r in runs if r['activation']==kind and r['method']=='joint' and int(r['seed'])==seed)
                b=next(r for r in runs if r['activation']==kind and r['method']==base and int(r['seed'])==seed)
                paired.append(dict(activation=kind,baseline=base,seed=seed,test_acc_diff=float(a['test_acc'])-float(b['test_acc']),test_loss_diff=float(a['test_loss'])-float(b['test_loss']),train_loss_diff=float(a['train_loss'])-float(b['train_loss'])))
    write_csv(out/'paired.csv',paired)
    budgets=[]
    for k,period in [(3,8),(5,8),(10,8),(20,8),(10,4),(10,16)]:
        for seed in range(5):
            if k==10 and period==8:
                r=next(r for r in runs if r['activation']=='gelu' and r['method']=='joint' and int(r['seed'])==seed)
            else: r,_=run(seed,'gelu','joint',period=period,k=k)
            budgets.append(dict(k=k,period=period,**r))
    write_csv(out/'budget_runs.csv',budgets)
    sums=[]
    for k,period in [(3,8),(5,8),(10,8),(20,8),(10,4),(10,16)]:
        rs=[r for r in budgets if r['k']==k and r['period']==period]
        row=dict(k=k,period=period,n=len(rs),failures=sum(r['status']!='completed' for r in rs))
        for key in ('train_loss','test_loss','test_acc','loss_increases','controller_hvps','seconds'):
            row[key+'_mean']=float(np.mean([float(r[key]) for r in rs]))
        sums.append(row)
    write_csv(out/'budget_summary.csv',sums)
    colors={'fixed':'#c2410c','fixed_conservative':'#64748b','spectral':'#2563eb','activation_only':'#be185d','joint':'#059669','joint_static':'#9333ea'}
    fig,axes=plt.subplots(2,2,figsize=(10,6.4),layout='constrained')
    for j,kind in enumerate(('gelu','tanh')):
        for m in METHODS:
            rs=[r for r in traces if r['method']==m and r['activation']==kind and r['seed']=='0']
            t=[int(r['step']) for r in rs]
            axes[0,j].plot(t,[float(r['loss']) for r in rs],label=m,color=colors[m],lw=1.4)
            axes[1,j].plot(t,[float(r['eta']) for r in rs],color=colors[m],lw=1.4)
        axes[0,j].set_yscale('log'); axes[0,j].set(title=kind.upper()+' · seed 0',ylabel='Training loss (log scale)')
        axes[1,j].set(xlabel='Update',ylabel='Learning rate')
        for ax in axes[:,j]: ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7,ncol=2)
    fig.savefig(out/'dynamics.svg'); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
    for j,kind in enumerate(('gelu','tanh')):
        results=[r for r in rows if r['activation']==kind]
        vals=[r['test_acc_mean']*100 for r in results]
        err=[r['test_acc_sd']*100 if r['test_acc_sd']!='' else 0 for r in results]
        axs[j].barh(range(len(results)),vals,xerr=err,color=[colors[r['method']] for r in results],alpha=.85,capsize=3)
        axs[j].set_yticks(range(len(results)),[r['method']+' ('+str(r['completed'])+'/5)' for r in results]); axs[j].invert_yaxis()
        axs[j].set(xlabel='Held-out accuracy (%) · completed runs',title=kind.upper(),xlim=(0,100)); axs[j].grid(axis='x',alpha=.2)
    fig.savefig(out/'accuracy.svg'); plt.close(fig)

if __name__=='__main__': main()
