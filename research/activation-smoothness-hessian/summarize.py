"""Generate aggregate statistics and vector figures from executed experiment CSVs."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiment import ACTS, RATES, OUT

def load(file):
    with open(OUT/file,newline="") as f:
        return list(csv.DictReader(f))

def group(rows, **kwargs):
    return [r for r in rows if all(r[k]==str(v) for k,v in kwargs.items())]

def values(rows,key):
    return np.array([float(r[key]) for r in rows])

def main():
    runs=load("runs.csv")
    checks=[r for p in sorted(OUT.glob("checkpoints_*.csv")) for r in load(p.name)]
    perturb=load("perturbation.csv")
    summary=[]
    for task in ("moons","digits38"):
        for act in ACTS:
            for regime in RATES:
                r=group(runs,task=task,activation=act,regime=regime)
                row=dict(task=task,activation=act,regime=regime,n=len(r))
                for key in ("eta","initial_lambda","final_lambda","final_loss","final_accuracy","peak_eta_lambda","loss_increase_fraction","mean_cross_fraction"):
                    a=values(r,key)
                    row[key+"_mean"]=np.mean(a)
                    row[key+"_sd"]=np.std(a,ddof=1)
                row["failed_count"]=int(sum(values(r,"failed")))
                summary.append(row)
    from experiment import write_csv
    write_csv(OUT/"summary.csv",summary)
    # Compact per-condition perturbation medians and paired per-seed sign flip incidence.
    pstats=[]
    for task in ("moons","digits38"):
        for act in ACTS:
            for delta in (0.0001,.001,.01,.1):
                r=[z for z in group(perturb,task=task,activation=act) if float(z["delta"])==delta]
                pstats.append(dict(task=task,activation=act,delta=delta,median_ratio=np.median(values(r,"change_over_delta")),
                                   median_change=np.median(values(r,"hessian_change")),
                                   seeds_with_crossing=int(sum(values(r,"sign_cross_fraction")>0))))
    write_csv(OUT/"perturbation_summary.csv",pstats)
    plt.rcParams.update({"svg.fonttype":"none","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    colors=dict(zip(ACTS,["#111827","#0072B2","#D55E00","#009E73","#CC79A7","#E69F00"]))
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for j,task in enumerate(("moons","digits38")):
        for act in ACTS:
            r=group(checks,task=task,activation=act,regime="scaled2.5")
            for i,key in enumerate(("eta_lambda","loss")):
                t=np.arange(0,81,10)
                y=[np.mean(values(group(r,step=s),key)) for s in t]
                ax[i,j].plot(t,y,label=act,color=colors[act],lw=1.8)
            ax[0,j].set_title(task)
        ax[0,j].axhline(2,color="gray",ls="--",lw=1,label="quadratic boundary")
        ax[0,j].set_ylabel("eta × largest eigenvalue")
        ax[1,j].set_ylabel("Training BCE")
        ax[1,j].set_xlabel("Gradient descent step")
        ax[1,j].set_yscale("log")
    ax[0,0].legend(fontsize=8,ncol=2)
    fig.suptitle("Curvature and loss dynamics | initial eta × lambda_max = 2.5 | means of 5 seeds",fontsize=13)
    fig.savefig(OUT/"spectral_dynamics.svg")
    plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for j,task in enumerate(("moons","digits38")):
        for act in ACTS:
            r=group(pstats,task=task,activation=act)
            ax[j].plot(values(r,"delta"),values(r,"median_ratio"),marker="o",label=act,color=colors[act])
        ax[j].set(xscale="log",yscale="log",title=task,xlabel="Parameter perturbation norm",ylabel="Median ||H(new)−H(old)||₂ / delta")
    ax[0].legend(fontsize=8,ncol=2)
    fig.suptitle("Directional Hessian variation at initialization (5 seeds)",fontsize=13)
    fig.savefig(OUT/"hessian_variation.svg")
    plt.close(fig)

if __name__=="__main__":
    main()
