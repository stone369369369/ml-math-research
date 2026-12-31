"""Recreate figure from measured CSV, preserving zero observations."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from study import OUT

def load():
    with (OUT/"sweep.csv").open() as f: return list(csv.DictReader(f))

def values(rows, case, dtype, metric):
    r=[a for a in rows if a["case"]==case and a["dtype"]==dtype]
    return np.array([float(a["epsilon"]) for a in r]), np.array([float(a[metric]) if a[metric] else np.nan for a in r])

def plot_positive(ax, x, y, label, **kwargs):
    ax.loglog(x,np.where(y>0,y,np.nan),label=label,**kwargs)

def main():
    r=load()
    fig,axes=plt.subplots(1,3,figsize=(12.4,4.0),layout="constrained")
    ax=axes[0]
    x,y=values(r,"quadratic","float64","e1")
    ax.loglog(x,np.sqrt(5)*x*x,"--",color="#202a40",label="Exact theory: slope 2")
    plot_positive(ax,x,y,"float64 observed",color="#00867f",marker="o",markersize=4)
    x,y=values(r,"quadratic","float32","e1")
    plot_positive(ax,x,y,"float32 observed",color="#ce6c26",marker="s",markersize=4)
    ax.set(title="A. Quadratic precision audit",ylabel="Absolute remainder norm",xlabel="Perturbation ε")
    ax.legend(fontsize=8); ax.text(.03,.04,"Zero errors omitted from log axes",transform=ax.transAxes,fontsize=7.5)
    ax=axes[1]
    for c,label,color in [("quadratic","Quadratic: p≈2","#00867f"),("cubic_flat","Cubic: p=3","#4263a5"),("relu_kink","ReLU kink: p=1","#ce6c26")]:
        x,y=values(r,c,"float64","e1")
        plot_positive(ax,x[:4],y[:4],label,color=color,marker="o",markersize=4)
    ax.set(title="B. Order under different assumptions",xlabel="Perturbation ε")
    ax.legend(fontsize=8)
    ax=axes[2]
    for metric,label,color in [("e1","First-order remainder","#00867f"),("e2","Second-order remainder","#4263a5")]:
        all_y=[]
        names=sorted({a["case"] for a in r if a["family"]=="tanh" and a["dtype"]=="float64"})
        for c in names:
            x,y=values(r,c,"float64",metric)
            all_y.append(y)
        arr=np.array(all_y)
        median=np.median(arr,axis=0)
        low,high=np.quantile(arr,[.25,.75],axis=0)
        plot_positive(ax,x[:7],median[:7],label,color=color,marker="o",markersize=4)
        ax.fill_between(x[:7],np.where(low[:7]>0,low[:7],np.nan),np.where(high[:7]>0,high[:7],np.nan),color=color,alpha=.17)
    ax.set(title="C. 20 tanh networks (median + IQR)",xlabel="Perturbation ε")
    ax.legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.16,which="both")
        ax.axvspan(1e-4,1e-1,color="#a7b0bf",alpha=.09,zorder=-1)
    fig.suptitle("Jacobian Taylor approximation: convergence and finite precision",fontsize=14,fontweight="bold")
    fig.savefig(OUT/"convergence.png",dpi=150,facecolor="white")
    plt.close(fig)
if __name__=="__main__":
    main()
