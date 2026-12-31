"""Create a compact figure from executed CSV/JSON, not from hypothetical numbers."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
OUT=Path(__file__).parent/"results"

def main():
    s=json.loads((OUT/"summary.json").read_text())
    trial=list(csv.DictReader((OUT/"networks.csv").open()))
    precision=list(csv.DictReader((OUT/"precision.csv").open()))
    fig,ax=plt.subplots(1,3,figsize=(12.6,4.1),layout="constrained")
    for name,skip,scaled,color in [("Plain",0,0,"#526e8f"),("Scaled plain",0,1,"#a4a7ad"),
                                    ("Residual",1,0,"#c57b2a"),("Scaled residual",1,1,"#007f78")]:
        g=[r for r in s["groups"] if (r["width"],r["skip"],r["scaled"])==(32,skip,scaled)]
        g=sorted(g,key=lambda r:r["depth"])
        xx=[r["depth"] for r in g]
        ax[0].plot(xx,[r["sigma_max_median"] for r in g],"o-",color=color,label=name)
        ax[0].fill_between(xx,[r["sigma_max_q25"] for r in g],[r["sigma_max_q75"] for r in g],color=color,alpha=.15)
    ax[0].set(yscale="log",xticks=[2,8,32],xlabel="Depth",ylabel="Largest singular value",title="A. Gradient amplification (width 32)")
    ax[0].axhline(1,color="gray",ls=":",lw=.9); ax[0].legend(fontsize=8)
    for metric,sty,label in [("power_error_median","o-","Median"),("power_error_max","s--","Worst")]:
        ax[1].plot([1,4,16],[100*s[metric][str(k)] for k in (1,4,16)],sty,label=label)
    ax[1].set(yscale="log",xticks=[1,4,16],xlabel="Power iterations",ylabel="Relative error (%)",title="B. Spectral estimation (240 trials)")
    ax[1].legend(fontsize=8)
    p=sorted([r for r in precision if r["dtype"]=="float32" and float(r["z"])>=0],key=lambda r:float(r["z"]))
    for key,label,color in [("sigmoid_naive","Naive","#c57b2a"),("sigmoid_stable","Stable","#007f78")]:
        vals=np.array([float(r[key]) for r in p])
        # Render exact zeros in a separate strip below all nonzero values.
        x=np.array([float(r["z"]) for r in p])
        ax[2].plot(x,np.where(vals>0,vals,np.nan),"o-",label=label,color=color)
        if np.any(vals==0): ax[2].scatter(x[vals==0],np.full(sum(vals==0),1e-39),marker="x",color=color,label="Naive rounded to 0")
    ax[2].set(yscale="log",ylim=(3e-40,1),xlabel="Positive logit",ylabel="Sigmoid derivative",title="C. Float32 cancellation")
    ax[2].legend(fontsize=8,loc="upper right")
    for a in ax: a.grid(alpha=.2)
    fig.suptitle("Jacobian diagnostics: exact SVD, matrix-free estimation and numerical precision",fontsize=14)
    plt.rcParams["svg.fonttype"]="none"
    fig.savefig(OUT/"diagnostics.svg",metadata={"Date":None})
    plt.close(fig)

if __name__=="__main__":main()
