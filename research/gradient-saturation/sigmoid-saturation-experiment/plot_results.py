"""Generate the four-panel figure from the analytical functions and archived CSV."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiment import OUT, sigmoid, slope
plt.rcParams.update({"font.size":10,"svg.fonttype":"none","axes.spines.top":False,
                     "axes.spines.right":False,"axes.grid":True,"grid.alpha":.2})
fig,ax=plt.subplots(2,2,figsize=(11,7),layout="constrained")
z=np.linspace(-20,20,401)
ax[0,0].plot(z,sigmoid(z),label="sigmoid",color="#236e94")
ax[0,0].plot(z,slope(z),label="derivative",color="#d46a2a")
ax[0,0].scatter([0],[.25],color="#d46a2a",s=25)
ax[0,0].set(xlabel="Preactivation z",ylabel="Value",title="A. Probability and local slope")
ax[0,0].legend()
for z0 in [0,2,5,10]:
    depths=np.arange(1,33)
    ax[0,1].plot(depths,depths*np.log10(slope(np.float64(z0))),label=f"z={z0}")
ax[0,1].set(xlabel="Depth L (unit weights)",ylabel="log10 gradient ratio",title="B. Controlled scalar-chain attenuation")
ax[0,1].legend()
rows=list(csv.DictReader((OUT/"summary.csv").open()))
styles=[("sigmoid",1,0,"Sigmoid g=1, b=0"),("sigmoid",4,0,"Sigmoid g=4, b=0"),
        ("sigmoid",1,5,"Sigmoid g=1, b=5"),("sigmoid",4,5,"Sigmoid g=4, b=5"),
        ("tanh",1,0,"Tanh g=1, b=0")]
for a,g,b,label in styles:
    sel=lambda step: sorted([r for r in rows if r["activation"]==a and int(r["gain"])==g and int(r["bias"])==b and int(r["step"])==step],key=lambda r:int(r["depth"]))
    initial=sel(0); final=sel(150)
    ds=[int(r["depth"]) for r in initial]
    ax[1,0].plot(ds,[float(r["first_grad_norm_median"]) for r in initial],marker="o",label=label)
    ax[1,1].errorbar(ds,[100*float(r["test_accuracy_mean"]) for r in final],
                    yerr=[100*float(r["test_accuracy_sd"]) for r in final],marker="o",capsize=3,label=label)
ax[1,0].set(yscale="log",xticks=[2,8,16],xlabel="Hidden depth",ylabel="Median first-layer gradient norm",title="C. Initialization gradient (5 seeds)")
ax[1,1].set(xticks=[2,8,16],xlabel="Hidden depth",ylabel="Test accuracy (%)",title="D. After 150 SGD updates (mean ± SD)")
ax[1,1].axhline(50,linestyle=":",color="gray",linewidth=1)
handles,labels=ax[1,0].get_legend_handles_labels()
fig.legend(handles,labels,loc="outside lower center",ncols=3,frameon=False)
fig.savefig(OUT/"saturation_study.svg")
