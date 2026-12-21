"""Generate editable SVG figures from actual saved CSV results."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiment import OUT, METHODS
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"svg.fonttype":"none",
                     "axes.spines.top":False,"axes.spines.right":False})
colors=["#8596ac","#416b9b","#cf8b47","#237c71"]
labels=["Pathwise 8","Pathwise 16","Antithetic 16","Adaptive 8+8"]
def read(name):
    return list(csv.DictReader((OUT/name).open()))
s=read("scalar.csv")
d=read("diagnostics.csv")
fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
scalar_methods=["score_16",*METHODS]
scalar_vals=[float(next(r["trace_cov"] for r in s if r["method"]==m)) for m in scalar_methods]
ax=axes[0]
bars=ax.barh(["Score 16",*labels],scalar_vals,color=["#a8a8a8",*colors])
ax.set_xscale("log")
ax.invert_yaxis()
ax.set_xlim(.008,5)
ax.set_xlabel("Trace covariance (log scale)")
ax.set_title("Gaussian quadratic | 5,000 repetitions")
for bar,v in zip(bars,scalar_vals):
    ax.text(v*1.05,bar.get_y()+bar.get_height()/2,f"{v:.3f}",va="center",fontsize=9)
ax=axes[1]
vals=[np.array([float(r["trace_cov"]) for r in d if r["method"]==m]) for m in METHODS]
ax.barh(labels,[v.mean() for v in vals],xerr=[v.std(ddof=1) for v in vals],color=colors,
        capsize=3,error_kw={"ecolor":"#3d4854","lw":1.3})
for i,v in enumerate(vals):
    ax.scatter(v,np.full(len(v),i),s=15,c="#22313c",zorder=3)
ax.invert_yaxis();ax.set_xlim(0,1.5);ax.set_xlabel("Encoder gradient covariance trace")
ax.set_title("Nonlinear VAE | mean ± seed SD (n=3)")
fig.suptitle("Equal latent-draw budgets: adaptive control is problem-dependent",fontsize=13,fontweight="bold")
fig.savefig(OUT/"variance_comparison.svg",bbox_inches="tight")
plt.close(fig)
tr=read("training.csv")
fig,ax=plt.subplots(figsize=(8,4.5),layout="constrained")
epochs=sorted(set(int(r["epoch"]) for r in tr))
for m,label,c in zip(METHODS,labels,colors):
    means=[];std=[]
    for e in epochs:
        y=np.array([float(r["negative_elbo"]) for r in tr if r["method"]==m and int(r["epoch"])==e])
        means.append(y.mean());std.append(y.std(ddof=1))
    a=np.array(means);b=np.array(std)
    ax.plot(epochs,a,label=label,color=c,lw=2,marker="o",ms=3)
    ax.fill_between(epochs,a-b,a+b,color=c,alpha=.09)
ax.set_xlabel("Epoch");ax.set_ylabel("Held-out negative ELBO (nats / image)")
ax.set_title("VAE training: similar held-out objectives",loc="left",fontweight="bold")
ax.set_xticks(epochs);ax.legend(frameon=False,ncols=2);ax.grid(axis="y",alpha=.15)
fig.savefig(OUT/"training_curves.svg",bbox_inches="tight")
plt.close(fig)
