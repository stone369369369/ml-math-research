"""Summarize independent seeds; produce SVG diagnostics from raw CSVs."""
import csv, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path("results")
def read(name): return list(csv.DictReader((root/name).open()))
def group(rows,keys,metrics):
    g=defaultdict(list)
    for r in rows:g[tuple(r[k] for k in keys)].append(r)
    result=[]
    for key,items in g.items():
        row=dict(zip(keys,key));row["n"]=len(items)
        if "failed_epoch" in items[0]:row["completed"]=sum(int(x["failed_epoch"])==-1 for x in items)
        for m in metrics:
            a=np.array([float(x[m]) for x in items]);a=a[np.isfinite(a)]
            row[m+"_mean"]=float(np.mean(a)) if a.size else np.nan
            row[m+"_sd"]=float(np.std(a,ddof=1)) if a.size>1 else np.nan
            row[m+"_n"]=int(a.size)
        result.append(row)
    return result
def write(name,rows):
    with (root/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
mlp=read("mlp_runs.csv")
ms=group(mlp,["depth","activation","init"],["test_acc","test_loss","initial_grad_ratio","initial_jac_max","initial_jac_rms","final_grad_ratio"])
write("mlp_summary.csv",ms)
print("MLP runs / completed:",len(mlp),sum(int(r["failed_epoch"])==-1 for r in mlp))
print("Xavier initialization")
for r in ms:
    if r["init"]=="xavier":print(r["depth"],r["activation"],round(r["test_acc_mean"],4),round(r["test_acc_sd"],4),f'{r["initial_grad_ratio_mean"]:.3e}',f'{r["initial_jac_rms_mean"]:.3e}')
print("Depth16 ReLU init ablation")
for r in ms:
    if r["depth"]=="16" and r["activation"]=="relu":print(r["init"],r["test_acc_mean"],r["initial_grad_ratio_mean"],r["initial_jac_rms_mean"])
fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
for act in dict.fromkeys(r["activation"] for r in ms):
    s=[r for r in ms if r["activation"]==act and r["init"]=="xavier"]
    depths=[int(r["depth"]) for r in s]
    ax[0].errorbar(depths,[r["test_acc_mean"] for r in s],yerr=[r["test_acc_sd"] for r in s],marker="o",label=act)
    ax[1].plot(depths,[max(r["initial_grad_ratio_mean"],1e-300) for r in s],marker="o",label=act)
ax[0].set(ylabel="Test accuracy (mean ± seed SD)",xlabel="Hidden layers",ylim=(0,1))
ax[1].set(ylabel="Initial first / last hidden gradient norm",xlabel="Hidden layers",yscale="log")
for a in ax:a.set_xticks([2,8,16]);a.grid(alpha=.2)
ax[0].legend(fontsize=8)
fig.suptitle(mlp[0]["dataset"]+" | Xavier initialization")
fig.savefig(root/"mlp_diagnostics.svg");plt.close(fig)
if (root/"transformer_runs.csv").exists():
    tr=read("transformer_runs.csv")
    ts=group(tr,["depth","activation","norm","residual"],["jac_max","jac_rms","jac_min","vjp_gain","small_sv_share","output_rms"])
    write("transformer_summary.csv",ts)
    print("Transformer conditions / runs:", len(ts),len(tr))
    print("Depth 8 GELU ablation")
    for r in ts:
        if r["depth"]=="8" and r["activation"]=="gelu":print(r["norm"],r["residual"],f'{r["vjp_gain_mean"]:.5g}',f'{r["jac_max_mean"]:.5g}',f'{r["small_sv_share_mean"]:.5g}')
    print("Depth 8 PreLN residual activation comparison")
    for r in ts:
        if r["depth"]=="8" and r["norm"]=="pre" and r["residual"]=="True":print(r["activation"],r["vjp_gain_mean"],r["jac_max_mean"],r["jac_rms_mean"])
    fig,ax=plt.subplots(1,1,figsize=(8,4.5),layout="constrained")
    names=["none","pre","post"]; kinds=["gelu","silu","swiglu"]; x=np.arange(3)
    for i,kind in enumerate(kinds):
        values=[next(r["vjp_gain_mean"] for r in ts if r["depth"]=="8" and r["activation"]==kind and r["norm"]==n and r["residual"]=="True") for n in names]
        ax.bar(x+(i-1)*.25,values,width=.23,label=kind)
    ax.axhline(1,ls="--",color="#777",label="unit VJP gain")
    ax.set(xticks=x,xticklabels=names,ylabel="Mean cotangent amplification",title="8-layer random encoder | residual enabled")
    ax.legend();ax.grid(axis="y",alpha=.2)
    fig.savefig(root/"transformer_diagnostics.svg");plt.close(fig)
