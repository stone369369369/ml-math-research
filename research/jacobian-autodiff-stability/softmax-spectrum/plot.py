"""Create a compact vector figure directly from executed CSVs."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from study import OUT

def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))

sweep = read("symmetric_sweep.csv")
asym = read("asymmetric_tail.csv")
three = [r for r in sweep if int(r["k"]) == 3]
a = np.array([float(r["a"]) for r in three])
lo = np.array([float(r["lambda_min_positive"]) for r in three])
hi = np.array([float(r["lambda_max"]) for r in three])
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), layout="constrained")
ax=axes[0]
ax.plot(a, hi, label=r"$\lambda_{max}$", color="#087f8c", linewidth=2.5)
ax.plot(a, lo, label=r"$\lambda_{min}^{+}$", color="#6554c0", linewidth=2.5)
ax.axhline(0, linestyle="--", color="#789", label=r"$\lambda_0$")
ax.scatter([.5],[.375],color="#087f8c",zorder=4)
ax.annotate("peak (0.5, 0.375)", (.5,.375), xytext=(.54,.40),
            arrowprops={"arrowstyle":"-","color":"#555"},fontsize=9)
ax.set(xlabel="Dominant probability a",ylabel="Eigenvalue",title="A. Three-class spectrum",ylim=(-.012,.43))
ax.legend(loc="lower left",fontsize=9)
ax=axes[1]
for k in [3,5,10,32]:
    rr=[r for r in sweep if int(r["k"])==k]
    ax.plot([float(r["a"]) for r in rr],[float(r["lambda_max"]) for r in rr],label=f"K={k}",linewidth=2)
ax.set(xlabel="Dominant probability a",ylabel="Largest eigenvalue",title="B. Class-count sensitivity")
ax.legend(fontsize=9)
ax=axes[2]
t=[float(r["tail_fraction"]) for r in asym]
ax.plot(t,[float(r["lambda_max"]) for r in asym],label=r"$\lambda_{max}$",color="#087f8c",linewidth=2.5)
ax.plot(t,[float(r["lambda_min_positive"]) for r in asym],label=r"$\lambda_{min}^{+}$",color="#6554c0",linewidth=2.5)
ax.set(xlabel="Tail split t (a = 0.75)",ylabel="Eigenvalue",title="C. Same confidence, different spectrum")
ax.legend(fontsize=9)
for ax in axes:
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(alpha=.2)
fig.savefig(OUT/"spectrum.svg",metadata={"Date":None})
plt.close(fig)
