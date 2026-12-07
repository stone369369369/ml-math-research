import csv
from pathlib import Path
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
with (root/"results/coverage_results.csv").open() as f:
    rows=list(csv.DictReader(f))
(root/"figures").mkdir(exist_ok=True)
for metric in ("exact","mean_width"):
    for p in ("0.02","0.1","0.5"):
        fig,ax=plt.subplots()
        for method in ("Wald","Wilson"):
            subset=[r for r in rows if r["p"]==p and r["method"]==method]
            ax.plot([int(r["n"]) for r in subset],[float(r[metric]) for r in subset],marker="o",label=method)
        if metric=="exact":
            ax.axhline(.95,linestyle="--",label="Nominal")
        ax.set(xscale="log",xlabel="Sample size",ylabel=metric,title=f"p={p}")
        ax.legend()
        fig.savefig(root/"figures"/f"{metric}_{p}.png",dpi=160,bbox_inches="tight")
        plt.close(fig)
