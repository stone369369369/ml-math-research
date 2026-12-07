from pathlib import Path
import csv
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
rows=list(csv.DictReader((root/"results/coverage.csv").open()))
(root/"figures").mkdir(exist_ok=True)
for p in [.02,.1,.5]:
    for metric in ["exact_coverage","expected_width"]:
        fig,ax=plt.subplots()
        for method in ["Wald","Wilson"]:
            r=[x for x in rows if float(x["p"])==p and x["method"]==method]
            ax.plot([int(x["n"]) for x in r],[float(x[metric]) for x in r],marker="o",label=method)
        if metric=="exact_coverage": ax.axhline(.95,linestyle="--",label="Nominal")
        ax.set(xscale="log",xlabel="Sample size",ylabel=metric,title=f"p={p}")
        ax.legend()
        fig.savefig(root/"figures"/f"{metric}_{p}.png",dpi=160)
        plt.close(fig)
