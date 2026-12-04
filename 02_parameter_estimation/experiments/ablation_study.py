import csv
from pathlib import Path
import numpy as np
from numpy_implementation.map_estimation import shrinkage
from numpy_implementation.adaptive_prior import select_strength, oracle_strength, fixed_risk

ROOT = Path(__file__).resolve().parents[1]

def run(trials=10000, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for n in [5,10,20,50,100,1000]:
        for p in [.1,.3,.5,.7,.9]:
            k = rng.binomial(n,p,size=trials)
            vk = rng.binomial(n,p,size=trials)
            for m in [.1,.3,.5,.7,.9]:
                adaptive, chosen = select_strength(k,n,vk,n,m)
                lam = oracle_strength(p,m)
                oracle = np.full(trials,m) if np.isinf(lam) else shrinkage(k,n,m,lam)
                methods = [(f"fixed_{s}",shrinkage(k,n,m,s),s) for s in [0,1,2,5,10,20,50,100]]
                methods += [("validation",adaptive,float(chosen.mean())),("oracle",oracle,lam),("pooled_mle",(k+vk)/(2*n),0)]
                for name, q, strength in methods:
                    errors = (q-p)**2
                    mse = errors.mean()
                    bias = q.mean()-p
                    variance = q.var()
                    assert np.isclose(mse,bias*bias+variance)
                    theoretical = fixed_risk(p,n,m,strength)[2] if name.startswith("fixed_") else float("nan")
                    rows.append(dict(n=n,p=p,center=m,method=name,strength=strength,bias=bias,variance=variance,mse=mse,mse_se=errors.std(ddof=1)/np.sqrt(trials),theoretical_mse=theoretical,trials=trials,seed=seed))
    return rows

def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = run()
    (ROOT/"results").mkdir(exist_ok=True)
    (ROOT/"figures").mkdir(exist_ok=True)
    with (ROOT/"results"/"ablation.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for m in [.1,.5,.7]:
        r=[x for x in rows if x["n"]==10 and x["p"]==.7 and x["center"]==m and x["method"].startswith("fixed_")]
        plt.errorbar([x["strength"] for x in r],[x["mse"] for x in r],yerr=[1.96*x["mse_se"] for x in r],marker="o",label=f"prior center={m}")
    plt.xlabel("Prior strength")
    plt.ylabel("Parameter MSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ROOT/"figures"/"prior_sensitivity.png",dpi=160)
    plt.close()
    print(f"Wrote {len(rows)} experiment rows")

if __name__=="__main__":
    main()
