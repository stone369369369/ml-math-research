"""Dense reference on a tiny Transformer checkpoint, not part of training cost."""
from experiments import *
def main():
    torch.manual_seed(12); m=TinyTransformer(); ps=tuple(m.parameters())
    X,y=data(12,24); n=sum(p.numel() for p in ps)
    _,op=hvp_operator(objective(m,X,y),ps)
    start=time.perf_counter()
    H=torch.stack([op(v) for v in torch.eye(n)],dim=1); symmetry_error=scalar((H-H.T).abs().max())
    ev=torch.linalg.eigvalsh((H+H.T)/2); t=time.perf_counter()-start
    rows=[]
    for k in (2,3,5,10,20):
        start=time.perf_counter(); e=lanczos(op,n,k,123); dt=time.perf_counter()-start
        rows.append(dict(k=k,exact_min=scalar(ev[0]),exact_max=scalar(ev[-1]),
            ritz_min=e["lmin"],ritz_max=e["lmax"],
            min_abs_error=abs(e["lmin"]-scalar(ev[0])),max_abs_error=abs(e["lmax"]-scalar(ev[-1])),
            residual_min=e["res_min"],residual_max=e["res_max"],dense_symmetry_max_error=symmetry_error,
            dense_seconds=t,lanczos_seconds=dt))
    save("dense_spectrum_validation",rows)
    s=np.genfromtxt(OUT/"transformer_steps.csv",delimiter=",",names=True,dtype=None,encoding="utf-8")
    fig,ax=plt.subplots(1,2,figsize=(12,4))
    for name in CONFIGS:
        if name in ("SGD","AdamW"):continue
        sub=s[s["method"]==name]; steps=np.arange(0,int(sub["step"].max())+1,5)
        vals=[np.mean(sub["lmin"][sub["step"]==i]) for i in steps]
        ax[0].plot(steps,vals,label=name)
    ax[0].axhline(0,c="k",ls="--");ax[0].set(xlabel="Update",ylabel="Minimum Ritz value",title="Negative curvature in full-batch GD");ax[0].legend(fontsize=7)
    ax[1].semilogy([r["k"] for r in rows],[max(r["max_abs_error"],1e-16) for r in rows],"o-",label="Top eigenvalue")
    ax[1].semilogy([r["k"] for r in rows],[max(r["min_abs_error"],1e-16) for r in rows],"s-",label="Bottom eigenvalue")
    ax[1].set(xlabel="Lanczos iterations",ylabel="Absolute error",title="Dense-reference validation (one checkpoint)");ax[1].legend()
    fig.tight_layout();fig.savefig(FIG/"spectral_validation.png",dpi=160);plt.close(fig)
if __name__=="__main__": main()
