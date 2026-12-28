"""Experiment 3: controlled scalar chains, random MLP probes and BCE training.
CPU only. Run from any directory; outputs are written next to this script.
"""
import csv
import json
import platform
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DEPTHS = (1, 5, 10, 20, 50, 100)
SEEDS = tuple(range(30))
SCALAR_CASES = {
    "sigmoid_centered": ("sigmoid", 1., 0.),
    "sigmoid_saturated": ("sigmoid", 1., 4.),
    "sigmoid_critical": ("sigmoid", 4., 0.),
    "sigmoid_expanding": ("sigmoid", 5., 0.),
    "tanh_centered": ("tanh", 1., 0.),
    "relu_active": ("relu", 1., 1.),
    "relu_inactive": ("relu", 1., -1.),
}
CONDITIONS = (
    ("sigmoid", "xavier", 1.),
    ("sigmoid", "he", np.sqrt(2.)),
    ("tanh", "xavier", 1.),
    ("relu", "xavier", 1.),
    ("relu", "he", np.sqrt(2.)),
)

def activate(z, kind):
    if kind == "sigmoid":
        return np.exp(-np.logaddexp(0., -z))
    if kind == "tanh":
        return np.tanh(z)
    if kind == "relu":
        return np.maximum(z, 0.)
    raise ValueError(kind)

def derivative(z, h, kind):
    if kind == "sigmoid":
        # Stable equivalent of sigmoid(z)*(1-sigmoid(z)).
        return np.exp(-np.logaddexp(0., -z) - np.logaddexp(0., z))
    if kind == "tanh":
        return 1. - h*h
    if kind == "relu":
        return (z > 0).astype(z.dtype)
    raise ValueError(kind)

def scalar_chain(depth, kind, weight, target_z, dtype=np.float64):
    """Choose bias at reference point, then hold it FIXED during differentiation."""
    h = np.array(0., dtype=dtype)
    h0 = h.copy()
    biases, local = [], []
    for _ in range(depth):
        b = np.array(target_z - weight*h, dtype=dtype)
        z = weight*h + b
        h = activate(z, kind)
        biases.append(b)
        local.append(weight*derivative(z, h, kind))
    gradient = np.prod(np.array(local, dtype=dtype), dtype=dtype)
    return h0, biases, float(gradient)

def mlp_forward(x, weights, kind):
    # Row-vector convention; W shape (fan_in, fan_out).
    hs, zs = [x], []
    for w in weights:
        z = hs[-1] @ w
        zs.append(z)
        hs.append(activate(z, kind))
    return hs, zs

def mlp_backward(hs, zs, weights, kind, upstream):
    g = upstream
    grads = []
    for l in reversed(range(len(weights))):
        dz = g * derivative(zs[l], hs[l+1], kind)
        grads.append(hs[l].T @ dz)
        g = dz @ weights[l].T
    return g, grads[::-1]

def probe_inputs(seed, width=32, max_depth=100):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(1, width))
    q = rng.normal(size=(1, width))
    q /= np.linalg.norm(q)
    base = rng.normal(size=(max_depth, width, width)) / np.sqrt(width)
    return x, q, base

def probe(seed, depth, kind, gain, width=32):
    x, q, base = probe_inputs(seed, width)
    weights = [gain*w for w in base[:depth]]
    hs, zs = mlp_forward(x, weights, kind)
    g, _ = mlp_backward(hs, zs, weights, kind, q)
    norm = float(np.linalg.norm(g))
    return norm

def quantiles(values):
    return [float(x) for x in np.quantile(values, [.25, .5, .75])]

def scalar_rows():
    rows = []
    for name, (kind, weight, target_z) in SCALAR_CASES.items():
        factor = float(weight*derivative(np.array(target_z), activate(np.array(target_z), kind), kind))
        for depth in DEPTHS:
            _, _, g64 = scalar_chain(depth, kind, weight, target_z, np.float64)
            _, _, g32 = scalar_chain(depth, kind, weight, target_z, np.float32)
            theory = factor**depth
            assert np.isclose(g64, theory, rtol=2e-12, atol=0)
            rows.append(dict(case=name, depth=depth, weight=weight, logit=target_z,
                             local_factor=factor, theory=theory, float64=g64, float32=g32))
    return rows

def random_rows():
    raw, summary = [], []
    for kind, init, gain in CONDITIONS:
        for depth in DEPTHS:
            norms = [probe(seed, depth, kind, gain) for seed in SEEDS]
            for seed, norm in zip(SEEDS, norms):
                raw.append(dict(activation=kind, init=init, depth=depth, seed=seed, norm=norm))
            q25, med, q75 = quantiles(norms)
            summary.append(dict(activation=kind, init=init, depth=depth, q25=q25,
                                median=med, q75=q75, zero_fraction=float(np.mean(np.array(norms)==0))))
    return raw, summary

def make_dataset(seed, width=16):
    rng = np.random.default_rng(seed+1000)
    teacher = rng.normal(size=(width, 1))
    teacher /= np.linalg.norm(teacher)
    x = rng.normal(size=(192, width))
    y = (x @ teacher > 0.).astype(np.float64)
    return x[:128], y[:128], x[128:], y[128:]

def bce(logits, y):
    return float(np.mean(np.logaddexp(0., (1.-2.*y)*logits)))

def training_trial(seed, depth, kind, gain, steps=150, lr=.1):
    x, y, xt, yt = make_dataset(seed)
    rng = np.random.default_rng(seed+2000)
    width = x.shape[1]
    weights = [gain*rng.normal(size=(width,width))/np.sqrt(width) for _ in range(depth)]
    # Paired readout across depth and activation (separate RNG).
    out = np.random.default_rng(seed+3000).normal(size=(width,1))/np.sqrt(width)
    bias = np.zeros((1,1))
    trace = []
    for step in range(steps+1):
        hs, zs = mlp_forward(x, weights, kind)
        logits = hs[-1] @ out + bias
        delta = (activate(logits, "sigmoid") - y)/len(y)
        g, grads = mlp_backward(hs, zs, weights, kind, delta @ out.T)
        gout = hs[-1].T @ delta
        if step in (0, 10, 50, steps):
            held = mlp_forward(xt, weights, kind)[0][-1] @ out + bias
            trace.append(dict(seed=seed, depth=depth, activation=kind, step=step,
                train_bce=bce(logits,y), test_bce=bce(held,yt),
                test_accuracy=float(np.mean((held>0)==yt)),
                first_grad=float(np.linalg.norm(grads[0])),
                output_grad=float(np.linalg.norm(gout))))
        if step == steps:
            break
        for w, dw in zip(weights, grads):
            w -= lr*dw
        out -= lr*gout
        bias -= lr*delta.sum(axis=0, keepdims=True)
    return trace

def training_rows():
    return [r for depth in (5,20) for kind, gain in (("sigmoid",1.),("tanh",1.),("relu",np.sqrt(2.)))
            for seed in range(5) for r in training_trial(seed,depth,kind,gain)]

def write_csv(name, rows):
    with (RESULTS/name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def plot(scalar, random, train):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10, "svg.hashsalt":"vanishing-gradients-exp3"})
    fig, axes = plt.subplots(1,3,figsize=(15,4.6),constrained_layout=True)
    for case in ("sigmoid_centered","sigmoid_saturated","sigmoid_critical","sigmoid_expanding","relu_active"):
        r = [v for v in scalar if v["case"]==case]
        axes[0].semilogy([v["depth"] for v in r], [v["theory"] for v in r], "o-", label=case.replace("_"," "))
    axes[0].set(title="A. Controlled scalar chains", ylabel="Absolute input gradient", xlabel="Depth")
    axes[0].legend(fontsize=8)
    for kind, init, _ in CONDITIONS:
        r = [v for v in random if (v["activation"],v["init"])==(kind,init)]
        x = [v["depth"] for v in r]
        # Zero values cannot be displayed on logarithmic axes, report in CSV.
        def positive(k): return [v[k] if v[k]>0 else np.nan for v in r]
        line, = axes[1].semilogy(x, positive("median"),"o-",label=f"{kind} / {init}")
        axes[1].fill_between(x,positive("q25"),positive("q75"),color=line.get_color(),alpha=.13)
    axes[1].set(title="B. Random MLP (30 seeds)",ylabel="Input-gradient norm (median/IQR)", xlabel="Depth")
    axes[1].legend(fontsize=8)
    for kind in ("sigmoid","tanh","relu"):
        for depth in (5,20):
            med = [np.median([r["train_bce"] for r in train if r["activation"]==kind and r["depth"]==depth and r["step"]==s]) for s in (0,10,50,150)]
            axes[2].plot((0,10,50,150),med,marker="o",linestyle="-" if depth==5 else "--",label=f"{kind}, depth {depth}")
    axes[2].set(title="C. Synthetic BCE training (5 seeds)",ylabel="Median train BCE",xlabel="Gradient steps")
    axes[2].legend(fontsize=8)
    for ax in axes: ax.grid(alpha=.22)
    fig.savefig(RESULTS/"gradient_decay.svg",metadata={"Date":None})
    plt.close(fig)

def main():
    RESULTS.mkdir(exist_ok=True)
    scalar = scalar_rows()
    raw, random = random_rows()
    train = training_rows()
    write_csv("scalar.csv",scalar)
    write_csv("random_trials.csv",raw)
    write_csv("random_summary.csv",random)
    write_csv("training.csv",train)
    summary = dict(python=platform.python_version(), numpy=np.__version__, scalar_cases=len(scalar),
        random_trials=len(raw), training_runs=30,
        random_depth20=[r for r in random if r["depth"]==20],
        random_depth50=[r for r in random if r["depth"]==50],
        training_medians=[dict(activation=k,depth=d,step=s,**{
            key:float(np.median([r[key] for r in train if r["activation"]==k and r["depth"]==d and r["step"]==s]))
            for key in ("train_bce","test_accuracy","first_grad","output_grad")})
            for k in ("sigmoid","tanh","relu") for d in (5,20) for s in (0,150)])
    (RESULTS/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    plot(scalar,random,train)
    print(json.dumps(summary,indent=2))

if __name__ == "__main__":
    main()
