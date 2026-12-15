# Experiment 04 — Attention Jacobian Spectrum, Hessian-Vector Products, Gradient Stability and Curvature-Aware Optimization

Lecture 07: Matrix Differentiation, Trace Techniques and Matrix Backpropagation

**[Detailed Mathematical Derivations (ten sections)](MATHEMATICAL_DERIVATIONS.md)**: definition, symbols, step-by-step derivation, intermediate calculations, proofs, worked ML/DL examples, NumPy implementation, PyTorch verification, experimental analysis and limitations.

## Abstract

This study builds a bridge from classical worked examples (the softmax Jacobian, multinomial logistic regression and gradient descent on a quadratic) to a reproducible deep-learning experiment on single-head self-attention.

We prove that the softmax Jacobian $J(a)=\operatorname{diag}(a)-aa^\top$ is positive semidefinite with $a_{(2)}\le\lambda_{\max}(J)\le\min(\max_ia_i,\tfrac12)$. From this we derive a local Lipschitz bound for attention and a Kronecker smoothness bound for softmax regression. All derivatives are implemented manually in NumPy and verified against PyTorch autograd to within $3\times10^{-15}$.

Four experiments (E1–E4) follow:
- **E1:** zero violations of the spectral theorem in 17,500 random draws.
- **E2:** omitting $1/\sqrt{d_k}$ saturates attention (entropy falls to $0.18\log n$), yet *increases* the input-Jacobian norm from about 2.2–2.4 to 13.4.
- **E3:** central-difference HVPs show the predicted $O(h^2)$ truncation with an optimum at $h=10^{-5}$, and Lanczos estimates the sharpness to machine precision in 20 HVPs.
- **E4:** on an attention classifier trained by full-batch gradient descent, the sharpness rises progressively. Fixed steps above $2/\lambda_{\max}$ continue to train non-monotonically (edge of stability) but diverge in 2 of 10 runs at $\eta=8$. Curvature-aware steps $\eta_t=1/\hat\lambda_t$ give strictly monotone training, but a higher final loss than the best fixed step.

These are reproducible small-scale results, not claims of a new optimiser.

## 1. Research questions and hypotheses

| | Question | Hypothesis |
|---|---|---|
| RQ1 | Does the softmax Jacobian satisfy the spectral bounds of Theorem 1 numerically? | H1: no violations at tolerance $10^{-12}$. |
| RQ2 | How does omitting the $1/\sqrt{d_k}$ scale change the attention Jacobian spectrum? | H2: logits grow as $\sqrt{d_k}$, attention saturates, and per-row softmax curvature falls. |
| RQ3 | How accurate are finite-difference HVPs, and how fast does Lanczos estimate the sharpness? | H3: central differences show $O(h^2)$ truncation with an optimum near $\varepsilon^{1/3}$; Lanczos outperforms power iteration at equal HVP count. |
| RQ4 | Does curvature-aware GD stabilise training relative to fixed steps? | H4: $\eta_t=1/\hat\lambda_t$ prevents loss increases; fixed $\eta>2/\lambda_{\max}$ produces oscillation or divergence. |

The hypotheses and the E1–E3 protocols were written before the full run. For E4, the $\eta=8$ arm and the divergence rule were added after a two-seed smoke test showed that $\eta=4$ already operates above $2/\lambda_{\max}$. The protocol was then frozen before the 10-seed run reported here.

## 2. Experimental protocol

All computations use float64 on CPU with one thread. Seeds are fixed in the code.

- **E1.** Logits $s=\beta z$ with $z\sim\mathcal N(0,I_n)$, for $n\in\{2,4,8,16,64\}$ and $\beta\in\{0,0.5,1,2,4,8,16\}$, with 500 draws per cell. Checks: positive semidefiniteness, $J\mathbf 1=0$, the trace identity, and the upper and lower bounds.
- **E2.** $n=8$, $d=16$, $d_v=8$ and $d_k\in\{4,16,64\}$, with or without $1/\sqrt{d_k}$, and 20 seeds per cell. $X$ has independent $\mathcal N(0,1)$ entries; the weights have independent $\mathcal N(0,1/d)$ entries. The full $64\times128$ Jacobian is assembled from manual JVPs and cross-checked against `torch.func.jacrev` in every run.
- **E3.** A mean-pooled attention classifier ($d=8$, $d_k=d_v=4$, $C=3$, 108 parameters) evaluated on 32 sequences of 8 tokens, with 10 seeds. Central and forward HVPs for $h\in\{10^{-1},\dots,10^{-9}\}$ are compared against double-backward HVPs. Lanczos and power iteration with $m\in\{5,10,20,40\}$ HVPs are compared against the dense autograd Hessian.
- **E4.** A teacher-student binary task. Labels are the argmax of a random attention classifier (weights $\times2$) with 5% of labels flipped. There are 256 training and 2,048 test sequences ($n=8$, $d=8$, $d_k=d_v=4$, 104 parameters) and 10 seeds. All methods share data and initialisation within a seed, and run 300 full-batch steps.
  - Methods: GD with $\eta\in\{0.1,1,4,8\}$; curvature-aware GD ($c_\eta=1$, 10 Lanczos HVPs every 10 steps, $\eta_{\mathrm{cap}}=10$); Adam ($\text{lr}=0.01$).
  - The sharpness of every run is logged every 10 steps by 10-step Lanczos. Only the curvature-aware method uses it.
  - A run is declared divergent once $L_t>10^3L_0$ or the loss is non-finite.
  - Paired 95% t-intervals over seeds, unadjusted.

## 3. Results

### 3.1 Verification ([verification.json](verification.json))

The maximum absolute discrepancy between manual NumPy derivatives and PyTorch autograd over 10 seeds is:
- softmax Jacobian $3.5\times10^{-17}$;
- attention input Jacobian $2.8\times10^{-15}$;
- attention parameter and input gradients $1.3\times10^{-15}$;
- classifier gradient $2.2\times10^{-16}$;
- softmax-regression HVP $2.2\times10^{-16}$ and Hessian $1.7\times10^{-16}$.

The relative discrepancy of the central-difference classifier HVP is $1.4\times10^{-10}$, and the Lanczos top eigenvalue error is $4.9\times10^{-15}$. Both proven upper bounds held on every seed.

### 3.2 E1 — Softmax Jacobian spectrum ([e1_softmax_spectrum.csv](e1_softmax_spectrum.csv))

Zero violations of all five properties in 17,500 draws (H1 supported). The bound $\tfrac12$ is attained by uniform two-token attention. For $n\ge4$, the mean $\lambda_{\max}$ is non-monotone in the logit scale:

| $n$ | $\beta=0$ | 0.5 | 1 | 2 | 4 | 8 | 16 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.250 | 0.327 | **0.343** | 0.298 | 0.196 | 0.122 | 0.058 |
| 16 | 0.063 | 0.129 | 0.204 | **0.276** | 0.258 | 0.175 | 0.086 |
| 64 | 0.016 | 0.044 | 0.098 | 0.211 | **0.261** | 0.193 | 0.121 |

![E1](e1_softmax_spectrum.svg)

### 3.3 E2 — Attention input-Jacobian spectrum ([summary](e2_attention_jacobian_summary.csv), [raw](e2_attention_jacobian_raw.csv))

Means over 20 seeds (± sample SD where shown):

| $d_k$ | $1/\sqrt{d_k}$ | logit SD | entropy / $\log n$ | mean row $\lambda_{\max}(J)$ | $\rho=\max_i$ | $\|\mathcal J\|_2$ | value path | score path | stable rank | bound / actual |
|---:|:--:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | yes | 0.979 | 0.846 ± 0.069 | 0.251 | 0.327 | 2.385 ± 0.651 | 1.685 | 1.989 | 5.99 | 5.28 |
| 4 | no | 1.957 | 0.638 ± 0.092 | 0.281 | 0.370 | 4.134 ± 1.368 | 1.953 | 3.939 | 5.08 | 6.51 |
| 16 | yes | 0.958 | 0.843 ± 0.048 | 0.260 | 0.320 | 2.380 ± 0.549 | 1.599 | 2.016 | 6.15 | 5.50 |
| 16 | no | 3.832 | 0.354 ± 0.092 | 0.229 | 0.420 | 7.764 ± 2.857 | 2.192 | 7.666 | 3.75 | 8.53 |
| 64 | yes | 0.934 | 0.851 ± 0.043 | 0.264 | 0.334 | 2.190 ± 0.332 | 1.650 | 1.768 | 6.57 | 8.03 |
| 64 | no | 7.471 | 0.176 ± 0.060 | 0.166 | 0.420 | 13.421 ± 5.730 | 2.451 | 13.336 | 2.56 | 12.60 |

H2 is supported for logit growth ($\approx0.98\sqrt{d_k}$) and saturation (entropy falls and the mean row curvature falls). However, the layer Jacobian does not vanish: it grows six-fold and becomes low-rank, because the score path scales with $c$. The worst manual-versus-`jacrev` error over all 120 runs is $1.1\times10^{-14}$.

![E2](e2_attention_jacobian.svg)

### 3.4 E3 — HVP accuracy and Lanczos ([finite differences](e3_hvp_finite_difference.csv), [Lanczos](e3_lanczos.csv))

Median relative HVP error over 10 seeds:

| $h$ | $10^{-1}$ | $10^{-2}$ | $10^{-3}$ | $10^{-4}$ | $10^{-5}$ | $10^{-6}$ | $10^{-7}$ | $10^{-8}$ | $10^{-9}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| central | 1.5e-3 | 1.5e-5 | 1.5e-7 | 1.5e-9 | **5.8e-11** | 5.2e-10 | 5.3e-9 | 5.0e-8 | 5.4e-7 |
| forward | 3.3e-2 | 3.3e-3 | 3.3e-4 | 3.3e-5 | 3.3e-6 | 3.3e-7 | **3.6e-8** | 1.0e-7 | 1.1e-6 |

Median relative error of the top eigenvalue, for Lanczos versus power iteration at equal HVP count: $2.7\times10^{-2}$ vs $1.1\times10^{-1}$ (5 HVPs), $4.0\times10^{-6}$ vs $6.3\times10^{-3}$ (10), and $9.0\times10^{-16}$ vs $1.2\times10^{-5}$ (20). H3 is supported. The Hessian at initialisation is indefinite: a median of 42% of its eigenvalues are negative, and the median $\lambda_{\min}=-0.21$ against $\lambda_{\max}=0.35$.

![E3](e3_hvp_error.svg)

### 3.5 E4 — Gradient stability and curvature-aware optimisation ([summary](e4_optimization_summary.csv), [raw](e4_optimization_raw.csv), [paired contrasts](e4_paired_contrasts.csv), [traces](e4_traces.json))

Means ± SD over 10 seeds. The final training loss for $\eta=8$ averages the 8 non-divergent runs.

| Method | Final train loss | Train acc. | Test acc. | Loss increases / 300 | Diverged | Final sharpness | Mean step | Extra HVPs | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GD $\eta=0.1$ | 0.483 ± 0.060 | 0.770 | 0.714 ± 0.021 | 0.0 | 0/10 | 0.442 | 0.100 | 0 | 1.83 |
| GD $\eta=1$ | 0.189 ± 0.075 | 0.929 | 0.721 ± 0.025 | 15.2 | 0/10 | 2.173 | 1.000 | 0 | 1.85 |
| GD $\eta=4$ | **0.147 ± 0.063** | 0.953 | 0.721 ± 0.027 | 111.7 | 0/10 | 1.403 | 4.000 | 0 | 1.85 |
| GD $\eta=8$ | 0.188 ± 0.093 | 0.928 | 0.720 ± 0.025 | 111.0 | **2/10** | 4.068 | 8.000 | 0 | 1.70 |
| Curvature-aware GD | 0.194 ± 0.074 | 0.926 | 0.720 ± 0.031 | **0.0** | 0/10 | 2.072 | 0.919 | 310 | 1.89 |
| Adam lr $=0.01$ | 0.188 ± 0.087 | 0.936 | 0.706 ± 0.027 | 0.0 | 0/10 | 2.873 | — | 0 | 1.95 |

Paired differences (curvature-aware minus baseline) in final training loss:
- vs $\eta=0.1$: $-0.289$ $[-0.341,-0.236]$, better on 10/10 seeds;
- vs $\eta=1$: $+0.006$ $[-0.008,0.019]$;
- vs $\eta=4$: $+0.047$ $[0.028,0.067]$, worse on 9/10 seeds;
- vs Adam: $+0.006$ $[-0.060,0.071]$.

No test-accuracy contrast excludes zero.

H4 is **partly supported.** Curvature-aware GD was the only large-step method with zero loss increases on every seed, and fixed $\eta=8$ diverged twice. But fixed $\eta=4$ trained successfully although the sharpness exceeded $2/\eta=0.5$ at 94% of checkpoints, reaching a lower loss through 112 loss increases on average. This is the edge-of-stability regime of Cohen et al. (2021), which the local quadratic theory does not capture.

The curvature-aware step started at a median of 3.12 and shrank to 0.54 as the sharpness rose from 0.32 to 1.85 (progressive sharpening). Its monotonicity therefore costs progress.

![E4](e4_optimization.svg)

## 4. Discussion

1. Theorem 1's bound $\tfrac12$ is the single fact behind two classical results: the smoothness constant of softmax regression (attained exactly in worked example 6.3) and the score-path term of the attention Lipschitz bound.
2. The $1/\sqrt{d_k}$ scale is better explained as *norm control* of the layer Jacobian than as prevention of vanishing gradients. In E2, the unscaled layer is saturated yet has a larger and more anisotropic Jacobian.
3. Sharpness is a moving target: GD drives it toward $2/\eta$. A step rule that tracks $1/\hat\lambda$ is stable but conservative. Methods that exploit the self-stabilisation of edge-of-stability dynamics, such as larger multipliers $c_\eta\in(1,2)$ or warm-up schedules, are the natural next experiment.

## 5. Limitations

These are summarised here; see [Section 10 of the derivations](MATHEMATICAL_DERIVATIONS.md#10-research-limitations) for the full list.

- Tiny single-layer models without residuals, LayerNorm or MLP blocks.
- Synthetic data with an apparent sample-size ceiling (test accuracy ≈ 0.72 for all methods).
- Loose Lipschitz bounds (3.6–19× the exact norm).
- Under-estimating and infrequent Lanczos sharpness estimates, and a compute budget that is not matched across methods.
- Untuned hyperparameters fixed a priori, and 10 seeds without multiple-comparison correction.
- No novelty claim: every ingredient is established in the literature.

## 6. Reproduce

From this directory, with Python ≥ 3.11:

```bash
pip install -r requirements.txt
python worked_examples.py      # Section 6 numbers -> worked_examples.json
python torch_verify.py         # autograd checks   -> verification.json
python experiment.py           # E1–E4 (~2 min on one CPU thread) -> CSV, JSON, SVG
```

Run the unit tests (13 tests, about 5 s) from the repository root:

```bash
python -m unittest discover -s calculus/lecture-07-matrix-differentiation/experiment-04-attention-jacobian-curvature -v
```

The recorded run used NumPy 2.5.5, PyTorch 2.15.0 and SciPy, on one CPU thread in float64 ([run_metadata.json](run_metadata.json)). Results may differ in the last digits on other library versions or BLAS builds.

## 7. Files

| File | Purpose |
|---|---|
| [MATHEMATICAL_DERIVATIONS.md](MATHEMATICAL_DERIVATIONS.md) | Ten-section mathematical appendix with proofs and worked examples |
| [numpy_impl.py](numpy_impl.py) | Manual NumPy derivatives, Jacobians, HVPs, Lanczos |
| [torch_impl.py](torch_impl.py) | Independent PyTorch forward definitions (autograd derivatives only) |
| [torch_verify.py](torch_verify.py), [verification.json](verification.json) | NumPy-versus-autograd verification |
| [worked_examples.py](worked_examples.py), [worked_examples.json](worked_examples.json) | Numbers quoted in Section 6 of the derivations |
| [experiment.py](experiment.py) | Experiments E1–E4, figures and summaries |
| [test_experiment.py](test_experiment.py) | Unit tests (theorem checks, autograd agreement, worked values, quick run) |
| `e1_*`, `e2_*`, `e3_*`, `e4_*` | Raw and summarised results and figures |

## References

See the [derivations](MATHEMATICAL_DERIVATIONS.md#references): Pearlmutter (1994); Lanczos (1950); Vaswani et al. (2017); Kim, Papamakarios and Mnih (2021); Cohen et al. (2021); Ghorbani, Krishnan and Xiao (2019); Popoviciu (1935); Nesterov (2018).
