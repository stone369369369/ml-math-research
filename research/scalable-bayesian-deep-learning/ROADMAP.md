# Long-term doctoral research roadmap — 长期研究方向

## Proposed unifying research agenda

**Scalable and Uncertainty-Aware Bayesian Deep Learning through Adaptive Gradient Estimation, Variational Inference, and Budget-Efficient Posterior Prediction**

The purpose is to investigate how posterior expressivity, optimization variance, and inference cost interact. The three components constitute a coherent program rather than three disconnected applications.

### Workstream A — Structured variational posterior (months 1–4)

- Derive and verify affine coupling, neural spline or alternative flow transforms, entropy gradients and numerical Jacobian tests.
- Compare diagonal mean-field, full-rank Gaussian (small dimension only), affine-flow VI and reference HMC/quadrature on synthetic Gaussian, nonlinear, and multimodal posteriors.
- Vary dimension, curvature anisotropy, posterior dependence, number of flow layers and base family.
- Metrics: estimated reverse and forward KL where reference is available, posterior mean/covariance error, credible interval coverage, convergence, memory and wall time.
- Deliverable: controlled benchmark and ablation report. Existing pilot is the first reference case.

### Workstream B — Adaptive gradient estimation (months 4–8)

- Compare ordinary pathwise, score function (when applicable), fixed control variates, independent-pilot fitted controls, and justified variance-reduced estimators such as sticking-the-landing.
- Evaluate pilot size, coefficient shrinkage, parameter-dependent controls and lagged estimates with conditioning arguments.
- Report per-step gradient covariance trace, bias checks against exact gradients where available, variance per unit time, convergence versus sample count and wall clock, failures and multiple seeds.
- Extend to a jointly trained MNIST VAE; use held-out ELBO and clearly described importance-weighted estimates, reconstruction, latent fidelity and gradient statistics.
- Proposed deliverable: a study of when adaptation is beneficial and when its overhead dominates. No claim of general unbiasedness unless estimator assumptions are verified.

### Workstream C — Budget-efficient posterior prediction (months 8–12)

- Compare fixed sample count, shared posterior draws, independent two-stage variance allocation, cost-aware allocation, and valid sequential methods.
- Evaluate probability error relative to a high-budget reference, predictive NLL, Brier, ECE with explicit binning, empirical interval coverage, latency p50/p95, peak memory, FLOPs or token-level work.
- Study in-distribution versus distribution-shift uncertainty, rare events, low pilot signal, and varying inference budgets.
- Distinguish aleatoric uncertainty, epistemic uncertainty under the specified posterior and Monte Carlo uncertainty.
- Proposed deliverable: accuracy–cost Pareto frontier and statistically sound comparison under matched budgets.

### Workstream D — Bayesian Transformer extension (months 12–24)

Start with a small pretrained vision or text Transformer and probabilistic last layer; expand only if evidence justifies it.

1. Keep backbone frozen. Compare deterministic softmax, temperature scaling, MC dropout, diagonal Gaussian VI, structured low-rank Gaussian VI and coupling-flow VI for head/adapters. Include Laplace approximation from the earlier portfolio as a separately defined baseline.
2. Train variational posterior on a small parameter subspace, with explicit prior and likelihood, exact KL when available. Derive log determinant for each transformation and use Hessian-vector products or low-rank approximations only where appropriate.
3. Test controlled distributions/image tasks (e.g. MNIST/Fashion-MNIST then CIFAR-10, if available) or a small text classification benchmark with separately held-out calibration and test splits.
4. Compare independently allocated queries against vectorized, shared-draw inference. Measure inference latency, memory, predictive log likelihood and calibration, and budget-aware Pareto comparisons.
5. Ablate rank, number of flow layers, estimator, control/pilot size, budget, prior scale and calibration method. Use predeclared seeds, error bars, paired comparisons, hardware and software manifests.
6. Publish negative findings and full configuration/results. Do not treat a synthetic success as proof of a scalable Transformer method.

For a Gaussian-plus-flow posterior over adapter weights of dimension r, coupling log-determinant cost is O(r) after computing scale/shift functions; full parameter covariance, gradients through the backbone, activation memory, and sampling forward passes have additional costs. The system must demonstrate measured savings rather than infer them from determinant complexity alone.

## Milestones and evidence

| Milestone | Acceptance evidence |
|---|---|
| Pilot (completed in this directory) | Six proofs, four mathematical examples, NumPy/PyTorch checks, four executed controlled experiments and negative result |
| Broader posterior benchmark | Reference accuracy, multiple targets/dimensions, documented failure modes |
| Variance-adaptive optimization | Matched total work, statistical intervals, multiple gradient estimators, real VAE |
| Predictive resource allocation | Multiple utility metrics, shared-draw baseline and actual latency |
| Transformer extension | Real held-out data, calibration, robustness, compute comparison, reproducible code |
| Thesis-style synthesis | Related-work comparison, tested hypotheses, mathematical assumptions, limitations, English manuscript |

The term “scalable” is a research objective, not an established property of this pilot. A PhD application can cite this as an ongoing research portfolio only with honest disclosure of the applicant's actual work and verified results.
