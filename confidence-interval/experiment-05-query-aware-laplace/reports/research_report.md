# Query-Aware Adaptive Low-Rank Laplace Approximation for Transformers

## Abstract

This study investigates whether a scalar posterior covariance correction fitted to validation-query variances improves low-rank Laplace inference for frozen Transformer classification heads. Five synthetic-sequence encoders were trained, and a 33-dimensional Bayesian logistic head was fitted for each seed. Matrix-free Lanczos and Hutchinson estimates provide spectral and trace baselines; conjugate gradient (CG) supplies validation reference variances. At rank 4, the query-aware method reduces mean absolute relative latent variance error from 390.7743% to 18.4029% on in-distribution tests and from 291.7979% to 13.4105% on shifted tests. Adaptive ranks yield reported mean errors of 3.2353% and 4.6865%, respectively. Reference solves impose substantial setup cost. The results support query-specific covariance approximation as a research direction, but do not establish a general scalability, calibration, or novelty claim.

**Keywords:** Laplace approximation; predictive variance; Transformer; Krylov subspace; Lanczos; stochastic trace estimation; query-aware low-rank approximation.

## 1. Introduction

Experiment 04 investigated the variance inflation that arises when omitted spectral directions retain only their prior precision. This study addresses that approximation error without requiring a dense covariance during the proposed inference path. Goal-oriented covariance approximation predates this experiment; the present contribution is a controlled pilot of a scalar tail regression for conditional neural Laplace inference.

### 1.1 Research questions

- RQ1: Does validation-query tail regression improve predictive variance fidelity at fixed retained rank?
- RQ2: Does a trace-average curvature correction consistently improve the prior-only tail?
- RQ3: Can validation-based rank selection achieve a useful error–rank tradeoff on disjoint test queries?
- RQ4: What computational overhead is introduced by reference CG solves?

### 1.2 Hypotheses

H1 predicts lower mean test error for query-tail than prior-tail at matched rank. H2 predicts that trace-tail may be inadequate when omitted spectral directions have heterogeneous predictive importance. H3 predicts that validation-based rank selection can achieve low average test error, without guaranteeing error below the tolerance on every seed or distribution. These are retrospective organizing hypotheses, not a preregistered protocol.

## 2. Mathematical foundations

Let X denote the frozen feature matrix including an intercept. The binary logistic likelihood and isotropic Gaussian prior give the posterior precision at MAP:

```math
H=G+\alpha I,\qquad
G=X^T\operatorname{diag}(p_i(1-p_i))X,\quad \alpha=1.

```

The matrix-free likelihood-curvature product is

```math
Gv=X^T\left[w\odot(Xv)\right].

```

Let U_k and Lambda_k be the leading Ritz directions and corresponding nonnegative curvature estimates. Define

```math
P_k=U_kU_k^T,\qquad
\Sigma_k(c)=U_k(\Lambda_k+\alpha I)^{-1}U_k^T+c(I-P_k).

```

For exact leading eigendirections, the prior-only complement has excess covariance

```math
\Sigma_k(1/\alpha)-H^{-1}
=\sum_{j=k+1}^d\frac{\lambda_j}{\alpha(\alpha+\lambda_j)}u_ju_j^T\succeq0.

```

This guarantee assumes an exact invariant subspace; approximate Ritz directions require care.

For validation query gradient g_i, define leading contribution, complement energy and CG reference:

```math
a_i=\sum_{j=1}^k\frac{(u_j^Tg_i)^2}{\alpha+\lambda_j},
\quad b_i=\|(I-P_k)g_i\|^2,\quad r_i=g_i^TH^{-1}g_i.

```

Minimizing absolute squared variance errors gives

```math
\begin{aligned}
J(c)&=\sum_i(a_i+cb_i-r_i)^2,\\
J'(c)&=2\sum_i b_i(a_i+cb_i-r_i),\\
c_{\mathrm{LS}}&=\frac{\sum_i b_i(r_i-a_i)}{\sum_i b_i^2}.
\end{aligned}

```

Clip c to [1e-10,1] for the unit prior and set tau=1/c-1. The tail is unidentifiable when all b_i vanish; the implementation floors the denominator. A single scalar is fitted per rank and seed. See [ten-perspective mathematical derivations](../theory/detailed_derivation.md) for complete proofs, numerical examples and code correspondence.

## 3. Methodology

### 3.1 Data generation and architecture

Generate four-token sequences, each token having two Gaussian features. With zero-based indexing matching the code, the true logit is

```math
z=1.5x_{0,0}x_{1,1}+x_{2,0}-0.7x_{3,1},
\qquad y\sim\operatorname{Bernoulli}(\sigma(z)).

```

The shifted test distribution adds 1.5 to every input coordinate before labels are generated under the same conditional mechanism. The encoder consists of a linear projection, fixed random positional vectors, one 32-dimensional Transformer encoder layer (four attention heads, feedforward dimension 64, no dropout), and mean pooling. Train using 60 full-batch Adam steps at learning rate 0.01, freeze the representation, then fit a separate logistic MAP head by BFGS with an intercept.

| Experimental variable | Setting |
|---|---|
| Seeds | 7, 17, 27, 37, 47 |
| Encoder training samples | 400 per seed |
| Head-fitting samples | 300 per seed |
| Validation queries | 40 per seed |
| ID test queries | 500 per seed |
| Shifted test queries | 500 per seed |
| Bayesian parameter dimension | 33 |
| Lanczos steps | 24 maximum |
| Hutchinson probes | 32 |
| Candidate ranks | 2, 4, 8, 12, 16 |
| CG relative residual tolerance | 1e-10 |
| CG maximum iterations | 200 |
| Rank selection tolerance | 5% validation mean relative error |

### 3.2 Baselines and ablation design

| Method | Tail or covariance rule |
|---|---|
| Diagonal | Inverse diagonal of posterior precision |
| PriorTail | Complement covariance 1/alpha |
| TraceTail | Complement covariance 1/(alpha+estimated mean omitted curvature) |
| QueryTail | Complement covariance fitted to CG validation references |
| Full | Dense Laplace inverse, used only as oracle |

All fixed-rank methods share the same retained Ritz basis within a seed and rank. The code computes 24-step Lanczos once, rather than stopping Lanczos at the selected rank. The Hutchinson trace uses separate random probes. The validation CG solves are checked against the dense inverse at relative tolerance 1e-7. Dense inversion is for evaluation only.

### 3.3 Rank selection and leakage control

Select the smallest candidate rank whose validation mean absolute relative error is at most 0.05; otherwise choose the candidate with minimum validation error. Tail fitting and rank selection use the same 40 queries, so validation error can be optimistic. ID and shifted test queries are separate. The rank choice is not adjusted using test errors.

## 4. Evaluation metrics and statistical protocol

For a test set of size N, the primary metric is

```math
E=\frac1N\sum_{i=1}^N\frac{|\widehat r_i-r_i|}{r_i}.

```

Compute this metric for each seed and then report the arithmetic mean and sample standard deviation across five seeds:

```math
\bar E=\frac15\sum_{s=1}^5 E_s,\qquad
s_E=\sqrt{\frac1{4}\sum_{s=1}^5(E_s-\bar E)^2}.

```

The archived summary provides rounded seed means and SDs. SD describes between-seed variation, not a confidence interval. Paired inferential tests cannot be reconstructed from these aggregate statistics alone. The 160 expected seed-level rows correspond to five seeds, two test splits and sixteen configurations per split (three methods at five ranks plus diagonal). The dense reference is not counted as an additional configuration. The primary metric concerns latent variance, not classification accuracy, NLL, probability calibration or exact posterior fidelity.

## 5. Experimental results

### 5.1 Fixed-rank comparisons

All values below are percentages of the reference variance, converted from the archived fractional means.

| Rank | Prior ID | Trace ID | Query ID | Prior Shift | Trace Shift | Query Shift |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1686.3467 | 946.3015 | 39.5520 | 2780.1038 | 2000.8868 | 69.2747 |
| 4 | 390.7743 | 335.0143 | 18.4029 | 291.7979 | 260.3072 | 13.4105 |
| 8 | 73.2355 | 72.5639 | 7.6832 | 44.9824 | 46.8858 | 6.8140 |
| 12 | 13.8374 | 15.7910 | 2.4367 | 13.7334 | 16.5803 | 3.2033 |
| 16 | 2.8022 | 3.8771 | 0.4488 | 2.9886 | 5.1071 | 0.4997 |

Diagonal baseline: ID 183.5422%; shifted 213.0572%. Relative errors above 100% are mathematically possible because the denominator is the positive reference variance.

### 5.2 Seed variability

| Rank | Query ID mean (%) | ID SD (percentage points) | Query Shift mean (%) | Shift SD (percentage points) |
|---:|---:|---:|---:|---:|
| 2 | 39.5520 | 8.1596 | 69.2747 | 95.4907 |
| 4 | 18.4029 | 4.3463 | 13.4105 | 6.5814 |
| 8 | 7.6832 | 2.4353 | 6.8140 | 2.0113 |
| 12 | 2.4367 | 1.6303 | 3.2033 | 3.0137 |
| 16 | 0.4488 | 0.2901 | 0.4997 | 0.2427 |

At rank 4, the relative reduction of the aggregated ID mean compared with prior-tail is

```math
\frac{3.907743-0.184029}{3.907743}\times100\%
\approx95.29\%.

```

This is an error reduction, not an accuracy improvement or a per-seed statistical effect estimate.

### 5.3 Adaptive rank and distribution shift

The previously archived narrative reports selected ranks 12, 12, 12, 12 and 8, and adaptive mean errors of 3.2353% (ID) and 4.6865% (shift). Two shifted seeds exceeded 5%. These adaptive statistics are retained from that report; the fixed-rank summary alone cannot independently reconstruct them. The complete seed-level CSV can be regenerated with run.py. Validation tolerance is not a test-set guarantee.

### 5.4 Computational cost

Lanczos uses up to 24 curvature products, trace estimation uses 32, and validation CG uses 1078–1381 per seed according to the archived report. Selection of a smaller retained rank does not reduce the already completed 24-step Lanczos construction. For a deployed approximation, prediction uses projections of cost O(dk) per query and O(dk) storage; setup, training and dense-oracle evaluation costs must be accounted for separately. No end-to-end runtime or break-even superiority is established.

## 6. Discussion

H1 is descriptively supported at every reported fixed rank on both test splits. H2 is supported by the observation that trace-tail can worsen the prior-tail baseline, notably at rank 16. This is consistent with noisy trace subtraction and the distinction between mean curvature and mean inverse curvature, but the present experiment does not isolate their causal contributions. H3 receives limited support from the reported adaptive mean errors, with failures of the 5% target under shift. RQ4 reveals the substantial reference-solve overhead that motivates Experiment 06.

The scalar tail is effectively a validation-query-weighted average of omitted posterior variances under exact eigenvectors. This explains its potential benefit and its dependence on the validation query distribution. It cannot represent heterogeneous omitted directions exactly. Smaller covariance error relative to Laplace does not establish better Bayesian calibration.

## 7. Limitations and threats to validity

Only five seeds, synthetic sequences and a 33-dimensional frozen head are studied. Tail fitting and rank selection share validation data. The full covariance is a local Gaussian reference, not exact posterior truth. No MNIST/Fashion-MNIST experiment, full-network posterior inference, predictive calibration, GPU memory benchmark, wall-clock timing or cost-matched direct-CG comparison is reported. The fixed-rank aggregate data do not support independent paired significance tests. Novelty requires comparison with existing goal-oriented covariance approximation methods.

## 8. Reproducibility

Run the existing source using Python, NumPy, SciPy and PyTorch. It produces 160 seed-level records. The archived fixed-rank summary was preserved and its values transcribed into the tables above; this documentation revision does not rerun the Transformer benchmark. The new NumPy and PyTorch educational examples in the mathematics chapter are supplied but have not been executed in this revision.

- [Source code](../run.py)
- [Archived aggregate results](../results_summary.csv)
- [Mathematical derivations](../theory/detailed_derivation.md)

## 9. Conclusion

Query-aware scalar complement regression is promising for reducing latent variance approximation error at a fixed spectral rank in this controlled conditional Transformer setting. Its extra reference-solve cost and sensitivity to query distributions motivate certificate-aware CG/PCG and fair computational budget comparisons. The next stage should use disjoint fitting and rank-selection data, stronger cost-matched baselines, larger neural curvature operators, and explicit predictive calibration metrics.

## References

- Spantini et al. (2015). Optimal Low-rank Approximations of Bayesian Linear Inverse Problems. https://doi.org/10.1137/140977308
- Spantini et al. (2017). Goal-Oriented Optimal Approximations of Bayesian Linear Inverse Problems. https://doi.org/10.1137/16M1082123
- Daxberger et al. (2021). Bayesian Deep Learning via Subnetwork Inference. https://proceedings.mlr.press/v139/daxberger21a.html
- Hutchinson (1989). A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines.

This manuscript is a revised research pilot, not a peer-reviewed publication.
