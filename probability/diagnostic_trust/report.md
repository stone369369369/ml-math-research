# Research report: diagnostic scheduling and directional trust regions

## Scope

Earlier experiments found that scalar spectral learning-rate caps were conservative. This study removes the global Ritz value from rate selection, uses directional quadratic predictions with actual-reduction checks, and tests an error-triggered HVP schedule. It also implements matrix-factor Shampoo-style and K-FAC-style grafted controls. The goal is an ablation of these mathematical ideas, not a claim of a new optimizer or exact replication of prior published optimizer benchmarks.

## Design

MNIST and Fashion-MNIST, official 60,000-image training and 10,000-image test sets. For every seed 91/92/93 reserve 6,000 training images; 2,000 used for validation reporting. Train on one complete shuffled pass through all remaining 54,000 images, without replacement, with batch size 256 and 211 updates including the final short batch. Four Transformer blocks, four attention heads per block, width 16, 16 image patches, 12,522 trainable parameters. Each method shares the same initialization and data order within a seed. Official test labels are never used for fitting. The experiment covers one full epoch, not training to convergence; the code supports arbitrary additional epochs.

Compare AdamW (.003), matrix Shampoo-style graft (.003), empirical token-factor K-FAC-style graft (.003), directional trust region with fixed 20-step diagnostic interval, and adaptive diagnostic intervals. Add fixed AdamW .012 and same-batch Armijo-only starting .012 as additional controls to distinguish step-size tuning from curvature benefit. Those controls are exploratory additions, not a preregistered comparison. All methods use Adam-style moments and decoupled weight decay .01; matrix grafts replace the corresponding directions but match their norms. The trust radius starts at 1 with cap 4, trial ceiling .012 and at most four attempts. At each diagnostic checkpoint count one exact directional HVP on the full minibatch plus six Lanczos products and one direct residual product on the first 32 samples. The estimated spectral maximum is logged only; it does not determine the step. Record actual/predicted reductions, relative error, rejection/fallback counts and runtime.

Each process uses one CPU thread. The reference experiment runs six groups concurrently, meaning recorded wall times are descriptive under parallel contention; they exclude final test inference, but include diagnostics, training and validation. A separate sequential timing benchmark would be needed to establish runtime superiority. All comparisons match full passes and gradient updates, not FLOPs or elapsed time. The baseline implementations are compact, norm-grafted matrix-factor variants, not fully tuned production Shampoo/K-FAC.

## Results: complete-epoch test performance

Mean across three paired seeds (42 complete-epoch runs):

| Dataset | Method | Accuracy | NLL | ECE | HVPs | Seconds |
|---|---|---:|---:|---:|---:|---:|
| MNIST | AdamW .003 | .95070 | .16330 | .02089 | 0 | 15.17 |
| MNIST | AdamW .012 | .95567 | .14404 | .00869 | 0 | 16.15 |
| MNIST | Armijo only | .95837 | .13292 | .00771 | 0 | 22.46 |
| MNIST | Shampoo graft | .93553 | .22574 | .03946 | 0 | 16.94 |
| MNIST | K-FAC graft | .92400 | .27797 | .05989 | 0 | 19.19 |
| MNIST | Fixed trust | .95613 | .13741 | .00803 | 88 | 25.40 |
| MNIST | Diagnostic trust | .95803 | .13209 | .00664 | 120 | 28.94 |
| Fashion | AdamW .003 | .83663 | .45417 | .00883 | 0 | 15.32 |
| Fashion | AdamW .012 | .83923 | .45081 | .01233 | 0 | 15.93 |
| Fashion | Armijo only | .84190 | .44066 | .00850 | 0 | 22.81 |
| Fashion | Shampoo graft | .82687 | .48690 | .02055 | 0 | 17.08 |
| Fashion | K-FAC graft | .81893 | .51087 | .03365 | 0 | 19.35 |
| Fashion | Fixed trust | .83997 | .44793 | .01218 | 88 | 25.57 |
| Fashion | Diagnostic trust | .84580 | .43698 | .00760 | 192 | 32.65 |

Diagnostic trust obtains the lowest average NLL/ECE in this experiment and the highest mean Fashion accuracy, but Armijo-only slightly exceeds its MNIST accuracy. Both are more expensive than fixed AdamW. The added high-rate control closes much of the gap from .003 AdamW, so improvements cannot be attributed solely to curvature scheduling. There is no evidence from three seeds that these small differences are statistically reliable, nor are the comparisons wall-time matched. The Shampoo/K-FAC variants underperform AdamW in this configuration; this does not establish inferior performance for their full, tuned implementations.

## Taylor prediction and spectral diagnostics

| Dataset | Schedule | Mean relative error (all steps) | Mean ratio | Mean HVPs |
|---|---|---:|---:|---:|
| MNIST | Fixed | .27961 | 1.07558 | 88 |
| MNIST | Diagnostic | .20806 | 1.02440 | 120 |
| Fashion | Fixed | .35320 | 1.12941 | 88 |
| Fashion | Diagnostic | .29897 | 1.05088 | 192 |

The error-triggered policy reduces mean model discrepancy but increases average HVP calls by 36.4% on MNIST and 118.2% on Fashion. H2 (saving HVPs at similar performance) is not supported. It instead trades more curvature evaluations for closer local prediction. Across both diagnostic schedules there is one fully rejected step, in one Fashion diagnostic run; the vast majority of trials are accepted without backtracking. This indicates that trust acceptance is not the same as a stability guarantee and cannot by itself establish a performance gain.

Pooled descriptive Pearson correlations over checkpoints (not independent observations):

| Dataset | Schedule | Checkpoints | Ritz max vs relative error | Ritz max vs actual reduction | Predicted vs actual reduction |
|---|---|---:|---:|---:|---:|
| MNIST | Fixed | 33 | .314 | .591 | .985 |
| MNIST | Diagnostic | 45 | .334 | .723 | .986 |
| Fashion | Fixed | 33 | .251 | .371 | .966 |
| Fashion | Diagnostic | 72 | .316 | .403 | .963 |

The predicted reduction correlates closely with actual reduction at fresh checkpoints. The estimated spectral maximum is only moderately associated with actual reduction and weakly associated with error; the correlations are confounded by training stage, step magnitude, seed and gradient norm. They do not demonstrate a causal effect or a calibrated predictor. Checkpoints are selected by different schedules, so the rows are not directly independent comparison groups.

![Diagnostics](diagnostics.svg)

## Verification and future work

All 36 repository tests passed, including five new tests for exact quadratic reduction, trust acceptance and rollback, damped inverse-root operations, finite norm-grafted preconditioned updates and interval bounds. The source exposes arbitrary epoch count; the reference results cover one full epoch, not convergence. The next design should impose a hard HVP **budget across the epoch**, use error per marginal HVP as a scheduling criterion, compare independent acceptance batches and line-search-only at matched elapsed time, perform multiple full epochs, tune optimizer-specific damping/rates on validation data, and use faithful production optimizer implementations. More seeds and confidence intervals are needed before interpreting the observed small predictive improvements as a research finding that generalizes.

## Background reading

- Gupta, Koren & Singer, [Shampoo: Preconditioned Stochastic Tensor Optimization](https://proceedings.mlr.press/v80/gupta18a.html), ICML 2018. We implement the matrix-factor inverse-fourth-root construction with norm grafting.
- Martens & Grosse, [Optimizing Neural Networks with Kronecker-factored Approximate Curvature](https://proceedings.mlr.press/v37/martens15.html), ICML 2015. We implement a simplified empirical token-factor approximation rather than the full Fisher-based method.
- Nocedal & Wright, *Numerical Optimization*, 2nd ed., 2006, trust-region methods.
- Ghorbani et al., [An Investigation into Neural Net Optimization via Hessian Eigenvalue Density](https://proceedings.mlr.press/v97/ghorbani19b.html), ICML 2019.
