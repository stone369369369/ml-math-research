# Adaptive Matrix-Free Bayesian Inference for Transformers via Joint Predictive Covariance Diagnostics

**Research manuscript draft — reproducible CPU pilot**

## Abstract

Linearized Laplace inference provides an accessible route to Bayesian uncertainty for trained neural networks, but posterior precision and predictive covariance can be expensive to approximate. We investigate a joint contrast-logit covariance stopping rule for incremental Krylov approximation of the generalized Gauss-Newton (GGN) matrix in small vision Transformers. A preliminary fixed 32-step budget fails to reach the validation tolerance on MNIST and Fashion-MNIST. Increasing the maximum budget to 96 permits actual stopping at 64 steps on six dataset/seed configurations across MNIST, Fashion-MNIST and CIFAR-10. Repeated conjugate-gradient (CG) diagnostic solves, however, dominate computational cost. We therefore compare a shared output-space diagnostic constructed from Jacobian-vector and vector-Jacobian products on a small curvature sketch. It preserves the same stopping ranks and covariance fidelity while reducing diagnostic-inclusive CPU build time from approximately 9.3–13.1 seconds to 0.86–0.92 seconds. A matched-rank ablation shows that the calibrated scalar covariance tail contributes little beyond a prior-only tail at the selected ranks. Moreover, the Gaussian reference has worse test negative log likelihood than the trained point predictor in this pilot. These results indicate that diagnostic cost and reference fidelity should be evaluated independently of predictive performance. The study does not establish full-data or large-Transformer scalability.

## 1. Introduction

For a network with parameters theta and a proper Gaussian prior, a local Gaussian approximation around the trained point has precision given by posterior curvature. Replacing exact nonlinear Hessian with GGN gives a positive semidefinite likelihood approximation. Storing and inverting this matrix is expensive, and using fixed-rank subspaces may either underrepresent uncertainty or waste resources. Prior work in this portfolio showed scalar variance checks can fail to control joint class covariance. We study three falsifiable hypotheses: H1, independent joint covariance diagnostics permit earlier Krylov stopping than a conservative maximum budget; H2, amortizing shared diagnostic solves in the output space of a small curvature sketch reduces cost without changing selections; H3, fitting a scalar omitted covariance tail improves fidelity relative to a matched-rank fixed prior tail. We report negative as well as positive outcomes.

## 2. Related work and positioning

Ritter et al. [1] use a Kronecker approximation for scalable Laplace inference. Daxberger et al. [2,3] develop subnetwork inference and systematically evaluate Laplace variants. Deng et al. [4] develop ELLA using Nyström NTK features, including vision Transformers. Faller and Martin [5] give a predictive-covariance optimal subspace and a scalable approximation. The present implementation compares the core ELLA reduced posterior equations and the predictive-subspace oracle of Faller-Martin under a common small curvature sketch. It neither replicates their published experiment suites nor claims to exceed either full method. The candidate contribution is a joint diagnostic-driven stopping and shared diagnostic cost study, not invention of GGN, Lanczos, Laplace, NTK or Woodbury. A targeted literature comparison does not certify priority; broader searches and exact matched-budget replications are necessary.

## 3. Method

Let $p_i=\mathrm{softmax}(f_\theta(x_i))$, $J_i$ its logit Jacobian and $S_i=\mathrm{diag}(p_i)-p_ip_i^T$. For a curvature subset of m training samples from n total, use sketched posterior precision $H=\alpha I+(n/m)\sum_i J_i^TS_iJ_i$. Using forward and reverse automatic differentiation, a likelihood GGN product requires one JVP followed by the action of S and one VJP. The exact nonlinear Hessian includes an additional logit second-derivative term; it is checked mathematically but not used for the posterior. Full-parameter here refers to the selected tiny architecture, not a full-data curvature computation.

Define A from stacked $\sqrt{n/m}S_i^{1/2}J_i$. The reference covariance is $C=(\alpha I+A^TA)^{-1}$. To avoid a dense parameter Hessian, exact reference solves use Woodbury in the small output space. Remove softmax common-logit shifts with an orthonormal 10-by-9 contrast basis. For each input Q denotes the contrast Jacobian, and its reference predictive covariance is $K=QCQ^T$.

Incremental Krylov expansion stores V and GV, computes Ritz vectors at checkpoints, and fits a compact covariance $C_{t,c}=U_t(\alpha I+\Lambda_t)^{-1}U_t^T+c(I-U_tU_t^T)$. Fit c against relative squared joint covariance discrepancy on calibration images; evaluate a separate selection set at steps 4,8,16,32,64,96. Stop when the mean relative Frobenius discrepancy is <=0.10. Otherwise retain the final basis and flag failure. Unlike post-hoc rank selection after a full eigensolve, this policy stops the actual Krylov loop. Details and clipping assumptions are in [derivations.md](derivations.md).

**Shared dual diagnostics.** Instead of solving $H x=q$ independently for every calibration and validation contrast row, build $M=I+AA^T/\alpha$ using repeated output-space products $A(A^Te_j)$ computed by JVP/VJP. Factor M once, then compute each query covariance as

$$K=QQ^T/\alpha-(AQ^T)^TM^{-1}(AQ^T)/\alpha^2.$$

For s scalar sketch outputs and q query rows, this construction uses s VJPs and s+q JVPs plus a dense output-space factorization. The pilot uses s=120 and q=36, so the diagnostic uses 120 VJPs and 156 JVPs. This avoids forming A or a parameter-space Hessian within the diagnostic, although small query Jacobians are explicit. The matrix factorization and workspace scale as $O(s^3)$ and $O(s^2)$ respectively, limiting the method at larger full-data output sizes. It is an amortization technique conditional on the sketch regime.

**Comparators.** Use diagonal precision, fixed 96-step calibrated covariance, fixed prior tail, ELLA with random scalar Jacobian row anchors and reduced precision, and Faller-Martin's predictive-subspace oracle using disjoint validation features. The latter two are rank-restricted; the calibrated covariance is full-rank with compact representation, so equal stored rank does not mean equal posterior rank. We also evaluate prior tail at exactly the adaptive-selected rank.

## 4. Experimental protocol

MNIST, Fashion-MNIST and CIFAR-10 official torchvision splits are used independently. Resize to 16x16; use one Transformer block, two attention heads, 12 hidden dimensions and 4x4 patches. Models have 1,834 trainable parameters for grayscale and 2,218 for RGB. Train each with explicit L2 prior penalty (alpha=20) for 15 epochs on 1,200 samples, seed 0 or 1. The trained point is approximate MAP; no convergence guarantee is claimed. Use 12 training observations for curvature, rescaled by 100. Hold out two calibration and two stopping images from the unused training split, plus twelve distinct images for Faller-Martin oracle. Sample 256 official held-out test examples per seed. Baselines share the trained model, sketch, alpha, test examples and antithetic 256 logit samples. No test labels choose rank or prior. CPU single-threaded PyTorch 2.5.1, torchvision 0.20.1. An exploratory 32-step pilot used 64 test examples and fewer validation examples; its prediction scores are not compared directly.

Metrics are mean per-image relative Frobenius covariance error against the exact *sketched* Gaussian reference, mean prediction probability error, accuracy, mean NLL, multiclass Brier, ECE, build time, operator products and compact storage bytes. Report two-seed descriptive means; the seeds' samples can overlap, so no independent-sample confidence or significance claim is made. Four unit tests check exact HVP finite difference, GGN, covariance solve and dual diagnostic, Krylov early stopping, and literature-linked factor formulas.

## 5. Results

### 5.1 Failure of fixed low budget and actual stopping

The preliminary 32-step policy was unable to meet 10% joint validation tolerance on either MNIST (20.57%) or Fashion-MNIST (47.62%) for seed 0. With maximum budget 96, all six configurations first meet the tolerance at checkpoint 64 (33.3% fewer Krylov products than the 96-step fixed policy). This is a genuine reduction in expansion work, not necessarily end-to-end wall time. At rank 64 the held-out covariance means are 3.17%, 6.90% and 6.51%; at 96 they are 0.039%, 0.099% and 0.131%, respectively. Thus adaptive stopping sacrifices fidelity within the observed target range.

| Dataset | Diagonal | ELLA core k=64 | Faller oracle k=64 | Adaptive k=64 | Fixed k=96 |
|---|---:|---:|---:|---:|---:|
| MNIST | 61.68% | 85.86% | 44.31% | 3.17% | 0.039% |
| Fashion-MNIST | 52.66% | 83.24% | 44.11% | 6.90% | 0.099% |
| CIFAR-10 | 118.92% | 80.53% | 45.91% | 6.51% | 0.131% |

The comparison is specific to this tiny architecture, small sketch, anchor sampling and prior. These results do not establish superiority to ELLA or Faller-Martin on their published benchmarks. The diagonal, ELLA and oracle approximations answer different structural questions, and the reference itself is only sketched linearized GGN.

### 5.2 Diagnostic overhead and shared dual ablation

| Dataset | CG adaptive build | Dual adaptive build | Ratio CG/dual | CG AD passes | Dual AD passes |
|---|---:|---:|---:|---:|---:|
| MNIST | 12.14 s | 0.92 s | 13.2x | 6093 | 404 |
| Fashion-MNIST | 13.07 s | 0.91 s | 14.4x | 6766 | 404 |
| CIFAR-10 | 9.33 s | 0.86 s | 10.8x | 4666 | 404 |

Count an AD pass as one JVP or one VJP; each GGN product has two passes. Dual policy uses 156 JVPs and 120 VJPs for diagnostics plus 128 passes for 64 Krylov products. The comparison excludes common training, explicit benchmark/query Jacobian construction and predictive sampling; it is not an end-to-end training speedup. The dual diagnostic matches the independent explicit-A reference to numerical precision and selects the same stopping rank and test covariance. A fixed 96-step uncalibrated prior-tail method costs about 0.49–0.55 seconds and has even lower covariance error for this sketch. Therefore dual improves the expensive CG-adaptive policy but does not beat that fixed no-diagnostic baseline on measured time or fidelity. Its benefit is providing an independently validated stopping decision for a roughly one-third smaller retained basis.

### 5.3 Matched-rank calibration ablation

At selected rank 64 the scalar fitted tail is almost exactly prior variance 0.05. Prior-only covariance error is 3.1729%, 6.9020%, 6.5107% (MNIST, Fashion-MNIST, CIFAR-10), compared with calibrated 3.1721%, 6.9010%, 6.5104%. H3 is not substantively supported here. The improvement in H1/H2 arises from diagnostic selection and shared solve, not from a new calibrated tail that demonstrably improves covariance at this rank. A possible explanation is that the small sketch's high-curvature directions are mostly captured and omitted variance approaches prior variance. This should be tested across larger curvature sketches and priors.

### 5.4 Predictive risk and resource accounting

| Dataset | MAP NLL | Dual reference NLL | Adaptive NLL | MAP accuracy |
|---|---:|---:|---:|---:|
| MNIST | 1.6081 | 1.7079 | 1.7097 | 44.34% |
| Fashion-MNIST | 1.0743 | 1.2711 | 1.2810 | 60.74% |
| CIFAR-10 | 2.0187 | 2.0322 | 2.0327 | 25.39% |

These weak tiny-model accuracies emphasize that this is a machinery and uncertainty-fidelity pilot, not a competitive classifier result. Approximation fidelity improves without giving improved NLL over MAP. Compact covariance storage is 939,528 bytes for grayscale rank 64 versus 1,409,288 bytes at rank 96; for RGB 1,136,136 versus 1,704,200 bytes. A hypothetical dense 1,834-square float64 covariance would store 26,908,448 bytes (not actually allocated for the main experiment). The dual kernel is 120x120, 115,200 bytes for one float64 matrix; factorization and other workspace add memory. These are representation sizes, not measured peak RAM or VRAM. No CUDA GPU was available; the CUDA field is blank. The implementation exposes a synchronized CUDA Krylov-loop peak counter for future hardware runs.

## 6. Limitations and future work

The major limitation is the tiny 12-observation curvature sketch, which caps rank and favors output-space factorization. The exact reference is valid only for the sketch, not full training GGN. The selected tiny ViT has low classification accuracy, small training subset, two seeds and small independent test subsets. Calibration and selection each use only two images; validation success cannot guarantee arbitrary held-out fidelity. The fixed prior and approximate MAP center were not tuned to improve predictive calibration. Dense output-space diagnostics become impractical as s grows. The implementation explicitly constructs small query Jacobians and benchmark A, so it is not end-to-end matrix free. GPU memory and real large-model speedups were not measured. ELLA and Faller-Martin comparisons implement selected core equations, not complete published reproduction. Future work should increase curvature samples with minibatch operators and block/matrix-free kernel solvers, validate against full-data GGN at tractable model sizes, implement genuine JVP/VJP query contractions, compare independent fixed/adaptive budgets including point predictor and optimized ELLA, use larger/deeper ViTs, validation-only prior tuning, real distribution shifts, >5 seeds and isolated CPU/GPU memory profiling. A systematic literature search on shared inverse queries, Krylov stopping, covariance trace estimation and output-space Bayesian inference is needed before novelty claims.

## 7. Conclusion

The pilot supports H1 (actual early stopping) and H2 (shared dual diagnostics reduce measured CG overhead in a small sketch), but does not support a substantial benefit of scalar tail calibration at selected rank or improved predictive NLL. The negative results narrow the candidate research contribution to diagnostic amortization and stopping policies, and motivate full-data validation rather than premature claims of scalability. Reproducible code, raw seed results and tests accompany this draft.

## References

1. Ritter, H., Botev, A., and Barber, D. (2018). [A Scalable Laplace Approximation for Neural Networks.](https://openreview.net/pdf?id=Skdvd2xAZ) ICLR.
2. Daxberger, E., et al. (2021). [Bayesian Deep Learning via Subnetwork Inference.](https://proceedings.mlr.press/v139/daxberger21a.html) ICML.
3. Daxberger, E., et al. (2021). [Laplace Redux: Effortless Bayesian Deep Learning.](https://arxiv.org/abs/2106.14806) NeurIPS.
4. Deng, Z., Zhou, F., and Zhu, J. (2022). [Accelerated Linearized Laplace Approximation for Bayesian Deep Learning.](https://proceedings.neurips.cc/paper_files/paper/2022/hash/12143893d9d37c3569dda800b95cabd9-Abstract-Conference.html) NeurIPS. Algorithms 1–2 provide the core ELLA equations used here.
5. Faller, J., and Martin, J. (2026). [Low Rank Based Subspace Inference for the Laplace Approximation of Bayesian Neural Networks.](https://proceedings.mlr.press/v300/faller26a.html) AISTATS. [Theorem 1](https://arxiv.org/html/2502.02345v2) provides the validation-set oracle construction.
6. PyTorch. [Function transforms (JVP, VJP, Jacobian).](https://docs.pytorch.org/docs/stable/func.api.html) API reference.
