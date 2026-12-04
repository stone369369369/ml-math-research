# Phase II: End-to-End Transformer Generalization, Head Ablation and Full-Network Curvature

## Abstract
This continuation replaces the frozen encoder of Phase I with a fully trainable 2,321-parameter Transformer. Ninety CPU training runs (30 paired seeds, three treatments) compare no regularization, isotropic coupled L2, and periodically refreshed diagonal Gauss–Newton-dependent regularization. The adaptive method reduces mean noiseless test MSE relative to no regularization, but does not outperform L2. Redundancy-based masking does not improve on the uniform single-head masking baseline. Full-network Hessian-vector products are verified by finite differences. This is exploratory synthetic regression research, not a novelty or publication claim.

## 1. Research questions and protocol
Q1: does adaptive regularization reduce prediction variance and MSE relative to matched L2?
Q2: does head-output similarity identify removable heads better than a uniform head choice?
Q3: how do full-network Hessian and per-example gradient covariance diagnostics differ across treatments?
Data: six tokens, four independent standard Gaussian coordinates; target f(x) = mean(x_1) + 0.4 mean(sin(x_2)) + 0.3 mean(x_3 x_4). Training and validation labels add independent Gaussian noise SD 0.2. Each seed 0–29 generates 48 training and 128 validation samples (validation RNG seed +1000); all models share 512 noiseless test targets (seed 9000). Initialization seed +700 is matched across methods. The Transformer uses dimension 16, four heads of dimension four, residual connections, two layer norms, a 32-wide GELU feedforward layer, mean pooling and linear readout. It is permutation invariant (no position embeddings); all 2,321 parameters are trainable. Full-batch Adam, learning rate .005, 60 updates, float64, one CPU thread. Both regularized methods use fixed lambda=.003; no validation hyperparameter search or early stopping. Adaptive weights are refreshed at steps 0 and 30, and detached. The fixed step budget does not match wall-clock compute because adaptive weighting needs extra Jacobian evaluations. No tuning on test data. The common test set makes inference conditional on that test design.

## 2. Detailed mathematical derivation

### 2.1 End-to-end loss, gradient, exact Hessian and Gauss–Newton
Let theta denote the vector of all model parameters, f_i=f_theta(x_i), e_i=f_i-y_i and j_i=grad_theta f_i (column vector). Define
$$L(\theta)=\frac1{2n}\sum_{i=1}^n e_i^2.$$
The chain rule gives grad e_i=j_i and grad(e_i²/2)=e_i j_i. Differentiating the gradient by the product rule,
$$g=\frac1n\sum_i e_i j_i,\qquad H=\frac1n\sum_i[j_i j_i^T+e_i\nabla^2 f_i].$$
Define J with rows j_i^T, and G=J^TJ/n. For any vector v, v^TGv=||Jv||²/n >=0. Thus G is PSD while H need not be. The residual curvature term can cause negative eigenvalues even near a trained checkpoint. The diagonal d_j=G_jj=(1/n)sum_i (partial f_i/partial theta_j)^2 is computed from batched reverse-mode derivatives. This is not the empirical Fisher diagonal (which includes residual squares).

### 2.2 Adaptive penalty
At refresh step t, compute
$$\delta=\max(P^{-1}\sum_j d_j,10^{-8}),\quad a_j=(d_j+\delta)^{-1},\quad b_j=\operatorname{clip}(a_j/\bar a,0.1,10),\quad w_j=b_j/\bar b.$$
Freeze w until next refresh. Mean w is one, so trace of penalty Hessian equals lambda P, matching isotropic L2. Clipping occurs before final renormalization; final weights need not obey the original clipping bounds exactly.
$$L_t(\theta)=L(\theta)+\frac{\lambda}{2}\sum_j w_j\theta_j^2.$$
With w detached, partial derivative j is g_j+lambda w_j theta_j and local Hessian is H+lambda diag(w). The optimizer uses these gradients in Adam, not AdamW and not a Newton step. Because the weights change with time, there is no claim of optimizing one fixed differentiable global objective. The method is coordinate dependent and is a diagonal approximation, unlike Phase I's eigenvector-aligned spectral penalty. It is a heuristic, not an oracle optimal penalty.

### 2.3 Bias and variance across repeated training
For a fixed test target f*, with predictions p_s across K seeds, let m=K^{-1}sum p_s. Expand (p_s-f*)=(p_s-m)+(m-f*) and average; the cross term is zero because sum(p_s-m)=0. Thus
$$\frac1K\sum_s(p_s-f^*)^2=(m-f^*)^2+\frac1K\sum_s(p_s-m)^2.$$
Average over the common test inputs. This empirical identity uses population variance (ddof=0). It jointly includes data and initialization variation, not a pure conditional sampling variance estimate.

### 2.4 Attention derivatives and redundancy intervention
For each head h, scores S=QK^T/sqrt(d_k), A=softmax_row(S), Z=AV. From A_ij=exp(S_ij)/sum_l exp(S_il), quotient differentiation yields
$$\frac{\partial A_{ij}}{\partial S_{ik}}=A_{ij}(\mathbf1_{j=k}-A_{ik}).$$
Then dS=(dQ K^T+Q dK^T)/sqrt(d_k), and dZ=dA V+A dV. Let z_h be the flattened head output on validation inputs, centered and normalized to unit norm (zero vector handled by normalize). Define
$$s_h=\frac1{m-1}\sum_{k\ne h}|z_h^Tz_k|.$$
The implementation divides the row sum by m instead; the argmax is unchanged. It selects the highest similarity head using validation inputs only. Mask h by multiplying Z_h by zero before output projection. Let Delta_h=MSE_mask_h-MSE_full on common test targets. Compare Delta_selected against (1/m)sum Delta_h, the exact expected increase under uniform single-head choice. All four masks are evaluated, without retraining or changing stored parameters. Similarity is coordinate/basis dependent, and absolute correlation is not evidence of interchangeability.

### 2.5 Full-network HVP, Lanczos, Hutchinson
For a constant vector v, differentiate g^Tv:
$$\nabla_\theta(g^Tv)=H^Tv=Hv.$$
The implementation builds one gradient graph and uses reverse-mode products without allocating P-by-P H. Independently verify against central difference [g(theta+epsilon v)-g(theta-epsilon v)]/(2epsilon) with epsilon=1e-5 and unit v; truncation error is O(epsilon²) under adequate smoothness. Report relative Euclidean error. Exact parameters are restored after the check.
Lanczos begins with unit q_1 and q_0=0. Set z=Hq_j-beta_{j-1}q_{j-1}; alpha_j=q_j^Tz; subtract alpha_j q_j, then reorthogonalize against all previous q. beta_j=||z|| and q_{j+1}=z/beta_j. The resulting tridiagonal has diagonal alpha and off-diagonal beta. Its min/max Ritz values approximate spectral extremes, not exact eigenvalues or certified bounds on convergence. Use 20 iterations with one random start.
For independent Rademacher vector z, E[zz^T]=I, so E[z^THz]=tr(H). Average eight probes to estimate trace; probe uncertainty is not quantified. Diagnostics use the unregularized data-loss Hessian at trained parameters, not the penalty-augmented objective, and include all model parameters. Five seeds per treatment (15 models) receive diagnostics.

### 2.6 Gradient covariance and future joint uncertainty formulation
Per-example loss gradient u_i=e_i j_i; sample covariance
$$C_{\rm ex}=\frac1{n-1}\sum_i(u_i-\bar u)(u_i-\bar u)^T.$$
Its trace is the centered sum of squared norms divided by n-1. The code measures this trace, not the full covariance spectrum. If independent examples are evaluated at a fixed reference, covariance of their averaged gradient is C_ex/n; empirical estimates at a fitted checkpoint need not satisfy independent-sampling assumptions. In a local regularized stationarity expansion, A delta_theta approximately equals -delta_g, where A=H+R is invertible. Thus
$$\Sigma_\theta\approx A^{-1}C_{\rm mean}A^{-T},\quad \operatorname{Var}(f(x))\approx j_x^TA^{-1}C_{\rm mean}A^{-T}j_x.$$
For a PSD damped approximation A=G+R+mu I, solve A^T v=j_x via conjugate gradients, then estimate v^TC_mean v from centered projected per-example gradients. This avoids a dense covariance matrix. This joint uncertainty estimator is proposed, not executed; neither stationary SGD covariance nor an exact posterior is claimed. Negative curvature and parameter symmetries limit the inverse-Hessian interpretation.

## 3. Measured results
| Treatment | Bias² | Variance | Test MSE | Train MSE |
|---|---:|---:|---:|---:|
| none | .006641092 | .023167257 | .029808349 | .017962405 |
| L2 | .012170717 | .012324891 | .024495608 | .036995844 |
| adaptive | .011904500 | .012665106 | .024569607 | .036909166 |

The adaptive MSE is 17.57% lower than no regularization and 0.30% higher than L2; variance is 2.76% higher than L2. Both regularizers trade bias for lower variance relative to no regularization. The diagonal adaptive rule does not reproduce Phase I's variance advantage.

### Attention ablation
| Treatment | Selected mask MSE increase | Uniform mask expected increase |
|---|---:|---:|
| none | .009677759 | .013550058 |
| L2 | .015071222 | .013459639 |
| adaptive | .017129827 | .015104076 |

For adaptive models the selected head is not reliably safer to mask than a uniformly chosen head. The positive average increase for all three selected-mask groups indicates that this intervention generally damages prediction on this task. This does not establish causal effects of redundancy on training generalization.

### Full-network curvature (means across five seeds)
| Metric | none | L2 | adaptive |
|---|---:|---:|---:|
| min Ritz | -.027605 | -.031172 | -.032162 |
| max Ritz | 11.425039 | 10.843097 | 11.320853 |
| Hutchinson trace | 14.618686 | 11.385917 | 11.348460 |
| GGN trace | 16.480073 | 14.495869 | 15.079906 |
| per-example gradient covariance trace | .364018 | .594677 | .614298 |
| HVP relative error | 4.44e-11 | 9.20e-11 | 8.85e-11 |

Negative Ritz values show sampled directions of negative curvature. The adaptive method has lower estimated trace than no regularization but higher gradient covariance trace; no monotonic relationship between these statistics and test MSE is established. Trace estimates are noisy, parameterization dependent, and descriptive.

## 4. Statistical analysis
For seed s, paired risk difference d_s=MSE_adaptive,s-MSE_comparator,s. Estimate mean difference by arithmetic mean. Draw 20,000 bootstrap samples of 30 paired differences with replacement, and take 2.5 and 97.5 percentiles. Wilcoxon signed-rank two-sided test evaluates symmetry/location of paired differences under its assumptions; it is not a direct test of the mean. No independent test-input bootstrap. These are exploratory comparisons and nominal intervals, not preregistered confirmation.
| Comparison | Mean difference | 95% bootstrap interval | Wilcoxon p |
|---|---:|---:|---:|
| adaptive vs L2 | +.0000739985 | [-.000116728,.000286960] | .715133 |
| adaptive vs none | -.005238743 | [-.007100451,-.003511856] | .0000027623 |
| selected vs uniform masking (adaptive) | +.002025751 | [-.005260939,.009145610] | 1.0 |
Bonferroni threshold .05/3=.01667; only adaptive vs none passes. L2 superiority or equivalence is not established by non-significance. The comparison against L2 is the substantive test of the proposed method; it is negative. More datasets, independent test designs, matched hyperparameter search, compute budgets and preregistration are required.

## 5. Preliminary novelty audit (2026-12-04)
Search topics: attention-head pruning, Hessian spectral diagnostics, curvature-aware regularization, adaptive Gauss–Newton damping, gradient covariance and SGD inference. Selected prior art:
- Michel, Levy & Neubig, Are Sixteen Heads Really Better than One? NeurIPS 2019. https://arxiv.org/abs/1905.10650 — test-time head removal is established.
- Voita et al., Analyzing Multi-Head Self-Attention, ACL 2019. https://aclanthology.org/P19-1580/ — head gates and pruning are established.
- Ghorbani, Krishnan & Xiao, ICML 2019. https://proceedings.mlr.press/v97/ghorbani19b.html — Hessian spectral estimation is established.
- Sankar et al., AAAI 2021. https://arxiv.org/abs/2012.03801 — layerwise Hessian-based regularization is established.
- Foret et al., ICLR 2021. https://arxiv.org/abs/2010.01412 — sharpness-aware optimization is established, but not identical to inverse diagonal GGN penalty.
- Mandt et al., JMLR 2017. https://www.jmlr.org/beta/papers/v18/17-214.html — Hessian and gradient noise covariance appear together in SGD inference.
- Cayci, Geometric Convergence of Gauss–Newton for Neural Networks: Riemannian Geometry and Adaptive Damping. https://proceedings.mlr.press/v306/cayci26a.html — adaptive curvature-aware damping in overparameterized networks is established; damping of updates differs from the explicit parameter penalty here.
The combination and specific pilot protocol are research directions, not proof of a novel algorithm. The search is targeted, not a systematic review; no priority or patent claim. Novelty remains unverified. Further work should compare against SAM, tuned L2/AdamW, shuffled diagonal weights, covariance-only and joint diagnostics, and use multiple architectures and real datasets. A stronger test is whether covariance-aware penalty selection improves held-out risk or calibrated predictive uncertainty beyond curvature-only baselines under matched compute.

## 6. Reproduction
Install requirements, then run python end_to_end.py > results.json. The script outputs complete per-seed losses, individual masks, diagnostics and summary. The committed measured_summary.json records the observed aggregates and per-seed test MSE and selected/uniform adaptive mask differences (rounded to nine decimals for per-seed arrays). Software: Python with NumPy 2.3.5, PyTorch 2.10.0+cpu, SciPy 1.17.0. No external dataset. Phase I is preserved in the parent directory.
