# Curvature-Aware Adaptive Regularization for Bias–Variance Control in Overparameterized Transformers

## Abstract
We investigate whether curvature-dependent quadratic regularization improves the bias–variance tradeoff. A reproducible CPU pilot combines Gaussian estimation, minimum-norm linear regression around interpolation, and a frozen randomly initialized Transformer encoder with an overparameterized linear head. Across 12 independent training sets, the adaptive head reduces empirical prediction variance relative to validation-tuned isotropic ridge but increases squared bias; the difference in total error is negligible. The results do not establish superiority or end-to-end Transformer generalization. This is an exploratory research report, not a peer-reviewed paper.

## 1. Statistical parameter estimation

### 1.1 Gaussian maximum likelihood
Let x_i independently follow N(mu,sigma²), with known sigma². The log-likelihood is

$$\ell(\mu)=-\frac n2\log(2\pi\sigma^2)-\frac{1}{2\sigma^2}\sum_i(x_i-\mu)^2.$$

Differentiation gives $\ell'(\mu)=\sum_i(x_i-\mu)/\sigma^2$ and $\ell''(\mu)=-n/\sigma^2<0$. Solving $\ell'=0$ yields $\hat\mu_{MLE}=\bar x$. Linearity of expectation gives $E\bar x=\mu$; independence gives $\operatorname{Var}(\bar x)=\sigma^2/n$.

With Gaussian prior $\mu\sim N(m_0,\tau^2)$, the negative log posterior (up to constants) is
$$J(\mu)=\frac{\sum_i(x_i-\mu)^2}{2\sigma^2}+\frac{(\mu-m_0)^2}{2\tau^2}.$$
Its derivative is $n(\mu-\bar x)/\sigma^2+(\mu-m_0)/\tau^2$. Hence
$$\hat\mu_{MAP}=a\bar x+(1-a)m_0,\quad a=\frac{n\tau^2}{n\tau^2+\sigma^2}.$$
The frequentist bias at fixed true mu is $(1-a)(m_0-\mu)$ and variance is $a^2\sigma^2/n$. MSE is their squared bias plus variance. Shrinkage need not improve MSE for a poorly centered prior.

### 1.2 Bernoulli estimation
Let $x_i\in\{0,1\}$, $k=\sum_i x_i$. Then $\ell(p)=k\log p+(n-k)\log(1-p)$.
$$\ell'(p)=k/p-(n-k)/(1-p),\qquad \ell''(p)=-k/p^2-(n-k)/(1-p)^2.$$
The interior maximum is $k/n$; all-zero and all-one samples maximize at the respective boundaries. Under a Beta(alpha,beta) prior, the posterior is Beta(k+alpha,n-k+beta). Its interior mode is $(k+\alpha-1)/(n+\alpha+\beta-2)$ when both posterior shape parameters exceed 1; otherwise boundary cases must be handled separately. The posterior mean is $(k+\alpha)/(n+\alpha+\beta)$ and is not generally the MAP.

### 1.3 Bias–variance decomposition
For fixed test input x, let $Y=f(x)+\epsilon$, where independent test noise has mean zero and variance sigma². Write $m(x)=E_D[\hat f_D(x)]$. Expanding the square,
$$E_{D,\epsilon}[(Y-\hat f_D)^2]=E[(f-m+m-\hat f_D+\epsilon)^2].$$
The cross terms vanish since $E_D[m-\hat f_D]=0$ and test noise is independent. Thus
$$E[(Y-\hat f_D)^2]=(f-m)^2+E_D[(\hat f_D-m)^2]+\sigma^2.$$
Integrating over test inputs preserves the identity. For a fixed noiseless test set and finitely many runs, using the population (1/K) empirical variance gives an exact empirical decomposition, not unbiased estimation of population squared bias.

## 2. Regularized linear models
Let $X\in\mathbb R^{n\times p}$, $y=X\beta_*+\epsilon$, $E\epsilon=0$, $\operatorname{Cov}(\epsilon)=\sigma^2 I$. Define $H=X^TX/n$ and $b=X^Ty/n$. For a fixed PSD penalty matrix R,
$$J_R(w)=\frac{\|Xw-y\|^2}{2n}+\frac12w^TRw.$$
Expanding the data term yields $\frac12w^THw-b^Tw+y^Ty/(2n)$. Therefore
$$\nabla J_R=(H+R)w-b,\quad \nabla^2 J_R=H+R,\quad \hat w=(H+R)^{-1}b.$$
The last expression assumes positive definiteness; a pseudoinverse defines a minimum-norm solution in singular cases. Ridge uses $R=\lambda I$.

Conditionally on X, with R independent of label noise, substituting y gives
$$\hat w-\beta_* = -(H+R)^{-1}R\beta_*+(H+R)^{-1}X^T\epsilon/n.$$
Thus bias is $-(H+R)^{-1}R\beta_*$ and covariance is
$$\Sigma_w=\frac{\sigma^2}{n}(H+R)^{-1}H(H+R)^{-T}.$$
Prediction bias and variance at a new x are $x^T\operatorname{Bias}(\hat w)$ and $x^T\Sigma_w x$.

When R shares eigenvectors with H, write $H=U\operatorname{diag}(s_i)U^T$, $R=U\operatorname{diag}(r_i)U^T$, $a_i=u_i^T\beta_*$. The directional squared bias and variance are
$$B_i^2=\frac{r_i^2a_i^2}{(s_i+r_i)^2},\qquad V_i=\frac{\sigma^2s_i}{n(s_i+r_i)^2}.$$
For s_i>0, differentiating their sum with respect to r_i yields
$$\frac{d}{dr_i}(B_i^2+V_i)=\frac{2s_i(a_i^2r_i-\sigma^2/n)}{(s_i+r_i)^3}.$$
If a_i is nonzero, the oracle penalty is $r_i^*=\sigma^2/(na_i^2)$; if a_i=0 the limiting optimum is infinite. This is a conditional coefficient-risk result, not a universal curvature-only rule. If s_i=0 and r_i>0, the estimate in that direction is zero, with bias determined by unidentified signal. General test covariance can mix directions. Validation-selected penalties depend on noisy labels, so the fixed-R conditional formulas do not directly describe their full sampling distribution.

### Lasso and logistic regression
Laplace prior $p(w_j)\propto\exp(-|w_j|/b_0)$ gives an L1 MAP penalty under Gaussian likelihood, after rescaling the objective. Lasso KKT condition is $0\in Hw-b+\lambda\partial\|w\|_1$; each subgradient is sign(w_j) away from zero and [-1,1] at zero. For H=I, $w_j=\operatorname{sign}(b_j)\max(|b_j|-\lambda,0)$.
For binary logistic regression, let $z=Xw$, $p=\operatorname{sigmoid}(z)$. The averaged BCE is $n^{-1}\sum_i[\log(1+e^{z_i})-y_i z_i]$. Differentiation yields $d\ell_i/dz_i=p_i-y_i$ and $d^2\ell_i/dz_i^2=p_i(1-p_i)$. Consequently $\nabla J=X^T(p-y)/n+Rw$ and $\nabla^2J=X^T\operatorname{diag}(p_i(1-p_i))X/n+R$.

## 3. Neural network generalization
For a differentiable scalar network f_theta and squared error,
$$\nabla L=\frac1n\sum_i(f_i-y_i)J_i^T,$$
$$H=\frac1n\sum_i[J_i^TJ_i+(f_i-y_i)\nabla_\theta^2 f_i].$$
Here J_i is the row Jacobian. The first term is PSD Gauss–Newton curvature; the second can be indefinite. A Gaussian prior induces an L2 objective, while decoupled AdamW weight decay is not equivalent to coupled L2 under adaptive preconditioning.

In a quadratic objective centered at zero initialization, constant-step gradient descent obeys $w_{t+1}=(I-\eta H)w_t+\eta b$. Along a positive eigenvalue s_i, geometric summation gives
$$w_{t,i}=[1-(1-\eta s_i)^t]b_i/s_i.$$
For $0<\eta<1/s_{max}$, early iterations suppress low-curvature directions. This establishes an analogy with spectral regularization, not equivalence for nonlinear networks. Width, depth, full-network weight decay and early stopping are proposed follow-up experiments, not completed experiments.

## 4. Double descent
Let $X=U S V^T$ be the thin SVD of rank r. The minimum-norm solution is $X^+y=V S^{-1}U^Ty$. The noise contribution to its squared coefficient error has conditional expectation $\sigma^2\sum_{i=1}^r S_i^{-2}$. Near interpolation, small nonzero singular values amplify noise. For p>n, the conditional squared bias is $\|(I-VV^T)\beta_*\|^2$, exposing the tradeoff between noise amplification and unobserved signal. Under isotropic test covariance these quantities also describe excess prediction risk in expectation over test inputs. Double descent is not universal: the pilot has a peak and a subsequent decline, then a modest rise at larger p.

## 5. Hessian geometry and matrix-free diagnostics
For a fixed vector v, differentiating the scalar $g(\theta)^Tv$ gives $H^Tv=Hv$ under twice continuous differentiability. This requires two reverse-mode derivative passes, without storing a dense Hessian.
Lanczos starts with normalized q1 and q0=0. At iteration j:
$$z=Hq_j-\beta_{j-1}q_{j-1},\quad \alpha_j=q_j^Tz,\quad z\leftarrow z-\alpha_jq_j,$$
$$\beta_j=\|z\|,\quad q_{j+1}=z/\beta_j.$$
The tridiagonal T_m has diagonal alpha and off-diagonal beta, and its eigenvalues are Ritz approximations to the spectrum. Reorthogonalization is used in the implementation. The pilot tests HVP against a dense head Hessian and estimates its largest eigenvalue using Lanczos; the Lanczos operator is the dense head matrix, not a full-network matrix-free run.

For a perturbed optimum, assume a deterministic local reference theta_0, invertible regularized Hessian A=H+R and a mean-zero empirical gradient perturbation delta g with covariance C. Taylor expanding stationarity gives $0\approx \delta g+A\delta\theta$, hence $\delta\theta\approx-A^{-1}\delta g$. Taking covariance,
$$\Sigma_\theta\approx A^{-1}CA^{-T},\qquad \operatorname{Var}(f_\theta(x))\approx J_x\Sigma_\theta J_x^T.$$
C here is covariance of the empirical gradient perturbation, not unscaled per-example gradient covariance or stationary SGD noise. For iid averages C scales as 1/n. These approximations require local smoothness, small perturbations and controlled conditioning. Nonconvex curvature may require PSD Gauss–Newton or damping; no claim is made about a global optimum.

## 6. Transformer and proposed adaptive penalty
Scaled dot-product attention is $P=\operatorname{softmax}(QK^T/\sqrt{d_k})$, $O=PV$. With row-wise softmax, $\partial P_{ij}/\partial S_{ik}=P_{ij}(\delta_{jk}-P_{ik})$. The differential of scores is $dS=(dQ K^T+Q dK^T)/\sqrt{d_k}$ and $dO=dP V+P dV$. These relations connect attention sensitivity to output Jacobians and curvature. Correlated feature representations can reduce effective rank but do not alone prove redundancy causes generalization error.

Pilot hypothesis: stronger shrinkage along low-curvature directions may reduce variance. For each training design set
$$\delta=\max(\operatorname{tr}(H)/p,10^{-8}),\quad a_i=\frac{1/(s_i+\delta)}{p^{-1}\sum_j1/(s_j+\delta)},\quad R_\lambda=\lambda U\operatorname{diag}(a_i)U^T.$$
For fixed X and lambda, the penalty is PSD and normalized to have mean eigenvalue lambda. Solving the regularized normal equations gives $\hat w=\sum_i u_i(u_i^Tb)/(s_i+\lambda a_i)$. The reciprocal-curvature rule is a heuristic motivated by noise amplification, not an oracle optimum and not claimed novel. It is data-adaptive across training sets; no online parameter updates are tested. For full-network future use one could freeze a PSD spectral approximation periodically and compare against trace-matched isotropic penalty and noise-covariance-aware alternatives.

## 7. Reproducible experimental protocol
Run: python experiment.py > results.json (Python, NumPy 2.3.5, PyTorch 2.10.0+cpu). No external data. Gaussian: 20,000 draws of 10 observations, true mean 2, sigma=1, prior N(0,1). Linear: n=32, p in {8,16,24,30,32,34,40,64,128}, 12 seeds 0–11, Gaussian design, first four true coefficients 0.5, remaining zero, label noise SD 0.3, test n=512, median across runs, noiseless test target. Transformer: fixed initialization seed 7; input sequence 6 x 4 Gaussian tokens; 48-dimensional embedding, 4 attention heads, residual layer norms, 96-wide GELU FFN, mean pooling; 19,200 frozen encoder parameters. Target is mean of first coordinate + 0.4 mean sine of second + 0.3 mean product of third and fourth. Independent label noise SD 0.2. Train n=32, validation n=128, common noiseless test n=512. Training-centered feature design and intercept; head dimension 48, rank 31 on first run. Compare pseudoinverse, ridge, adaptive ridge; both regularized methods select lambda from identical grid {0.0001,0.001,0.01,0.1,1} by validation MSE, without test tuning. Across 12 independent training/validation draws, report empirical bias², variance, and noiseless MSE on the common test design. Exact numerical values in results.json.

## 8. Results and interpretation
Gaussian MLE: bias 0.000131, variance 0.099484, MSE 0.099484. MAP: bias -0.181699, variance 0.082218, MSE 0.115233. This is a negative result for the chosen prior: lower variance but worse MSE.
Linear median excess test MSE: p=8:0.02479; 16:0.10696; 24:0.21832; 30:1.68330; 32:3.58402; 34:1.26859; 40:0.50514; 64:0.60090; 128:0.76366. Interpolation-region spike supported; no complete classical first descent in this tested grid.
Transformer head:

| method | empirical bias² | variance | noiseless MSE |
|---|---:|---:|---:|
| ridgeless | 0.02212534 | 0.22104964 | 0.24317498 |
| ridge | 0.01678865 | 0.01437790 | 0.03116655 |
| adaptive | 0.01782017 | 0.01330548 | 0.03112565 |

Adaptive variance falls about 7.46% versus ridge, squared bias increases about 6.14%, and MSE falls only about 0.13%. No confidence intervals or formal superiority claim; do not interpret this small difference as evidence of meaningful improvement. HVP maximum absolute error 2.78e-16; exact top eigenvalue 3.1829530539848183 and Lanczos 3.182953053984816. Empirical decomposition residual <=3.5e-18.

## 9. Research extension and falsification plan (not executed)
Train end-to-end small Transformers and MLP controls at widths/depths spanning measured interpolation. Compare unregularized, tuned coupled L2, AdamW, early stopping, curvature-only, covariance-only and joint penalties with matched compute and search budgets. Use multiple encoder seeds and at least 30 independent datasets; report paired bootstrap intervals across datasets for risk differences, plus sensitivity to noise, feature correlation, curvature damping, probe count, and validation budget. Estimate attention-head similarity and representation effective rank; distinguish correlation from intervention by controlled head masking with matched parameter budget. Test held-out tasks beyond synthetic regression, report train/validation/test error, wall time and memory. Preregister primary endpoint and reject an improvement claim when the paired interval includes zero or compute costs negate benefit. Evaluate uncertainty estimates against repeated retraining. These steps remain future work, as do formal novelty review and full-network HVP/Lanczos.

## References
- Belkin et al. (2019), Reconciling modern machine-learning practice and the classical bias–variance trade-off. https://doi.org/10.1073/pnas.1903070116
- Hastie et al. (2022), Surprises in High-Dimensional Ridgeless Least Squares Interpolation. https://doi.org/10.1214/21-AOS2133
- Nakkiran et al., Deep Double Descent. https://arxiv.org/abs/1912.02292
- Ghorbani et al. (2019), An Investigation into Neural Net Optimization via Hessian Eigenvalue Density. https://proceedings.mlr.press/v97/ghorbani19b.html
- Loshchilov and Hutter (2019), Decoupled Weight Decay Regularization. https://arxiv.org/abs/1711.05101
- Vaswani et al. (2017), Attention Is All You Need. https://arxiv.org/abs/1706.03762


## Phase II continuation (2026-12-04)

[Phase II research report](phase2/README.md) | [Executable experiments](phase2/end_to_end.py) | [Measured results](phase2/measured_summary.json)

Completed exploratory end-to-end training (90 runs), single-head ablation, full-network HVP/Lanczos diagnostics (15 models), paired statistical tests and a preliminary novelty audit. Adaptive regularization did not significantly outperform L2. Publication-level novelty and external validity remain unverified.
