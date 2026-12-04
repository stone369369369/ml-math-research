# Multivariate Logistic Regression, Hessian Geometry and Uncertainty Estimation in Deep Learning

多元逻辑回归、Hessian 几何与深度学习不确定性估计：七阶段科研路线。

This roadmap is a proposed research program extending the [Bernoulli confidence interval benchmark](confidence_interval_benchmark/README.md). Experiments below are planned, not completed results.

## 1. Logistic regression and Fisher information

For independent binary outcomes with fixed design matrix $X\in\mathbb R^{n\times d}$, let $p_i=\sigma(x_i^Tw)$ and $\sigma(z)=1/(1+e^{-z})$.

$$L(w)=\prod_i p_i^{y_i}(1-p_i)^{1-y_i}$$
$$\mathcal L(w)=-\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)]$$

Since $dp_i/dz_i=p_i(1-p_i)$, differentiation gives

$$\nabla_w\mathcal L=X^T(p-y),\qquad H=X^TDX,$$

where $D=\operatorname{diag}(p_i(1-p_i))$. The likelihood score is $s=X^T(y-p)$. Conditional on $X$, independent Bernoulli responses have covariance $D$, hence

$$\mathcal I(w)=E[ss^T\mid X]=X^TDX=H.$$

Implement likelihood, gradient and Hessian from scratch in NumPy; verify with PyTorch autograd. Distinguish expected score covariance from finite-sample empirical outer products.

## 2. Hessian eigenvalues and eigenvectors

$$H=Q\Lambda Q^T,\quad Hq_j=\lambda_jq_j.$$

Eigenvalues measure local curvature; eigenvectors identify principal directions. For positive definite $H$, $\kappa(H)=\lambda_{\max}/\lambda_{\min}$.

Vary feature scale, correlation and sample size. Record spectrum, rank and condition number. Distinguish numerical ill-conditioning from genuine statistical nonidentifiability.

## 3. Curvature and parameter uncertainty

Under regular, correctly specified, fixed-dimensional asymptotics and an invertible information matrix,

$$\operatorname{Cov}(\hat w)\approx H^{-1}=Q\Lambda^{-1}Q^T.$$

For a fixed unit eigenvector of the population information matrix, the approximate variance in that direction is $1/\lambda_j$. Plug-in estimated directions are diagnostic; their data dependence requires care.

Research question: can low-curvature directions predict large estimation errors? Compare empirical covariance across independent datasets with inverse information, including directional variances and spectral error.

## 4. Finite-sample coverage in higher dimensions

$$CI_j=\hat w_j\pm1.96\sqrt{[H^{-1}]_{jj}}.$$
$$\widehat C_j=R^{-1}\sum_{r=1}^R\mathbf1\{L_{r,j}\le w_j^*\le U_{r,j}\}.$$

| Factor | Values |
|---|---|
| Sample size | 50, 100, 500, 1000 |
| Parameter dimension | 2, 5, 10, 20, 50 |
| Feature correlation | 0, 0.5, 0.9, 0.99 |
| Repetitions | 1000 per scenario |
| Nominal confidence | 95% |

Compare information/Hessian (equivalent here), percentile bootstrap, profile likelihood and sandwich covariance. Report coverage, width, runtime, separation, singularity, failed fits and failure-aware coverage. Fixed-design bootstrap must match the estimand; distinguish marginal and simultaneous coverage. Treat high-dimensional regimes as stress tests rather than assuming classical asymptotics.

## 5. Laplace approximation

$$U(w)=-\log p(D\mid w)-\log p(w).$$

At an interior MAP with positive definite posterior Hessian,

$$U(w)\approx U(w_{\rm MAP})+\tfrac12(w-w_{\rm MAP})^TH_{\rm MAP}(w-w_{\rm MAP}),$$
$$p(w\mid D)\approx\mathcal N(w_{\rm MAP},H_{\rm MAP}^{-1}).$$

For $w\sim\mathcal N(0,\tau^2I)$,

$$H_{\rm MAP}=X^TDX+\tau^{-2}I.$$

Study prior strength, posterior geometry, predictive calibration and comparison against numerical posterior integration in small dimensions. Bayesian credible intervals are not automatically frequentist confidence intervals.

## 6. Bayesian neural networks

$$p(y\mid x,D)=\int p(y\mid x,w)p(w\mid D)\,dw\approx S^{-1}\sum_{s=1}^S p(y\mid x,w_s).$$

Compare Laplace, variational inference, MC dropout and deep ensembles (approximate uncertainty baselines); examine epistemic versus aleatoric uncertainty. Use matched data splits and compute budgets; evaluate NLL, Brier score, calibration and uncertainty under distribution shift.

## 7. Transformer uncertainty and calibration

Use matrix-free curvature:

$$Hv=\nabla_w(\nabla_w\mathcal L^Tv),\qquad v\text{ fixed}.$$

Study Lanczos, low-rank Laplace, K-FAC and temperature scaling:

$$p(y=k\mid x)=\frac{\exp(z_k/T)}{\sum_j\exp(z_j/T)}.$$

Fit temperature on validation data only; report held-out NLL, Brier score, ECE with binning sensitivity, accuracy and uncertainty under distribution shift. Compare approximate posterior methods with deterministic baselines. Neural Hessians may be indefinite; distinguish Hessian from PSD curvature approximations.

## Research progression

1. Mathematical understanding and assumptions.
2. Independent derivation of every core equation.
3. NumPy implementations and PyTorch numerical verification.
4. Hypothesis-driven experiments, ablations, uncertainty analysis, reproducible English reports and honest negative results.

Next lesson: **Multivariate Logistic Regression — Likelihood, Gradient, Hessian and Fisher Information Matrix**.

This is a graduate research preparation roadmap, not an assertion of completed experiments or admissions qualification.
