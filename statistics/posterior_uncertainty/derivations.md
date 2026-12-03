# Posterior uncertainty and Laplace approximation

## 1. From MAP to a probability distribution

For a differentiable negative log posterior $J(w)=-\log p(w|X,y)+C$, MAP solves $w_*=\arg\min_w J(w)$. The Taylor expansion at an interior stationary point is

$$J(w_*+\delta)=J(w_*)+\nabla J(w_*)^T\delta+\tfrac12\delta^TH\delta+o(\|\delta\|^2),\quad H=\nabla^2J(w_*).$$

Because the gradient vanishes, and $p(w|X,y)\propto e^{-J(w)}$,

$$p(w|X,y)\approx\frac{|H|^{1/2}}{(2\pi)^{d/2}}\exp[-\tfrac12(w-w_*)^TH(w-w_*)].$$

When H is positive definite, the local Gaussian approximation is $N(w_*,H^{-1})$. It is exact only when the log posterior is quadratic, such as Gaussian linear regression with known noise variance and a Gaussian prior. The Hessian must correspond to the summed negative log posterior, not its average: if the objective is divided by n, multiply its Hessian by n before inverting.

## 2. Logistic regression

Use a proper prior $w\sim N(0,\alpha^{-1}I)$ with fixed positive precision alpha and no intercept. For $q_i=\sigma(x_i^Tw)$,

$$J(w)=\sum_i[\log(1+e^{x_i^Tw})-y_ix_i^Tw]+\tfrac\alpha2w^Tw,$$

$$g=X^T(q-y)+\alpha w,\qquad H=X^TDX+\alpha I,$$

where $D=\operatorname{diag}(q_i(1-q_i))$. Since $D\succeq0$ and alpha is positive, H is positive definite everywhere. Newton with line search locates the unique MAP. The inverse posterior precision is computed with a linear solve, not an explicit inverse routine.

## 3. Hessian eigenvectors and uncertainty

With $H=Q\Lambda Q^T$, $H^{-1}=Q\Lambda^{-1}Q^T$. Along unit eigenvector $q_j$, local posterior variance is $q_j^TH^{-1}q_j=1/\lambda_j$. For example H=diag(2,50) implies variances 0.5 and 0.02; standard deviations are approximately 0.707 and 0.141. A flatter direction creates larger local uncertainty. This statement refers to the approximation, not a guaranteed identity for the true posterior covariance. Correlated covariates can produce small eigenvalues of the likelihood curvature, while the Gaussian prior provides a lower bound alpha on posterior precision.

## 4. Prediction: MAP versus posterior integration

For a test vector x, MAP predicts $\sigma(x^Tw_*)$. Under Laplace, latent logit $Z=x^Tw$ has mean $x^Tw_*$ and variance $x^TH^{-1}x$. Bayesian prediction instead integrates the sigmoid:

$$\bar p(x)=E_{w|X,y}[\sigma(x^Tw)],$$

which is generally not the sigmoid evaluated at the mean logit. For Gaussian Z with mean m and variance v, one-dimensional Gauss-Hermite quadrature approximates the expectation by $\pi^{-1/2}\sum_j a_j\sigma(m+\sqrt{2v}t_j)$ with nodes t and weights a.

If $Y|w,x\sim\mathrm{Bernoulli}(p_w)$, the law of total variance gives

$$\operatorname{Var}(Y|x,X,y)=E[p_w(1-p_w)]+\operatorname{Var}(p_w)=\bar p(1-\bar p).$$

The first term is conditional outcome noise (aleatoric uncertainty); the second arises from posterior uncertainty in the parameter (epistemic uncertainty under this model). Neither is equal to the variance of the latent logit. These quantities depend on the specified likelihood and prior.

## 5. Numerical posterior reference

For two parameters only, use tensor Gauss-Hermite quadrature in standardized coordinates $w=w_*+Lz$, with $LL^T=H^{-1}$ and $z\sim N(0,I)$. Since the Gaussian density in z is proportional to $e^{-z^Tz/2}$, normalize node weights proportional to

$$a_ia_j\exp[-J(w_*+Lz_{ij})+\|z_{ij}\|^2/2],\qquad z_{ij}=\sqrt2(t_i,t_j).$$

Constant determinants cancel in ratios. Weighted sums estimate posterior means, covariance and predictive expectations without assuming a Gaussian posterior. This is an approximate numerical reference; compare orders 40 and 64, and inspect convergence instead of treating it as exact. The method scales exponentially with dimension, so it is unsuitable as a direct reference for a large neural network.

## 6. Calibration and scientific interpretation

Evaluate marginal approximate credible intervals $w_{*,j}\pm1.96\sqrt{(H^{-1})_{jj}}$. Repeated fixed-parameter coverage is a frequentist diagnostic and need not equal 95% even for exact Bayesian credible intervals. A separate prior-predictive experiment draws truth from the fitted prior each replicate; exact 95% posterior credible sets have 95% marginal coverage in that setting. Laplace intervals may depart from that target. Report Monte Carlo standard error, distinguish this experiment from fixed-truth prediction and do not infer real-world calibration from synthetic data.

## 7. Next research hypotheses

Compare diagonal, full and low-rank Hessian approximations with a numerical reference; separate approximation error from predictive risk. In higher dimensions use matrix-free Hessian-vector products, posterior sampling diagnostics and realistic held-out datasets. Investigate whether direction-specific uncertainty survives prior misspecification or non-Gaussian posterior geometry. Do not identify the optimizer Hessian with the Fisher information in general.
