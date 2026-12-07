# Mathematical derivations

## 1. Bernoulli likelihood and MLE
For independent Bernoulli observations, S = sum x_i ~ Binomial(n,p).
$$L(p)=p^S(1-p)^{n-S},\quad \ell(p)=S\log p+(n-S)\log(1-p).$$
$$\ell'(p)=S/p-(n-S)/(1-p)=(S-np)/(p(1-p)).$$
Setting the score to zero gives p_hat=S/n. For S=0 or n the maximizer is on the boundary; otherwise the negative second derivative proves a maximum.
$$-\ell''(p)=S/p^2+(n-S)/(1-p)^2.$$
By linearity, E[p_hat]=p; independence gives Var(p_hat)=p(1-p)/n. Thus MSE equals variance.

## 2. LLN, CLT and asymptotic normality
Chebyshev gives P(|p_hat-p|>=epsilon)<=p(1-p)/(n epsilon^2), proving convergence in probability. For fixed 0<p<1 the strong LLN also yields almost-sure convergence.
$$\sqrt n(\hat p-p)\Rightarrow N(0,p(1-p)).$$
Since p_hat converges to p, Slutsky permits replacing p by p_hat in the standard error asymptotically. This argument is not uniform near p=0 or 1.

## 3. Information and curvature
$$I_n(p)=-E[\ell''(p)]=np/p^2+n(1-p)/(1-p)^2=n/[p(1-p)].$$
The score variance gives the same result: Var(S)/(p^2(1-p)^2)=n/[p(1-p)]. For an interior MLE observed information is n/[p_hat(1-p_hat)]. The inverse expected information equals the variance of the unbiased sample mean and the Cramer-Rao lower bound. With n=100,p=.02, I=5102.040816, variance=.000196, SE=.014. Quadrupling n halves the SE. This is absolute precision; relative SE=sqrt((1-p)/(np)) grows as p decreases.

## 4. Wald and Wilson
With z=1.95996398454, Wald endpoints are p_hat +/- z sqrt(p_hat(1-p_hat)/n), clipped to [0,1]. At S=0 it collapses to [0,0].
Invert the score test:
$$(\hat p-p)^2\le z^2p(1-p)/n.$$
Expand:
$$(1+z^2/n)p^2-(2\hat p+z^2/n)p+\hat p^2\le0.$$
Solve using the quadratic formula:
$$p_{\pm}=\frac{\hat p+z^2/(2n)\pm z\sqrt{\hat p(1-\hat p)/n+z^2/(4n^2)}}{1+z^2/n}.$$
For n=10,S=0, Wilson gives [0,0.27753], whereas Wald gives [0,0]. At p=.02, P(S=0)=.98^10=.817073, so Wald coverage cannot exceed .182927.

## 5. Exact coverage and expected width
$$C(n,p)=\sum_{k=0}^n {n\choose k}p^k(1-p)^{n-k}\mathbf1\{L(k)\le p\le U(k)\}.$$
Expected width replaces the indicator by U(k)-L(k).
For R independent Monte Carlo replicates, coverage estimate is mean of indicators; its estimated SE is sqrt(C_hat(1-C_hat)/R). At nominal .95 and R=20000, SE=.001541. Discrete acceptance regions change with n; neither exact coverage nor its error must be monotone.

## 6. Logistic regression and multivariate Hessian
Let X be n by d, eta=X beta, q_i=sigmoid(eta_i). Negative log-likelihood:
$$J(\beta)=\sum_i[\log(1+e^{x_i^T\beta})-y_ix_i^T\beta].$$
Since dq_i/d eta_i=q_i(1-q_i), chain rule gives
$$\partial J/\partial\beta_j=\sum_i(q_i-y_i)x_{ij},$$
$$\partial^2J/\partial\beta_j\partial\beta_k=\sum_i q_i(1-q_i)x_{ij}x_{ik}.$$
Hence gradient=X^T(q-y), Hessian H=X^T W X, W=diag(q_i(1-q_i)).
Conditional on X, information equals H at the true beta. Under fixed dimension, identifiable regular design, no separation and large samples, covariance of the MLE is approximately H(beta_hat)^(-1).
If H=Q diag(lambda_j) Q^T is positive definite, then variance along eigenvector v_j is approximately 1/lambda_j. Example H=[[5,3],[3,5]] has eigenvalues 8 and 2, inverse=[[.3125,-.1875],[-.1875,.3125]]. Directional SEs are .35355 and .70711. The quadratic confidence ellipse is delta^T H delta <= chi-square(d,.95); marginal intervals use diagonal inverse elements, not reciprocals of diagonal H.

## 7. Neural network extension
For general logits f_theta(x), Hessian includes both J_f^T W J_f and residual-weighted second derivatives of f. It need not be positive definite. A Laplace approximation requires a locally positive definite posterior curvature (or a justified approximation/damping). With prior precision alpha I, Gaussian approximation covariance is (H+alpha I)^(-1) at the MAP if positive definite. This is posterior covariance, not automatically frequentist coverage. Under misspecification, sandwich covariance H^(-1) C H^(-T) uses score covariance C with consistent scaling. For mean loss, covariance is (1/n) A^(-1) B A^(-T).
For Transformer logits, test linearized predictive variance g^T Sigma g using Hessian-vector products and Lanczos; evaluate calibration separately from parameter coverage. High-dimensional nonidentifiability and growing dimension invalidate naive fixed-d asymptotics. These are proposed extensions, not completed Transformer experiments.
