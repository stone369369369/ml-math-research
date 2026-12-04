# Mathematical derivations

## 1. Sampling distribution and finite-sample coverage

For iid observations with mean $\mu$ and variance $\sigma^2$, linearity gives $E[\bar X]=\mu$, and independence gives $\operatorname{Var}(\bar X)=n\sigma^2/n^2$. Thus $SE=\sigma/\sqrt n$. Normal sampling with known variance yields $\bar X\pm z\sigma/\sqrt n$; replacing it with sample variance $S^2$ yields the exact normal-population interval $\bar X\pm t_{n-1}S/\sqrt n$ because the normal mean and residual chi-square are independent.

For Bernoulli data, $K\sim\mathrm{Binomial}(n,p)$, $\hat p=K/n$, and $\operatorname{Var}(\hat p)=p(1-p)/n$. Plugging in $\hat p$ gives Wald's interval. Inverting the score test instead gives

$$n(\hat p-p)^2\le z^2p(1-p).$$

Expanding gives $(n+z^2)p^2-(2n\hat p+z^2)p+n\hat p^2\le0$. Its discriminant is $z^4+4nz^2\hat p(1-\hat p)$. The two roots therefore give Wilson's interval:

$$\frac{\hat p+z^2/(2n)\pm z\sqrt{\hat p(1-\hat p)/n+z^2/(4n^2)}}{1+z^2/n}.$$

For any interval procedure $[a(k),b(k)]$, its exact coverage is

$$C(p)=\sum_{k=0}^n {n\choose k}p^k(1-p)^{n-k}\mathbf1\{a(k)\le p\le b(k)\}.$$

Replacing the indicator by $b(k)-a(k)$ gives expected width. This evaluates finite-sample performance without Monte Carlo noise.

## 2. Logistic likelihood and Fisher curvature

Let $z_i=x_i^Tw$, $p_i=\sigma(z_i)$, and $L=\sum_i[\log(1+e^{z_i})-y_i z_i]$. Because $d\log(1+e^z)/dz=\sigma(z)$, the chain rule gives $\nabla L=\sum_i(p_i-y_i)x_i=X^T(p-y)$. Since $d\sigma/dz=p(1-p)$, differentiation again yields $H=X^T\operatorname{diag}(p_i(1-p_i))X$. Conditional on X, $\operatorname{Var}(y_i)=p_i(1-p_i)$, so score covariance equals H.

At the true parameter, Taylor-expand the likelihood score equation: $0\approx U(w_0)-H(w_0)(\hat w-w_0)$. Hence $\hat w-w_0\approx H^{-1}U$, and $\operatorname{Cov}(\hat w)\approx H^{-1}I H^{-1}=H^{-1}$ for a correctly specified regular model with total negative log likelihood. If using mean loss, divide the inverse mean Hessian by n. A marginal Wald interval is $\hat w_j\pm z\sqrt{(H^{-1})_{jj}}$. Separation or rank deficiency invalidates this approximation.

## 3. Bayesian neural network and attention model

The BNN logit is $z=b+v^T\tanh(W^Tx+c)$; all nine weights receive independent standard normal priors. The reduced Transformer uses three scalar tokens, trainable scalar Q/K/V projections, $A=\operatorname{softmax}(QK^T)$, residual $h=x+AV$, mean pooling and an affine binary head. It is a minimal Transformer-style attention block, not a full Transformer encoder; its five weights have the same prior. Query/key products create structural nonidentifiability; neural hidden-unit permutations create additional equivalent modes.

For either nonlinear model, set $J_i=\nabla_w z_i$, $K_i=\nabla_w^2 z_i$. With prior precision $\tau$, the posterior objective is $F=L+\tau w^Tw/2$. Chain rule yields

$$g=\sum_i(p_i-y_i)J_i+\tau w,$$
$$H=\sum_i[p_i(1-p_i)J_iJ_i^T+(p_i-y_i)K_i]+\tau I.$$

The first term is generalized Gauss–Newton curvature; the residual term may introduce negative eigenvalues. For attention row $a=\operatorname{softmax}(s)$, $\partial a_j/\partial s_k=a_j(\delta_{jk}-a_k)$, derived by differentiating $e^{s_j}/\sum_l e^{s_l}$. For tanh, $d\tanh u/du=1-\tanh^2u$. These identities supply the derivatives of each logit by composition. Numerical central differences in the executable include both Hessian terms; they are not a Gauss–Newton approximation.

## 4. Local Laplace approximation and spectral uncertainty

For a stationary MAP estimate $\hat w$, Taylor expansion gives $F(w)\approx F(\hat w)+(w-\hat w)^TH(w-\hat w)/2$. Exponentiation and Gaussian normalization give $q(w)=\mathcal N(\hat w,H^{-1})$ if H is positive definite. This is a local posterior approximation, not an exact Bayesian posterior and not automatically a frequentist confidence interval. If $H=Q\Lambda Q^T$, each eigendirection has variance $1/\lambda_j$. Damping yields $1/(\lambda_j+\delta)$, with $\delta=1$ fixed in the pilot. Diagonal precision discards correlations and uses covariance $\operatorname{diag}(1/H_{jj})$; it is not the diagonal of the full inverse.

For a fixed test input, posterior probability draws are $p^{(s)}=\sigma(z(x,w^{(s)}))$, $w^{(s)}\sim q$. Their empirical quantiles estimate a credible interval of the latent probability, and their mean estimates Bayesian predictive probability. Compare intervals with the known synthetic true probability to measure empirical repeated-sampling coverage; do not confuse it with coverage of a future binary outcome. Neural weight coverage is not reported because parameter symmetries prevent a unique interpretation. Marginal posterior SDs are descriptive local uncertainty only.

## 5. Calibration and optimization

Temperature scaling uses $p_T=\sigma(z/T)$, $T>0$, fit exclusively on a validation split by minimizing held-out BCE. Test metrics: NLL $=-n^{-1}\sum[y\log p+(1-y)\log(1-p)]$, Brier $=n^{-1}\sum(p-y)^2$, and ten-bin positive-class ECE $=\sum_b |B_b|/n\,|\bar p_b-\bar y_b|$. ECE is bin-dependent and biased at finite sample sizes.

Gradient descent updates $w^+=w-\eta g$. Quadratic Taylor approximation gives $F(w^+)-F(w)\approx-\eta\|g\|^2+\eta^2g^THg/2$. For a positive quadratic, $0<\eta<2/\lambda_{\max}$ guarantees descent. The tested adaptive heuristic uses $\eta=1/\max(\lambda_{\max}(H),1)$; it is not a global guarantee for nonconvex objectives. Compare with fixed $4/n$ using identical initialization, 25 updates, and record each increase and final objective. Hessian estimation costs more than gradient-only updates, so equal step counts are not equal compute budgets.
