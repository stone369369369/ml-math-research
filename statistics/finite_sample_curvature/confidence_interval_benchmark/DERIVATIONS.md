# Mathematical derivations

## 1. Sampling model and MLE

Let $X_i\sim\operatorname{Bernoulli}(p)$ independently, $K=\sum_i X_i\sim\operatorname{Binomial}(n,p)$ and $q=K/n$. The likelihood is $L(p)=p^K(1-p)^{n-K}$ and the log-likelihood is $\ell(p)=K\log p+(n-K)\log(1-p)$.

$$\ell'(p)=\frac Kp-\frac{n-K}{1-p}=\frac{K-np}{p(1-p)}.$$

Setting the score to zero gives $\hat p=q$. For $0<K<n$, $\ell''(p)=-K/p^2-(n-K)/(1-p)^2<0$, so the stationary point is a maximum. At $K=0,n$, the constrained MLE is an endpoint.

## 2. Fisher information and Wald interval

For one observation, the expected negative second derivative is

$$I_1(p)=\frac{p}{p^2}+\frac{1-p}{(1-p)^2}=\frac{1}{p(1-p)},\qquad I_n(p)=\frac{n}{p(1-p)}.$$

Independence also gives $E[q]=p$ and $\operatorname{Var}(q)=p(1-p)/n$. For fixed interior $p$, the CLT gives $\sqrt n(q-p)/\sqrt{p(1-p)}\Rightarrow N(0,1)$. Replacing $p$ by $q$ yields the Wald interval $q\pm z\sqrt{q(1-q)/n}$, with $z=\Phi^{-1}(0.975)$. Clip both endpoints to $[0,1]$ consistently. Clipping does not alter coverage for interior true $p$, but reduces width.

## 3. Observed Hessian and local geometry

Using total negative log-likelihood $f=-\ell$, define $H(p)=f''(p)=K/p^2+(n-K)/(1-p)^2$. At the interior MLE,

$$H(q)=\frac{nq}{q^2}+\frac{n(1-q)}{(1-q)^2}=\frac{n}{q(1-q)}.$$

Taylor expansion gives $f(q+d)=f(q)+\frac12H(q)d^2+O(d^3)$ locally. The standard quadratic likelihood interval uses $2[f(q+d)-f(q)]\approx H(q)d^2\le z^2$, or $q\pm zH(q)^{-1/2}$. This equals Wald exactly, not a distinct statistical estimator. For mean negative log-likelihood use $nH_{mean}$ before inversion. At boundary MLEs the regular quadratic derivation fails; the benchmark explicitly uses the degenerate Wald limit, not a claim that the observed derivative there is infinite.

## 4. Wilson score inversion

Invert the score test at each candidate $p$: $(q-p)^2\le z^2p(1-p)/n$. Expand and collect terms:

$$ (n+z^2)p^2-(2nq+z^2)p+nq^2\le0.$$

The quadratic formula yields center $c=(q+z^2/(2n))/(1+z^2/n)$ and half-width $h=z\sqrt{q(1-q)/n+z^2/(4n^2)}/(1+z^2/n)$. The interval is $[c-h,c+h]$. Unlike Wald, its upper endpoint for $K=0$ is $z^2/(n+z^2)>0$.

## 5. Nonparametric percentile bootstrap

Conditioned on the observed binary sample, its empirical distribution gives probability $q$ to value 1. Draw $n$ observations independently with replacement. Therefore $K^*\mid K\sim\operatorname{Binomial}(n,q)$ and $q^*=K^*/n$. With $B$ resamples use empirical inverse-CDF quantiles at 0.025 and 0.975. The infinite-resample reference is $[F^{-1}_{n,q}(.025)/n,F^{-1}_{n,q}(.975)/n]$. At $q=0$ or 1 both quantiles are identical: the empirical distribution cannot represent unobserved outcomes.

## 6. Logit-coordinate curvature extension

Let $\eta=\log(p/(1-p))$, $p=\sigma(\eta)$ and $dp/d\eta=p(1-p)$. The NLL is $f(\eta)=n\log(1+e^\eta)-K\eta$, so $f'=np-K$ and $f''=np(1-p)$. At an interior MLE, the interval in logit coordinates is $\hat\eta\pm z/\sqrt{nq(1-q)}$. Apply sigmoid to both endpoints to obtain an asymmetric probability interval. The delta method recovers Wald to first order, but the transformed finite interval differs. At boundary counts the logit MLE is nonfinite; this study adopts the degenerate endpoint convention and quantifies its frequency. This is an exploratory parameterization comparison, not a guaranteed improvement.

## 7. Coverage and width

For intervals $[L_r,U_r]$ across $R$ independent repeated samples, $\widehat C=R^{-1}\sum_r\mathbf1\{L_r\le p\le U_r\}$ and $\widehat W=R^{-1}\sum_r(U_r-L_r)$. The Monte Carlo standard error for coverage is $\sqrt{\widehat C(1-\widehat C)/R}$. At nominal coverage 0.95 and $R=10000$, it is about 0.00218; this is simulation uncertainty, distinct from the confidence interval for $p$.

For deterministic interval rules, exact finite-sample coverage is

$$C_n(p)=\sum_{k=0}^n {n\choose k}p^k(1-p)^{n-k}\mathbf1\{L(k)\le p\le U(k)\}.$$

Replacing the indicator with $U(k)-L(k)$ yields exact mean width. Degenerate-sample probability is $(1-p)^n+p^n$. Any rule collapsing at both endpoints has coverage at most $1-(1-p)^n-p^n$ for interior $p$. Thus more bootstrap replicates cannot repair missing support.
