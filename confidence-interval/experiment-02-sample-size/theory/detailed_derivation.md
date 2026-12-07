# Detailed mathematical derivations — Sample size, coverage and information geometry

This chapter extends Experiment 01 to seven sample sizes. The observed experiment is a scalar Bernoulli study; the multivariate and neural-network sections establish mathematical foundations for subsequent research, not measured findings.

## 1. Bernoulli likelihood, score and maximum likelihood estimation

Let independent observations satisfy $X_i\sim\operatorname{Bernoulli}(p)$ with fixed $0<p<1$. Define $K=\sum_{i=1}^n X_i$, $q=K/n$. Since each observation is either zero or one,

$$
P(X_i=x_i)=p^{x_i}(1-p)^{1-x_i}.
$$

Multiplying the independent probabilities and collecting powers yields

$$
L(p)=\prod_{i=1}^n p^{x_i}(1-p)^{1-x_i}=p^K(1-p)^{n-K}.
$$

Taking logarithms, differentiating and putting terms over a common denominator,

$$
\begin{aligned}
\ell(p)&=K\log p+(n-K)\log(1-p),\\
\ell'(p)&=\frac{K}{p}-\frac{n-K}{1-p}\\
&=\frac{K(1-p)-(n-K)p}{p(1-p)}\\
&=\frac{K-np}{p(1-p)}.
\end{aligned}
$$

Setting the numerator to zero gives $K=np$, so $\hat p=q=K/n$. Differentiating again,

$$
\ell''(p)=-\frac{K}{p^2}-\frac{n-K}{(1-p)^2}<0.
$$

For $0<K<n$, the stationary point is the unique maximum; for $K=0$ or $K=n$, the maximum on the closed probability space is at the corresponding endpoint. Counting the arrangements of successes gives

$$
P(K=k)=\binom nk p^k(1-p)^{n-k}.
$$

## 2. Exact expectation, variance, bias and MSE

Because $X_i^2=X_i$,

$$
E[X_i]=0(1-p)+1p=p,\qquad E[X_i^2]=p.
$$

$$
\operatorname{Var}(X_i)=E[X_i^2]-E[X_i]^2=p-p^2=p(1-p).
$$

By linearity of expectation and independence,

$$
\begin{aligned}
E[q]&=\frac1n\sum_i E[X_i]=p,\\
\operatorname{Var}(q)&=\frac1{n^2}\left[\sum_i\operatorname{Var}(X_i)+2\sum_{i<j}\operatorname{Cov}(X_i,X_j)\right]\\
&=\frac{np(1-p)}{n^2}=\frac{p(1-p)}n.
\end{aligned}
$$

The bias is zero. Expanding the squared error around the estimator expectation gives

$$
\begin{aligned}
E[(q-p)^2]&=E[(q-E[q]+E[q]-p)^2]\\
&=\operatorname{Var}(q)+2(E[q]-p)E[q-E[q]]+(E[q]-p)^2\\
&=\operatorname{Var}(q)+\operatorname{Bias}(q)^2\\
&=\frac{p(1-p)}n.
\end{aligned}
$$

Consequently the sampling standard error is

$$
SE(q)=\sqrt{\frac{p(1-p)}n}.
$$

For $n_2=cn_1$, fixed p, $SE(n_2)/SE(n_1)=1/\sqrt c$. Quadrupling n halves SE; doubling n only reduces it by a factor of $1/\sqrt2$.

## 3. LLN, Chebyshev inequality and CLT

For $\epsilon>0$, Markov's inequality applied to the nonnegative squared error yields

$$
P(|q-p|\ge\epsilon)=P((q-p)^2\ge\epsilon^2)\le\frac{E[(q-p)^2]}{\epsilon^2}=\frac{p(1-p)}{n\epsilon^2}\to0.
$$

This proves consistency in probability. The strong law additionally gives almost-sure convergence. Since the observations are iid with finite positive variance, the central limit theorem gives

$$
\sqrt n(q-p)\Rightarrow N(0,p(1-p)),\qquad Z_n=\frac{q-p}{\sqrt{p(1-p)/n}}\Rightarrow N(0,1).
$$

The continuous mapping theorem yields $q(1-q)\to_p p(1-p)$. For fixed interior p, Slutsky's theorem then gives the studentized statistic

$$
\frac{q-p}{\sqrt{q(1-q)/n}}
=Z_n\sqrt{\frac{p(1-p)}{q(1-q)}}\Rightarrow N(0,1).
$$

The ratio may be assigned an arbitrary finite value at zero-denominator outcomes for this asymptotic statement, since their probability tends to zero for fixed interior p. The argument does not establish uniform normal approximation as p approaches a boundary.

## 4. Fisher information, Cramer–Rao bound and sample complexity

Define the score $U(p)=\ell'(p)$. Its expectation is zero because $E[K]=np$. Using $\operatorname{Var}(K)=np(1-p)$,

$$
\operatorname{Var}(U(p))=\frac{\operatorname{Var}(K)}{p^2(1-p)^2}=\frac n{p(1-p)}.
$$

The expected negative second derivative gives the same information:

$$
\begin{aligned}
I_n(p)&=-E[\ell''(p)]\\
&=\frac{np}{p^2}+\frac{n-np}{(1-p)^2}\\
&=\frac np+\frac n{1-p}\\
&=\frac{n(1-p)+np}{p(1-p)}=\frac n{p(1-p)}.
\end{aligned}
$$

For an unbiased regular estimator T, differentiating $E_p[T]=p$ under the finite sum yields $E[TU]=1$. Because $E[U]=0$, $\operatorname{Cov}(T,U)=1$. Cauchy–Schwarz gives

$$
1\le\operatorname{Var}(T)\operatorname{Var}(U)=\operatorname{Var}(T)I_n(p),
$$

hence

$$
\operatorname{Var}(T)\ge I_n(p)^{-1}=\frac{p(1-p)}n.
$$

The sample proportion attains this bound for interior p. For an interior MLE the observed information also simplifies:

$$
-\ell''(q)=\frac{nq}{q^2}+\frac{n(1-q)}{(1-q)^2}=\frac n{q(1-q)}.
$$

For target absolute standard error s, require $p(1-p)/n\le s^2$, i.e. $n\ge p(1-p)/s^2$. Since $p(1-p)\le1/4$, $n\ge1/(4s^2)$ is a worst-case sufficient bound. For a normal-approximation margin e, the planning formula is $n\ge z^2p(1-p)/e^2$, rounded upward; it is not an exact finite-sample coverage guarantee.

Example: p=0.02, n=100 gives $I_n=100/0.0196=5102.040816$, variance $0.0196/100=0.000196$, SE $0.014$. At n=1000, information is 51020.40816, variance 0.0000196, SE 0.00442719. Absolute information depends on parameterization and should not be interpreted as rare-event relative precision. Indeed,

$$
\frac{SE(q)}p=\sqrt{\frac{1-p}{np}}.
$$

For p=0.02 and n=100 this is 0.7, despite the large numerical Fisher information.

## 5. Wald and Wilson interval derivations

Write $z=\Phi^{-1}(0.975)\approx1.95996398454$. The CLT and plug-in variance motivate the Wald inequality

$$
-z\sqrt{\frac{q(1-q)}n}\le q-p\le z\sqrt{\frac{q(1-q)}n}.
$$

Rearrangement gives raw endpoints $q\pm z\sqrt{q(1-q)/n}$. Unlike Experiment 01, Experiment 02 clips both methods to the legal parameter range, replacing the lower endpoint by its maximum with zero and the upper endpoint by its minimum with one. For interior true p this does not change coverage, but can reduce expected width.

Wilson instead evaluates variance at the candidate probability p and inverts the approximate score test:

$$
\left|\frac{q-p}{\sqrt{p(1-p)/n}}\right|\le z.
$$

Squaring and multiplying by the positive denominator gives

$$
\begin{aligned}
n(q-p)^2&\le z^2p(1-p),\\
nq^2-2nqp+np^2&\le z^2p-z^2p^2,\\
(n+z^2)p^2-(2nq+z^2)p+nq^2&\le0.
\end{aligned}
$$

Set $a=n+z^2$, $b=-(2nq+z^2)$, $c=nq^2$. Expand the discriminant:

$$
\begin{aligned}
\Delta&=b^2-4ac\\
&=4n^2q^2+4nqz^2+z^4-4n^2q^2-4nz^2q^2\\
&=4nz^2q(1-q)+z^4.
\end{aligned}
$$

Because $a>0$, accepted p lie between the roots. Substitute into the quadratic formula, factor the square root and divide numerator and denominator by $2n$:

$$
\boxed{p_\pm=\frac{q+z^2/(2n)\pm z\sqrt{q(1-q)/n+z^2/(4n^2)}}{1+z^2/n}}.
$$

The Wilson half-width remains nonzero at q=0, where its interval is $[0,z^2/(n+z^2)]$. For n=10 this upper endpoint is approximately 0.27753. Wald collapses to [0,0].

## 6. Rare-event regime and the zero-count probability

The exact chance of no successes is $(1-p)^n$. For any interior p the collapsed Wald interval misses p on this event, and likewise at K=n. Therefore

$$
C_W(n,p)\le1-(1-p)^n-p^n.
$$

For p=0.02, n=10 the first term subtracted is $0.98^{10}=0.8170728069$, hence coverage cannot exceed approximately 0.18292719. To make the zero-count probability no larger than $\delta$, solve

$$
(1-p)^n\le\delta\quad\Rightarrow\quad n\log(1-p)\le\log\delta\quad\Rightarrow\quad n\ge\frac{\log\delta}{\log(1-p)}.
$$

The inequality reverses because $\log(1-p)<0$. For p=0.02 and $\delta=0.05$ the minimum integer is 149. This controls one failure event, not total coverage. In the regime $p_n=\lambda/n$, the limit of $(1-\lambda/n)^n$ is $e^{-\lambda}$; the zero-count event does not vanish. This explains why fixed-p asymptotics cannot be used uniformly in rare-event settings.

## 7. Exact coverage, expected width and nonmonotonicity

Let $A_m(k;p)=\mathbf1\{L_m(k)\le p\le U_m(k)\}$. The law of total probability yields

$$
C_m(n,p)=\sum_{k=0}^n\binom nk p^k(1-p)^{n-k}A_m(k;p).
$$

The expected width is

$$
W_m(n,p)=\sum_{k=0}^n\binom nk p^k(1-p)^{n-k}[U_m(k)-L_m(k)].
$$

For Wilson, the score acceptance condition is equivalent to

$$
np-z\sqrt{np(1-p)}\le k\le np+z\sqrt{np(1-p)}.
$$

Thus the accepted integer counts are bounded by ceiling and floor of these expressions, intersected with [0,n]. At p=0.5, n=20 the bounds are approximately 5.617 and 14.383, so k=6 through 14; at n=50 the bounds are approximately 18.070 and 31.930, so k=19 through 31. Consequently,

$$
C_S(20,0.5)=2^{-20}\sum_{k=6}^{14}\binom{20}{k}=0.9586105347,
$$

$$
C_S(50,0.5)=2^{-50}\sum_{k=19}^{31}\binom{50}{k}=0.9350913529.
$$

Increasing n can reduce exact coverage because the integer acceptance region changes discretely. The two values are also observed for Wald in the archived data.

For fixed interior p, both methods' expected widths have leading-order behavior $2z\sqrt{p(1-p)/n}$. Thus a log-log plot of width against n should approach slope -1/2, but the finite-sample widths and boundary clipping introduce departures.

## 8. Monte Carlo estimation and numerical implementation

Given ideal independent binomial draws $K_r$, define $A_r=A_m(K_r;p)$. Since the indicators are Bernoulli with probability $C_m$,

$$
E[\hat C_m]=C_m,\quad\hat C_m=\frac1R\sum_r A_r,\quad
\operatorname{Var}(\hat C_m)=\frac{C_m(1-C_m)}R.
$$

The estimated MCSE is $\sqrt{\hat C_m(1-\hat C_m)/R}$. At coverage 0.95, R=20000 gives $\sqrt{0.95(0.05)/20000}\approx0.0015411$. The actual archived simulation uses a deterministic 32-bit LCG and inverse CDF. These MCSE formulas are ideal-iid reference diagnostics, not rigorous independence guarantees for the LCG.

The binomial probability calculation uses

$$
\log b_k=\log\Gamma(n+1)-\log\Gamma(k+1)-\log\Gamma(n-k+1)+k\log p+(n-k)\log(1-p).
$$

Exponentiate and normalize the masses to mitigate numerical error. Inverse-CDF sampling returns the smallest k with cumulative mass at least u. Shared draws support paired differences $D_r=A_{Sr}-A_{Wr}$ and, under iid replicates, paired standard error $\sqrt{\sum_r(D_r-\bar D)^2/[R(R-1)]}$.

## 9. Multivariate logistic regression: gradient, Hessian and uncertainty

Let $X\in\mathbb R^{n\times d}$, $\eta_i=x_i^T\beta$, $\pi_i=\sigma(\eta_i)$. The summed negative log likelihood is

$$
J(\beta)=\sum_i[\log(1+e^{\eta_i})-y_i\eta_i].
$$

First, $\partial\eta_i/\partial\beta_j=x_{ij}$ and $d\log(1+e^\eta)/d\eta=e^\eta/(1+e^\eta)=\sigma(\eta)$. Applying the chain rule,

$$
\frac{\partial J}{\partial\beta_j}=\sum_i(\pi_i-y_i)x_{ij}.
$$

Differentiate the sigmoid:

$$
\frac{d\sigma}{d\eta}=\frac{e^{-\eta}}{(1+e^{-\eta})^2}=\sigma(\eta)[1-\sigma(\eta)].
$$

Differentiating the gradient,

$$
\frac{\partial^2J}{\partial\beta_j\partial\beta_k}
=\sum_i x_{ij}\frac{\partial\pi_i}{\partial\eta_i}\frac{\partial\eta_i}{\partial\beta_k}
=\sum_i\pi_i(1-\pi_i)x_{ij}x_{ik}.
$$

Thus

$$
\nabla J=X^T(\pi-y),\qquad H=X^T W X,\quad W=\operatorname{diag}(\pi_i(1-\pi_i)).
$$

Conditional on a fixed design, under the correctly specified independent Bernoulli model, the score covariance equals H at the true parameter, since $\operatorname{Cov}(y\mid X)=W$. Regular identifiable fixed-dimensional asymptotics with a finite MLE justify covariance approximation $H(\hat\beta)^{-1}$.

For symmetric positive definite H, write $H=Q\Lambda Q^T$. Since $Q^TQ=I$, $H^{-1}=Q\Lambda^{-1}Q^T$. Therefore along a unit eigenvector $v_j$, approximate variance is $v_j^TH^{-1}v_j=1/\lambda_j$. Marginal coordinate variance is instead $[H^{-1}]_{jj}$.

Worked example:

$$
H=\begin{bmatrix}5&3\\3&5\end{bmatrix},\quad
\det(H-\lambda I)=(5-\lambda)^2-9=0.
$$

The eigenvalues are 8 and 2 with unit eigenvectors $(1,1)^T/\sqrt2$ and $(1,-1)^T/\sqrt2$. The inverse is

$$
H^{-1}=\frac1{25-9}\begin{bmatrix}5&-3\\-3&5\end{bmatrix}
=\begin{bmatrix}0.3125&-0.1875\\-0.1875&0.3125\end{bmatrix}.
$$

Directional SEs are $\sqrt{1/8}=0.35355$ and $\sqrt{1/2}=0.70711$; marginal coordinate SEs are both $\sqrt{0.3125}=0.55902$. A joint asymptotic 95% confidence ellipse uses $(\beta-\hat\beta)^TH(\beta-\hat\beta)\le\chi^2_{d,0.95}$; separate marginal intervals do not constitute a simultaneous 95% region.

## 10. Neural-network curvature and proposed research extension

For a scalar neural logit $f_\theta(x_i)$ let $g_i=\nabla_\theta f_\theta(x_i)$ and $\pi_i=\sigma(f_\theta(x_i))$. The chain rule gives

$$
\nabla_\theta J=\sum_i(\pi_i-y_i)g_i,
$$

$$
\nabla_\theta^2J=\sum_i\left[\pi_i(1-\pi_i)g_ig_i^T+(\pi_i-y_i)\nabla_\theta^2 f_\theta(x_i)\right].
$$

The first term is positive semidefinite; the second need not be. For Gaussian prior precision $\alpha>0$, the negative log posterior is $F(\theta)=J(\theta)+\alpha\|\theta\|^2/2+\mathrm{const}$. Around an interior MAP with zero gradient, the second-order Taylor approximation is

$$
F(\theta)\approx F(\hat\theta)+\tfrac12(\theta-\hat\theta)^T[H(\hat\theta)+\alpha I](\theta-\hat\theta).
$$

If the posterior curvature is positive definite, exponentiating the negative quadratic gives the local Laplace Gaussian covariance $(H+\alpha I)^{-1}$. It is posterior covariance, not automatically a frequentist confidence region.

Under model misspecification, a regular estimator's covariance may instead be approximated by $H^{-1}CH^{-T}$ with summed-loss H and summed per-observation score outer products C. For mean-loss quantities A and B, the corresponding covariance is $A^{-1}BA^{-T}/n$. For fixed predictive logit gradient g, linearization yields predictive logit variance $g^T\Sigma g$. HVPs and Lanczos can estimate selected curvature directions without explicitly forming a full Hessian. High-dimensional nonidentifiability, growing parameter dimension, prior dependence and approximation error remain open issues. No Transformer experiment has been executed in this study.

## References

- Wilson (1927), Probable inference, the law of succession, and statistical inference, JASA 22, 209–212.
- Brown, Cai and DasGupta (2001), Interval estimation for a binomial proportion, Statistical Science 16, 101–133.
- van der Vaart (1998), Asymptotic Statistics, Cambridge University Press.
