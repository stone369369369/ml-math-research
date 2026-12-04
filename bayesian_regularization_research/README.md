# Adaptive Bayesian Regularization: Bias–Variance Trade-off, Prior Misspecification, and Hessian Spectral Diagnostics

**Research study 04 | Mathematical statistics and machine learning | 2026-12-04**

## Abstract

We investigate Gaussian mean estimation under prior misspecification, derive exact finite-sample bias, variance, and risk for MLE and MAP, and construct a plug-in empirical-Bayes shrinkage estimator. We evaluate 36 sample-size/prior-error conditions with 100,000 independent sample means per condition. The adaptive estimator reduces grid-average and worst-grid normalized risk relative to a fixed-prior MAP baseline, but does not uniformly dominate MLE. A separate experiment trains 120 small nonlinear networks and evaluates whether data-loss Hessian features improve regularization selection using leave-one-seed-out calibration. They do not improve selection in this pilot. The work distinguishes posterior covariance, sampling variance, and local optimization curvature. This is a synthetic, exploratory study, not a peer-reviewed paper or a demonstration of a new state-of-the-art algorithm.

## 1. Questions and hypotheses

H1: Increasing sample size reduces MLE variance and MSE in the stated iid Gaussian model.
H2: A sufficiently accurate prior can reduce MAP MSE.
H3: Increasing prior misspecification can make fixed-prior MAP worse than MLE.
H4: Data-dependent shrinkage can reduce sensitivity to prior errors and sample size.
H5: Hessian spectral features may add information for regularization selection, but curvature is not prediction variance.

The theoretical background includes the bias–variance framework of Hastie et al., Bayesian evidence/regularization of MacKay, and empirical neural-network Hessian studies of Sagun et al. The experiments here are independent synthetic illustrations, not reproductions of those papers.

## 2. Probability model and notation

Let $X_1,\ldots,X_n\overset{iid}{\sim}\mathcal N(\theta,\sigma^2)$, with fixed unknown $\theta$, known $\sigma^2>0$, and prior $\theta\sim\mathcal N(\mu_0,\tau^2)$ for the Bayesian construction. In frequentist risk calculations, $\theta$ is fixed and expectations are over repeated datasets. Define $v=\sigma^2/n$, $\delta=\mu_0-\theta$, $\bar X=n^{-1}\sum_i X_i$ and $k=\sigma^2/\tau^2$. The prior weight is $a=k/(n+k)=v/(v+\tau^2)$.

### 2.1 Bias–variance identity

For any estimator $T$ with finite second moment and $m=E_\theta[T]$,

$$
\begin{aligned}
R_\theta(T)&=E_\theta[(T-\theta)^2]\\
&=E[(T-m+m-\theta)^2]\\
&=E[(T-m)^2]+2(m-\theta)E[T-m]+(m-\theta)^2\\
&=\operatorname{Var}_\theta(T)+\operatorname{Bias}_\theta(T)^2.
\end{aligned}
$$

The cross term vanishes because $E[T-m]=0$. This is parameter-estimation risk. For independent new noisy observations, $E[(X_{\rm new}-T)^2]=\sigma^2+R_\theta(T)$.

## 3. H1: MLE derivation

The likelihood and log-likelihood are

$$
L(t)=(2\pi\sigma^2)^{-n/2}\exp\left[-\frac{1}{2\sigma^2}\sum_i(X_i-t)^2\right],
$$
$$
\ell(t)=-\frac n2\log(2\pi\sigma^2)-\frac{1}{2\sigma^2}\sum_i(X_i-t)^2.
$$

Differentiate using the chain rule:

$$
\ell'(t)=-\frac1{2\sigma^2}\sum_i2(X_i-t)(-1)=\frac{\sum_i X_i-nt}{\sigma^2}.
$$

Setting $\ell'(t)=0$ yields $T_{\rm MLE}=\bar X$. Since $\ell''(t)=-n/\sigma^2<0$, this is the unique maximizer.

$$
E[\bar X]=\frac1n\sum_i\theta=\theta,\qquad
\operatorname{Var}(\bar X)=\frac1{n^2}\sum_i\sigma^2=\frac{\sigma^2}{n}.
$$

Thus

$$
\boxed{R_{\rm MLE}=\sigma^2/n=v.}
$$

Doubling $n$ halves variance and MSE. The Fisher information is $I_n=n/\sigma^2$, so MLE attains the Cramér–Rao lower bound for unbiased estimators in this model. This exact result is not a blanket theorem for every finite-sample MLE.

## 4. H2 and H3: MAP, risk, and prior-error threshold

Bayes' rule gives the posterior up to a constant independent of $t$:

$$
p(t\mid X)\propto\exp\left[-\frac{\sum_i(X_i-t)^2}{2\sigma^2}-\frac{(t-\mu_0)^2}{2\tau^2}\right].
$$

Using $\sum_i(X_i-t)^2=\sum_i(X_i-\bar X)^2+n(t-\bar X)^2$, minimize

$$
Q(t)=\frac{n}{2\sigma^2}(t-\bar X)^2+\frac{(t-\mu_0)^2}{2\tau^2}.
$$

Differentiate and solve:

$$
Q'(t)=\frac{n}{\sigma^2}(t-\bar X)+\frac{t-\mu_0}{\tau^2}=0,
$$
$$
\left(\frac{n}{\sigma^2}+\frac1{\tau^2}\right)t=\frac{n\bar X}{\sigma^2}+\frac{\mu_0}{\tau^2}.
$$
$$
\boxed{T_{\rm MAP}=\frac{n\bar X+k\mu_0}{n+k}=(1-a)\bar X+a\mu_0.}
$$

$Q''=n/\sigma^2+1/\tau^2>0$. Completing the square shows that this is also the Gaussian posterior mean and that the posterior variance equals $(n/\sigma^2+1/\tau^2)^{-1}=(1-a)v$. This posterior variance is **not** the repeated-sampling variance of the MAP estimator.

Substitute $\bar X=\theta+\epsilon$, where $E[\epsilon]=0$ and $E[\epsilon^2]=v$:

$$
T_{\rm MAP}-\theta=(1-a)\epsilon+a\delta.
$$

Taking expectations and variance separately:

$$
\operatorname{Bias}(T_{\rm MAP})=a\delta,\quad
\operatorname{Var}(T_{\rm MAP})=(1-a)^2v.
$$
$$
\boxed{R_{\rm MAP}=(1-a)^2v+a^2\delta^2
=\frac{n\sigma^2+k^2\delta^2}{(n+k)^2}.}
$$

Subtract MLE risk:

$$
\begin{aligned}
R_{\rm MAP}-R_{\rm MLE}
&=(1-2a+a^2)v+a^2\delta^2-v\\
&=a^2(v+\delta^2)-2av\\
&=a^2\left[\delta^2-v(2/a-1)\right].
\end{aligned}
$$

For $a>0$, MAP strictly improves on MLE if and only if

$$
\boxed{\delta^2<v(2/a-1)=2\tau^2+\sigma^2/n.}
$$

Equality gives identical risk; above this threshold MAP is worse. The condition explicitly quantifies H2 and H3. For $\sigma^2=1,\tau^2=0.1,n=10$, the critical absolute prior error is $\sqrt{0.3}\approx0.547723$. If the prior is exact, the risk ratio is $(1-a)^2$; if the prior is arbitrarily wrong, fixed nonzero $a$ has unbounded risk. With fixed $k$, both estimators are consistent as $n\to\infty$ for fixed $\delta$; small sample size alone is not sufficient for MAP to outperform MLE.

## 5. H4: adaptive prior weighting

### 5.1 Oracle optimum (unavailable in practice)

Minimize $R(a)=v(1-a)^2+\delta^2a^2$ on $[0,1]$:

$$
R'(a)=-2v(1-a)+2a\delta^2,\quad R''(a)=2(v+\delta^2)>0.
$$
$$
\boxed{a^*=\frac{v}{v+\delta^2}},\qquad
\boxed{R^*=\frac{v\delta^2}{v+\delta^2}}.
$$

Completing the square yields $R(a)=R^*+(v+\delta^2)(a-a^*)^2$. The oracle uses the unknown true parameter and is only a benchmark among deterministic linear shrinkage weights; it is not a universal lower bound for all estimators.

### 5.2 Empirical-Bayes plug-in method

Because $E[(\bar X-\mu_0)^2]=v+\delta^2$, an unbiased estimator of squared prior discrepancy is $(\bar X-\mu_0)^2-v$. Enforce nonnegativity:

$$
\widehat{\tau^2}=\max\{0,(\bar X-\mu_0)^2-v\},
\quad \hat a=\frac{v}{v+\widehat{\tau^2}},
$$
$$
\boxed{T_{\rm A}=(1-\hat a)\bar X+\hat a\mu_0.}
$$

This rule also follows by maximizing the marginal likelihood $\bar X\mid\tau^2\sim N(\mu_0,v+\tau^2)$. Write $q=v+\tau^2\ge v$ and $d=\bar X-\mu_0$. The negative log marginal likelihood is $\tfrac12\log q+d^2/(2q)+C$. Its derivative is $(q-d^2)/(2q^2)$, negative below $d^2$ and positive above. Hence the constrained optimum is $\hat q=\max(v,d^2)$, giving the same weight. The zero-variance case represents a degenerate point prior (a boundary limit).

When $|d|\le\sqrt v$, the estimate is the prior mean; otherwise $T_{\rm A}=\bar X-v/d$. The adaptive estimator uses the same observations as MLE/MAP and does not use true $\theta$.

### 5.3 Exact risk representation for random weights

One cannot substitute $\hat a$ into the fixed-weight MSE identity and take an expectation without accounting for dependence. Let $Z\sim N(0,1)$ and $h=\delta/\sqrt v$, so $\bar X=\theta+\sqrt v Z$. Then

$$
A(Z)=\frac1{\max(1,(Z-h)^2)},
\quad T_{\rm A}-\theta=\sqrt v[(1-A(Z))Z+A(Z)h].
$$

With $\phi(z)=e^{-z^2/2}/\sqrt{2\pi}$,

$$
R_{\rm A}/v=\int_{-\infty}^{\infty}[(1-A(z))z+A(z)h]^2\phi(z)\,dz.
$$

Equivalently, split the integral over $|z-h|\le1$ (error $h$) and its complement (error $z-1/(z-h)$). This provides an exact one-dimensional expression for numerical quadrature, without an independence assumption. The adaptive rule may increase risk at intermediate discrepancy. H4 is evaluated using mean and maximum normalized risk over a specified grid, not a claim of uniform dominance or minimax optimality.

## 6. H5: curvature, posterior covariance, and prediction variance

Let $f_w$ be a differentiable network, $r_i=f_w(x_i)-y_i$, and $j_i=\nabla_w f_w(x_i)$. Define mean half-squared training loss $L(w)=\frac1{2n}\sum_i r_i^2$ and objective $F_\lambda(w)=L(w)+\lambda\|w\|^2/2$.

By chain and product rules:

$$
\nabla L(w)=\frac1n\sum_i r_i j_i=\frac1nJ^\top r,
$$
$$
\nabla(r_i j_i)=j_i j_i^\top+r_i\nabla^2 f_w(x_i),
$$
$$
\boxed{H_L=\frac1nJ^\top J+\frac1n\sum_i r_i\nabla^2 f_w(x_i).}
$$

The Gauss–Newton term is positive semidefinite; residual curvature can be indefinite. Since $\nabla(\lambda\|w\|^2/2)=\lambda w$,

$$
\boxed{H_{F_\lambda}=H_L+\lambda I.}
$$

For a fixed $w$, each eigenvalue shifts by $\lambda$. Different fitted parameters need not have the same data-loss Hessian, so this is not an across-model spectral guarantee. Using data-loss curvature as a diagnostic avoids the trivial explicit diagonal shift. We measure spectral radius $\rho=\max_j|\eta_j|$ and negative-eigenvalue fraction $\#\{\eta_j<-10^{-8}\}/p$.

### 6.1 Laplace approximation

For known observation variance $s^2$ and Gaussian prior variance $t^2$, the negative log posterior is $U(w)=(n/s^2)L(w)+\|w\|^2/(2t^2)+C$. Therefore $\lambda=s^2/(nt^2)$ gives $U=(n/s^2)F_\lambda+C$. At an isolated interior posterior mode $\hat w$ with positive-definite Hessian, a Taylor expansion gives

$$
U(w)\approx U(\hat w)+\tfrac12(w-\hat w)^\top H_U(w-\hat w).
$$

Comparing with the multivariate normal density yields $\Sigma_{\rm post}\approx H_U^{-1}=(s^2/n)H_{F_\lambda}^{-1}$. Linearizing the output at a new input,

$$
f_w(x_*)\approx f_{\hat w}(x_*)+g_*^\top(w-\hat w),\quad g_*=\nabla_w f_{\hat w}(x_*),
$$
$$
\operatorname{Var}_{\rm post}(f_w(x_*))\approx g_*^\top\Sigma_{\rm post}g_*.
$$

If $H_U=Q\operatorname{diag}(\eta_j)Q^\top$, then this is $\sum_j(q_j^\top g_*)^2/\eta_j$, not an eigenvalue alone. Add observation variance for noisy posterior predictive observations. The approximation requires a valid local mode and positive definiteness; it is not asserted for the finite-step neural fits below.

### 6.2 Frequentist sampling variance

For a fixed-design linear model $y=Xw_0+\epsilon$, $\operatorname{Cov}(\epsilon)=s^2 I$, ridge gives

$$
\hat w=(X^\top X+n\lambda I)^{-1}X^\top y,\quad
\operatorname{Bias}(\hat w)=-n\lambda(X^\top X+n\lambda I)^{-1}w_0,
$$
$$
\operatorname{Cov}(\hat w)=s^2(X^\top X+n\lambda I)^{-1}X^\top X(X^\top X+n\lambda I)^{-1}.
$$

This differs from posterior covariance. More generally, local estimating-equation linearization around the population solution gives $\Delta w\approx-H^{-1}\Delta g$; hence sampling covariance is approximately $H^{-1}\operatorname{Cov}(\Delta g)H^{-\top}$, with suitable regularity and invertibility assumptions. Prediction variance projects this covariance using $g_*$. A Hessian spectrum alone cannot identify the gradient-noise covariance, prediction direction, or bias.

Counterexample: for mean half-squared loss in the scalar Gaussian model, $H_L=1$ at every parameter and every sample size, yet $\operatorname{Var}(\bar X)=\sigma^2/n$. Consequently even identical curvature can correspond to different sampling uncertainty.

## 7. Reproducibility and empirical protocol

Run from this directory:

~~~bash
python -m pip install numpy torch matplotlib
python experiment.py
~~~

Executed locally with Python, NumPy 2.3.5 and PyTorch 2.10.0+cpu. The script produces four CSV files (scalar, neural, prediction_variance, selection) and two PNG plots in results/. Random seeds are fixed. Scalar simulations use the exact sampling distribution of the sample mean, equivalent in law to generating iid Gaussian datasets. Each condition uses 100,000 independent means; the four estimators share the same simulated means for paired comparison. True mean 0, variance 1, fixed prior variance 0.1, prior error grid {0,0.1,0.25,0.5,1,2}, sample sizes {5,10,20,50,100,200}. Symmetry permits nonnegative errors. For squared errors $e_b$, Monte Carlo SE is sample SD of $e_b$ divided by $\sqrt B$. The code reports population-style empirical variance (ddof=0), so empirical bias squared plus variance equals empirical MSE.

For neural diagnostics, fit $f_w(x)=c+\sum_{j=1}^4 a_j\tanh(b_jx+d_j)$ (13 parameters) to $y=\sin(3x)+\epsilon$, $x\sim U[-1,1]$, $\epsilon\sim N(0,0.25^2)$. Use 12 random seeds, training sizes 16 and 64, independent 32-example noisy validation sets, five strengths {0,0.0001,0.001,0.01,0.1}, matched initializations across strengths, 250 full-batch Adam steps at learning rate 0.03. Compute exact Hessians in float64, not a large-model approximation. Risk is noiseless function MSE on a 401-point grid. Empirical prediction variance and squared bias are calculated across the 12 independently generated datasets/initializations at each setting. This variance includes initialization variability.

Selection compares (i) direct validation MSE, (ii) OLS calibration using validation MSE, log10(lambda+1e-5), log2(n), and an intercept, and (iii) the same calibration with log spectral radius and negative-eigenvalue fraction. For each held-out seed, fit calibration on the other 11 seeds only, score its five candidates, and evaluate selected noiseless grid risk. The outcome on held-out seed is never used to choose its strength. Calibration uses known true functions on other seeds, an advantage available only in this simulation; real data would require independent calibration targets. Regret is selected risk minus minimum candidate risk on that seed/size. The latter is an evaluation oracle, never an input to selection. Report means over 24 seed-size pairs. This is exploratory; cross-validation folds overlap, so the paired SE is descriptive rather than a formal significance test.

## 8. Executed results

### 8.1 MLE scaling (prior error zero)

| n | Exact MSE | Monte Carlo MSE |
|---:|---:|---:|
|5|0.200000|0.201308|
|10|0.100000|0.100014|
|20|0.050000|0.049888|
|50|0.020000|0.020272|
|100|0.010000|0.009993|
|200|0.005000|0.004998|

H1 agrees with the exact proof. Across scalar conditions with nonzero Monte Carlo SE, the largest absolute theory-minus-simulation discrepancy divided by MCSE was 2.987, a descriptive check across many comparisons.

### 8.2 Prior sensitivity (n=10)

| Absolute prior error | MLE | Fixed MAP | Adaptive | Oracle |
|---:|---:|---:|---:|---:|
|0|0.100014|0.025003|0.033275|0|
|0.25|0.100673|0.040817|0.069367|0.038583|
|0.5|0.100235|0.087814|0.128937|0.071756|
|1|0.099845|0.275266|0.138266|0.090882|
|2|0.099942|1.023935|0.107957|0.097406|

H2 and H3 are confirmed in this model. For n=10, the fixed MAP threshold is 0.547723, and simulations show the crossover between 0.5 and 1. The exact-prior MAP reduces theoretical MSE by 75% in this setting.

### 8.3 H4: normalized risk across 36 conditions

| Method | Mean MSE/v | Maximum MSE/v |
|---|---:|---:|
|MLE|1.001012|1.013577|
|Fixed MAP|1.960704|10.239350|
|Adaptive|0.916296|1.493909|
|Oracle|0.612744|1.001376|

The adaptive method is substantially more robust than the particular fixed prior across this grid (53.3% lower grid-mean normalized risk and 85.4% lower maximum). It is not uniformly safer than MLE: at n=10, error 0.5, adaptive risk is 0.128937 versus 0.100235 for MLE. The oracle is optimal only within deterministic affine shrinkage for a fixed true discrepancy; finite Monte Carlo error explains a simulated ratio slightly above one. H4 receives conditional empirical support relative to fixed MAP, not general proof. A different distribution or range of prior errors changes the grid average.

### 8.4 H5: incremental spectral feature ablation

| Selector | Mean selected grid MSE | Mean regret |
|---|---:|---:|
|Direct validation|0.030378829|0.000237403|
|Calibrated baseline|0.031296403|0.001154977|
|Baseline + spectral diagnostics|0.031302218|0.001160792|

The spectral selector is slightly worse than the matched baseline: paired mean regret difference +0.000005814, descriptive seed-level SE 0.000005814. Direct validation is better than both calibrated selectors. Therefore the proposed positive incremental benefit in H5 is **not supported by this experiment**. The maximum absolute Hessian-decomposition residual was 2.7131e-15; all 120 objective-Hessian shift checks passed. The largest final objective gradient norm was 0.0125483, so exact stationarity cannot be claimed.

For n=64, at lambda=0, mean data-loss spectral radius is 3.486290 and empirical prediction variance 0.006862. At lambda=0.1, the respective values are 1.708481 and 0.008780. Lower curvature did not imply lower predictive variance in these settings. Strong regularization also raised squared bias from 0.012327 to 0.183842. This empirical contrast is compatible with the theoretical distinction between curvature and predictive variance.

## 9. Conclusions, limitations and further research

H1 is an exact finite-sample theorem for the chosen model; H2 and H3 have an exact necessary-and-sufficient condition. H4 is supported against the specified fixed-prior baseline on a finite grid, with counterexamples against MLE. H5's proposed selection improvement is not observed. The conceptual distinction between curvature and uncertainty is established mathematically, not inferred from an empirical correlation.

Limitations: known noise variance, scalar Gaussian model, one prior family and fixed baseline, synthetic regression, small networks, only 12 seeds, fixed finite training budget, no independent external dataset, no formal confirmatory inference, and calibration using synthetic ground truth. The results do not establish novelty or generalization to Transformers. Future work should compare cross-validated regularization and hierarchical priors, derive adaptive risk via quadrature, test heavier-tailed noise and correlated/high-dimensional features, repeat with independent calibration datasets, investigate gradient-noise covariance and parameterization sensitivity, and scale using HVP/Lanczos with uncertainty quantification. Predefine metrics and independently repeat the exploratory experiment before claiming a general improvement.

## References

1. Hastie, Tibshirani, Friedman (2009). The Elements of Statistical Learning, 2nd ed. https://doi.org/10.1007/978-0-387-84858-7
2. MacKay (1992). Bayesian Interpolation. Neural Computation 4(3), 415–447. https://authors.library.caltech.edu/records/r7qgh-q6g10
3. MacKay (1992). A Practical Bayesian Framework for Backpropagation Networks. Neural Computation 4(3), 448–472. https://authors.library.caltech.edu/records/8n76z-g9k64
4. Sagun et al. (2017). Empirical Analysis of the Hessian of Over-Parametrized Neural Networks. https://arxiv.org/abs/1706.04454
5. Dinh et al. (2017). Sharp Minima Can Generalize For Deep Nets. https://arxiv.org/abs/1703.04933
