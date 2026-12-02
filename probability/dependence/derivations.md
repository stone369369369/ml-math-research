# Derivations

## 1. Log evidence and exact duplication

Let $Y\in\{0,1\}$ and $X_j\mid Y=c\sim\mathrm{Bernoulli}(\theta_{cj})$. Under conditional independence,

$$z(x)=\log\frac{\pi_1}{\pi_0}+\sum_j r_j(x),\qquad r_j=x_j\log\frac{\theta_{1j}}{\theta_{0j}}+(1-x_j)\log\frac{1-\theta_{1j}}{1-\theta_{0j}}.$$

The posterior is $\sigma(z)$. By Bayes' rule, copying a measured feature does not change the true posterior, but an independent likelihood model multiplies its same likelihood factor again. Write $b=\log(\pi_1/\pi_0)$ and $s=\sum_j r_j$. Copying all features $m$ times gives $z_m=b+ms$, not in general $mz$. Only when $b=0$ do all classification decisions remain mathematically unchanged under positive multiplicity. A small estimated imbalance in $b$ can affect borderline observations.

For equal priors, $p_m=\sigma(ms)$. If the true posterior is $q=\sigma(s)$, the expected log loss is $C(m)=\log(1+e^{ms})-qms$, hence

$$C'(m)=s(\sigma(ms)-q),\qquad C''(m)=s^2\sigma(ms)(1-\sigma(ms))\ge0.$$

For $m>1$ and $s\ne0$, $C'(m)>0$. This proves overcounting increases expected NLL in the exact equal-prior model even though it preserves decisions. With $q\in(0,1)$ and $s\ne0$, the expected loss grows without bound as $m\to\infty$.

## 2. Noisy copies and conditional mutual information

Let $X'=X\oplus E$ with $E\sim\mathrm{Bernoulli}(\varepsilon)$ independent of $(X,Y)$. Conditional on $Y=c$, $P(X'=1)=q_c=\varepsilon+(1-2\varepsilon)\theta_c$. The joint positive probability is $\theta_c(1-\varepsilon)$, while the product of marginals is $\theta_c q_c$. Their difference is $(1-2\varepsilon)\theta_c(1-\theta_c)$, which is also the conditional covariance.

The conditional mutual information is $I(X;X'\mid Y)=H(X'\mid Y)-H(X'\mid X,Y)$. With binary entropy $h(p)=-p\log p-(1-p)\log(1-p)$,

$$I(X;X'\mid Y)=\sum_c\pi_c h(q_c)-h(\varepsilon).$$

For the specified $\theta_0=.25,\theta_1=.75$, entropy symmetry reduces this to $h(.25+.5\varepsilon)-h(\varepsilon)$. Units are nats. At zero noise it equals $h(.25)$; at .5 it is zero. Noise copies are redundant for predicting $Y$ once the original $X$ is known: $P(Y\mid X,X')=P(Y\mid X)$ by construction. CMI measures dependence, not predictive calibration itself; no general monotone relationship to ECE follows.

## 3. Estimation error and smoothing

For $S\sim\mathrm{Binomial}(n,\theta)$, $E[S]=n\theta$ and $\mathrm{Var}(S)=n\theta(1-\theta)$. Under a symmetric Beta prior, $\theta\mid S\sim\mathrm{Beta}(S+\alpha,n-S+\alpha)$ and posterior mean $\hat\theta=(S+\alpha)/(n+2\alpha)$. Setting $\alpha=0$ denotes the unsmoothed MLE, not a proper Beta prior.

$$\mathrm{Bias}(\hat\theta)=\frac{\alpha(1-2\theta)}{n+2\alpha},\qquad\mathrm{Var}(\hat\theta)=\frac{n\theta(1-\theta)}{(n+2\alpha)^2}.$$

Expand the square around $E[\hat\theta]$ to obtain $\mathrm{MSE}=\mathrm{Var}+\mathrm{Bias}^2$. Larger $n$ reduces parameter variance, but cannot correct a structurally wrong product likelihood. The simulation separately measures these scalar Bernoulli moments and classifier performance, without confusing parameter MSE with classification error.

## 4. Weighted evidence and two calibration strategies

For fixed likelihood-ratio design $R\in\mathbb R^{n\times d}$, let $z=b+Rw$. With fixed intercept $b$ and real weights $w$, minimize validation BCE plus ridge:

$$J(w)=\frac1n\sum_i[\log(1+e^{z_i})-y_i z_i]+\frac\lambda2\|w\|^2.$$

Since $\partial J/\partial z_i=(p_i-y_i)/n$ and $\partial z_i/\partial w=r_i$, we get

$$\nabla_wJ=R^T(p-y)/n+\lambda w,\quad H=R^T\mathrm{diag}(p_i(1-p_i))R/n+\lambda I.$$

Newton uses $w_{k+1}=w_k-\eta H^{-1}\nabla J$ (implemented by solving a linear system). Backtracking ensures descent. Fixed $\lambda=.01$ makes this objective strongly convex and the minimizer unique. Weights may be negative; the objective is a discriminative calibration layer, not a normalized generative likelihood model.

Temperature scaling uses $z/T$ with $T>0$. If $T=e^\tau$, then $u=z/T$, $\partial u/\partial\tau=-u$, and $\partial L/\partial\tau=\frac1n\sum_i(y_i-p_i)u_i$. A positive temperature preserves hard predictions. It cannot selectively downweight particular features; if every feature is repeated equally and $b=0$, $T=m$ cancels the redundancy exactly. An alternative oracle divides the evidence sum by $m$ but leaves the prior unchanged.

## 5. Hessian geometry and identifiability

For any $v$, $v^THv=\sum_i p_i(1-p_i)(r_i^Tv)^2/n+\lambda\|v\|^2\ge0$. At finite logits with $\lambda=0$, the null space equals that of $R$. Exact duplicate columns produce a nontrivial null space: adding opposite weight increments to copies leaves the logits unchanged. At $w=0,b=0$, $H=R^TR/(4n)$; its spectrum is determined by squared singular values of $R$, scaled by $1/(4n)$. This isolates the geometry of evidence features from changes in fitted probabilities. At a fixed point, ridge shifts every eigenvalue by $\lambda$. If $H$ is positive definite, $\kappa(H)=\lambda_{\max}/\lambda_{\min}$; singular Hessians have infinite condition number, recorded as null rather than an arbitrary finite value. In the noise-copy model at $\varepsilon=.5$, the copy carries no class information; its fitted likelihood-ratio column can be near zero despite statistical independence. Thus weaker feature dependence need not imply better conditioning.
