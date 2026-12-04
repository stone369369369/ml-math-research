# Lecture 1 problem set: Maximum Likelihood Estimation

Twelve classic problems, three for each of the four levels. Every number below is recomputed by [`solutions.py`](solutions.py) (Levels 1–3) or [`research.py`](research.py) (Level 4), and checked independently by [`test_exercises.py`](test_exercises.py). Chinese version: [problems_zh.md](problems_zh.md).

| Level | Competency | Problems |
|---|---|---|
| 1 | Mathematical understanding | 1.1 Likelihood is not a probability · 1.2 Poisson and invariance · 1.3 Uniform: a boundary maximum |
| 2 | Mathematical derivation | 2.1 Gaussian MLE and its bias · 2.2 Exponential MLE, bias and Fisher information · 2.3 Least squares as Gaussian MLE |
| 3 | Algorithm implementation | 3.1 Logistic regression by Newton/IRLS · 3.2 EM for a Gaussian mixture · 3.3 Gamma MLE with a hand-written digamma |
| 4 | Research and innovation | R1 Separable data and implicit bias · R2 The MSE-optimal variance divisor · R3 Misspecification and sandwich intervals |

Try each problem before opening the answer.

---

## Level 1: Mathematical understanding

### 1.1 Likelihood is not a probability

A coin shows 7 heads in 10 independent flips.
(a) Write $L(p)$ and evaluate $L(0.5)$ and $L(0.7)$. (b) What does the ratio $L(0.7)/L(0.5)$ mean? (c) Compute $\int_0^1 L(p)\,dp$. Is $L$ a density over $p$?

<details><summary>Answer</summary>

(a) $L(p)=p^7(1-p)^3$ (the factor $\binom{10}{7}=120$ does not depend on $p$ and can be dropped). $L(0.5)=2^{-10}\approx 9.766\times10^{-4}$, $L(0.7)=0.7^7\,0.3^3\approx 2.224\times10^{-3}$.

(b) The ratio is $\approx 2.277$: the observed data are about 2.3 times more probable under $p=0.7$ than under $p=0.5$. Only ratios of likelihoods are meaningful, not their absolute size.

(c) $\int_0^1 p^7(1-p)^3dp = B(8,4)=\dfrac{7!\,3!}{11!}=\dfrac1{1320}\approx 7.58\times10^{-4}\neq 1.$ So $L$ is not a probability density over $p$. Normalising it requires a prior, which is the step from MLE to Bayesian and MAP estimation (Lecture 2). The maximiser is $\hat p=0.7$ (confirmed by grid search).
</details>

### 1.2 Poisson MLE and invariance

The numbers of emails arriving in five one-minute windows are $2,3,1,4,0$, modelled as i.i.d. Poisson($\lambda$).
(a) Find $\hat\lambda$. (b) Estimate $P(X=0)$, the probability that a minute has no emails.

<details><summary>Answer</summary>

(a) $\ell(\lambda)=\sum_i x_i\log\lambda-n\lambda-\sum_i\log x_i!$, so $\ell'(\lambda)=\sum_i x_i/\lambda-n=0$ gives $\hat\lambda=\bar x=2$. Since $\ell''=-\sum x_i/\lambda^2<0$, this is a maximum.

(b) By invariance, the MLE of $g(\lambda)=e^{-\lambda}$ is $g(\hat\lambda)=e^{-2}\approx 0.1353$. Invariance does not preserve unbiasedness: $E[e^{-\bar X}]=\exp\{n\lambda(e^{-1/n}-1)\}\neq e^{-\lambda}$.
</details>

### 1.3 Uniform(0, θ): when the derivative is never zero

Observations: $0.8, 2.3, 1.7, 3.1$ from Uniform$(0,\theta)$.
(a) Find $\hat\theta$. (b) Why does "set the derivative to zero" fail? (c) Is $\hat\theta$ unbiased?

<details><summary>Answer</summary>

(a) $L(\theta)=\theta^{-n}\,\mathbf 1\{\theta\ge x_{(n)}\}$. It is zero for $\theta<\max x_i$ and strictly decreasing after, so $\hat\theta=x_{(n)}=3.1$.

(b) $\frac{d}{d\theta}\theta^{-n}=-n\theta^{-n-1}<0$ is never zero. The maximum lies on the boundary of the parameter set allowed by the data, because the support depends on $\theta$. This violates the regularity conditions behind asymptotic normality: $\hat\theta$ converges at rate $1/n$, not $1/\sqrt n$.

(c) $P(X_{(n)}\le t)=(t/\theta)^n$, so $E[X_{(n)}]=\int_0^\theta t\,n t^{n-1}\theta^{-n}dt=\frac{n}{n+1}\theta$. The MLE is biased low, and $\frac{n+1}{n}x_{(n)}=3.875$ is unbiased. Monte Carlo with $\theta=1,n=4$: $0.8005$ vs. theory $0.8$.
</details>

---

## Level 2: Mathematical derivation

### 2.1 Gaussian MLE and the bias of $\hat\sigma^2$

(a) Derive $\hat\mu,\hat\sigma^2$ for i.i.d. $N(\mu,\sigma^2)$. (b) Prove $E[\hat\sigma^2]=\frac{n-1}{n}\sigma^2$. (c) Evaluate on $1,3,4,8$.

<details><summary>Answer</summary>

(a) $\ell=-\frac n2\log(2\pi\sigma^2)-\frac1{2\sigma^2}\sum_i(x_i-\mu)^2$. $\partial_\mu\ell=\sigma^{-2}\sum_i(x_i-\mu)=0\Rightarrow\hat\mu=\bar x$. $\partial_{\sigma^2}\ell=-\frac n{2\sigma^2}+\frac{1}{2\sigma^4}\sum_i(x_i-\mu)^2=0\Rightarrow \hat\sigma^2=\frac1n\sum_i(x_i-\bar x)^2$.

(b) Add and subtract $\mu$: $\sum_i(x_i-\bar x)^2=\sum_i(x_i-\mu)^2-n(\bar x-\mu)^2$. Taking expectations, $n\sigma^2-n\cdot\frac{\sigma^2}{n}=(n-1)\sigma^2$. Dividing by $n$ gives the claim. One degree of freedom is spent estimating $\mu$.

(c) $\hat\mu=4$, $\sum(x_i-\bar x)^2=9+1+0+16=26$, $\hat\sigma^2=6.5$ (the unbiased estimate is $26/3\approx8.667$). Monte Carlo with $n=5,\sigma^2=4$: $E[\hat\sigma^2]\approx3.207$ vs. theory $3.2$.
</details>

### 2.2 Exponential MLE: bias and Fisher information

For i.i.d. $f(x)=\lambda e^{-\lambda x}$:
(a) Derive $\hat\lambda$ and evaluate it on $0.5,1.5,2.0,0.2,0.8$. (b) Show $E[\hat\lambda]=\frac{n}{n-1}\lambda$. (c) Compute the Fisher information and the asymptotic variance.

<details><summary>Answer</summary>

(a) $\ell=n\log\lambda-\lambda\sum x_i$, $\ell'=n/\lambda-\sum x_i=0\Rightarrow\hat\lambda=1/\bar x$. Here $\bar x=1$, so $\hat\lambda=1$.

(b) $S=\sum X_i\sim\text{Gamma}(n,\text{rate }\lambda)$, and $E[1/S]=\int_0^\infty s^{-1}\frac{\lambda^n s^{n-1}e^{-\lambda s}}{\Gamma(n)}ds=\frac{\lambda\,\Gamma(n-1)}{\Gamma(n)}=\frac{\lambda}{n-1}$. Hence $E[\hat\lambda]=nE[1/S]=\frac{n}{n-1}\lambda$, and $(n-1)/S$ is unbiased. Monte Carlo ($n=5,\lambda=2$): $2.5002$ vs. $2.5$.

(c) $-\partial_\lambda^2\log f=1/\lambda^2$, so $I(\lambda)=1/\lambda^2$ per observation. Asymptotic normality gives $\hat\lambda\approx N(\lambda,\lambda^2/n)$. This is the Cramér–Rao bound, previewing Lecture 8.
</details>

### 2.3 Least squares is the Gaussian MLE

Model: $y=Xw+\varepsilon$, $\varepsilon\sim N(0,\sigma^2I)$.
(a) Derive $\hat w$ and $\hat\sigma^2$. (b) Fit $x=(0,1,2,3)$, $y=(1,3,5,6)$ with an intercept.

<details><summary>Answer</summary>

(a) $\ell=-\frac n2\log(2\pi\sigma^2)-\frac{1}{2\sigma^2}\|y-Xw\|^2$. For any $\sigma^2$, maximising over $w$ minimises the squared error. $\nabla_w=\sigma^{-2}X^\top(y-Xw)=0$ gives the normal equations, so $\hat w=(X^\top X)^{-1}X^\top y$. The residual is orthogonal to the column space of $X$. Then $\hat\sigma^2=\text{RSS}/n$, which is biased; $\text{RSS}/(n-p)$ is unbiased.

(b) $\hat w=(1.2,\,1.7)$. Residuals are $(-0.2,0.1,0.4,-0.3)$, $\text{RSS}=0.30$, $\hat\sigma^2=0.075$, and the unbiased estimate is $0.15$. The choice of loss encodes a noise model: Laplace noise would give least absolute deviations instead.
</details>

---

## Level 3: Algorithm implementation (NumPy from scratch, verified independently)

### 3.1 Logistic regression by Newton's method (IRLS)

Derive the gradient and Hessian of the logistic NLL. Implement Newton's method and report standard errors. Check against finite differences, SciPy BFGS, scikit-learn and PyTorch autograd.

<details><summary>Answer</summary>

With $p=\sigma(Xw)$: $\nabla=X^\top(p-y)$, $H=X^\top SX$, $S=\text{diag}(p_i(1-p_i))$. The Newton step $w\leftarrow w-H^{-1}\nabla$ can be rewritten as weighted least squares $w\leftarrow(X^\top SX)^{-1}X^\top S z$ with working response $z=Xw+S^{-1}(y-p)$. That is the name *iteratively reweighted least squares*. Standard errors are $\sqrt{\text{diag}(H^{-1})}$ at $\hat w$.

On 500 simulated points with $w^*=(-0.5,2,-1)$: $\hat w=(-0.418,\,2.061,\,-1.169)$, SE $=(0.124,\,0.199,\,0.149)$. Each true coefficient lies within 2 SE. Newton converged in **7 iterations**, and the largest gradient error against central finite differences was $2.8\times10^{-8}$. The tests confirm agreement with BFGS and scikit-learn to $10^{-4}$. The PyTorch gradient and Hessian test runs when torch is installed.
</details>

### 3.2 EM for a two-component Gaussian mixture

$p(x)=\pi N(x;\mu_1,\sigma_1^2)+(1-\pi)N(x;\mu_2,\sigma_2^2)$ has no closed-form MLE. (a) Derive the EM updates. (b) Prove that the log-likelihood never decreases. (c) Implement and verify.

<details><summary>Answer</summary>

(a) E-step: $r_{ik}=\dfrac{\pi_kN(x_i;\mu_k,\sigma_k^2)}{\sum_j\pi_jN(x_i;\mu_j,\sigma_j^2)}$. M-step, a weighted MLE with $N_k=\sum_i r_{ik}$: $\pi_k=N_k/n$, $\mu_k=\sum_i r_{ik}x_i/N_k$, $\sigma_k^2=\sum_i r_{ik}(x_i-\mu_k)^2/N_k$.

(b) For any distribution $q_i$ over components, Jensen gives $\ell(\theta)\ge\sum_i\sum_k q_{ik}\log\frac{p(x_i,k\mid\theta)}{q_{ik}}=:F(q,\theta)$, with equality when $q_i=p(k\mid x_i,\theta)$. The E-step makes the bound tight at $\theta_t$ and the M-step maximises it, so $\ell(\theta_{t+1})\ge F(q^{(t)},\theta_{t+1})\ge F(q^{(t)},\theta_t)=\ell(\theta_t)$.

(c) 1,000 points from $0.3N(-2,0.5^2)+0.7N(1.5,1)$. After **20 iterations**: $\pi=(0.313,0.687)$, $\mu=(-2.023,1.564)$, $\sigma^2=(0.241,0.976)$, $\ell=-1788.363$. Every increment was $\ge 0$. The fixed point is a stationary point: the finite-difference gradient is below $10^{-3}$, and so is PyTorch autograd when installed. Its log-likelihood matches scikit-learn's `GaussianMixture` within $10^{-3}$.
</details>

### 3.3 Gamma MLE with a hand-written digamma

For Gamma(shape $\alpha$, rate $\beta$) the score equations involve $\psi=\Gamma'/\Gamma$. Derive a one-dimensional equation for $\alpha$, implement $\psi,\psi'$ from scratch, and solve by Newton's method.

<details><summary>Answer</summary>

$\ell=n\alpha\log\beta-n\log\Gamma(\alpha)+(\alpha-1)\sum\log x_i-\beta\sum x_i$. Setting $\partial_\beta\ell=0$ gives $\beta=\alpha/\bar x$. Substituting (profiling) and setting $\partial_\alpha\ell=0$ gives

$$\log\alpha-\psi(\alpha)=s:=\log\bar x-\overline{\log x}\quad(s>0\text{ by Jensen}).$$

Newton: $\alpha\leftarrow\alpha-\dfrac{\log\alpha-\psi(\alpha)-s}{1/\alpha-\psi'(\alpha)}$, started from Minka's approximation $\alpha_0=\frac{3-s+\sqrt{(s-3)^2+24s}}{12s}$.

$\psi$ and $\psi'$ are built with the recurrences $\psi(x)=\psi(x+1)-1/x$ and $\psi'(x)=\psi'(x+1)+1/x^2$, which shift the argument above 6, followed by their asymptotic series. The maximum error against SciPy is $9\times10^{-12}$ for $\psi$ and $2\times10^{-10}$ for $\psi'$. On 2,000 draws with $(\alpha,\beta)=(2.5,1.5)$: $\hat\alpha=2.567$, $\hat\beta=1.512$, after **4 Newton iterations**. This matches `scipy.stats.gamma.fit` to four decimal places.
</details>

---

## Level 4: Research and innovation

Each study follows *question → hypothesis → derivation → experiment → ablation → limitations*. All use 5 seeds. Raw data are in the CSV files, and summaries are in [`results_level_4.json`](results_level_4.json).

### R1 Separable data: the MLE does not exist, but gradient descent has an implicit bias (paper reproduction)

**Question.** If the classes are linearly separable, what does logistic-regression "MLE" return?

**Derivation.** If $y_i w^\top x_i>0$ for all $i$, then $\text{NLL}(cw)=\sum_i\log(1+e^{-c\,y_iw^\top x_i})\to0$ as $c\to\infty$. The infimum 0 is never attained, so no finite MLE exists.

**Hypothesis** (Soudry et al., *JMLR* 2018). Gradient descent still converges in direction: $w_t=\hat w\log t+O(\log\log t)$, where $\hat w$ is the hard-margin SVM solution. So $\|w_t\|$ grows like $\|\hat w\|\log t$, and $1-\cos(w_t,\hat w)\to0$ slowly.

**Experiment.** 2-D separable data, $n=60$, no intercept, step size 1, $2\times10^5$ steps. $\hat w$ comes from an SLSQP solve of the SVM quadratic program.

| L2 penalty λ | final ‖w‖ | 1 − cos(w, ŵ) at t≈10³ | at t = 2·10⁵ |
|---|---:|---:|---:|
| 0 (pure MLE) | 21.19 (still growing) | 2.4·10⁻⁴ | **4.9·10⁻⁵** |
| 10⁻⁴ | 9.74 | 2.5·10⁻⁴ | 1.7·10⁻⁴ |
| 10⁻³ | 5.77 | 3.4·10⁻⁴ | 3.4·10⁻⁴ |
| 10⁻² | 3.07 | 5.3·10⁻⁴ | 5.3·10⁻⁴ |

With λ = 0, the slope of $\|w_t\|$ against $\log t$ over the last decade is $2.70\pm0.18$. The theory predicts $\|\hat w\|=2.96$. The remaining ~9% gap is consistent with the slowly vanishing $\log\log t$ term but does not prove it. The ablation shows that any L2 penalty restores a finite optimum (the MAP fix, Lecture 2). Weaker penalties give directions closer to max-margin, in line with Rosset, Zhu & Hastie (2004).

![R1](r1_implicit_bias.svg)

**Limitations.** Two dimensions, a wide margin and a fixed step size. Testing $d\gg n$, adaptive optimisers such as Adam (which are known to have a different implicit bias), or deep linear networks is open.

### R2 Which divisor minimises the MSE of a variance estimator?

**Question.** The MLE divides $SS=\sum(x_i-\bar x)^2$ by $n$ and the unbiased estimator divides by $n-1$. Which divisor $D$ minimises $E[(SS/D-\sigma^2)^2]$, and does the answer depend on the data distribution?

**Derivation.** $\text{MSE}(D)=E[SS^2]/D^2-2\sigma^2E[SS]/D+\sigma^4$ is minimised at $D^*=E[SS^2]/(\sigma^2E[SS])$. Use $E[SS]=(n-1)\sigma^2$ and the classical identity $\operatorname{Var}(s^2)=\sigma^4\left(\frac{\kappa}{n}-\frac{n-3}{n(n-1)}\right)$, where $\kappa=\mu_4/\sigma^4$ is the kurtosis. This gives

$$D^*=\frac{n^2-2n+3+(n-1)\kappa}{n},\qquad D^*-n=\frac{(n-1)(\kappa-2)+1}{n}.$$

For Gaussian data ($\kappa=3$), $D^*=n+1$, the textbook result. The MLE divisor $n$ is exactly MSE-optimal when $\kappa=2-\frac1{n-1}$, which is close to the uniform distribution's $\kappa=1.8$. Heavy tails push the optimal divisor well above $n+1$.

**Experiment.** Four distributions × $n\in\{5,10,30\}$, $4\times10^5$ samples per seed:

| distribution (κ) | n | D* theory | D* Monte Carlo | MSE at n−1 | MSE at n (MLE) | MSE at n+1 | MSE at D* |
|---|---:|---:|---:|---:|---:|---:|---:|
| uniform (1.8) | 10 | 9.92 | 9.918 | 0.102 | **0.0927** | 0.101 | 0.0926 |
| Gaussian (3) | 10 | 11.00 | 10.993 | 0.222 | 0.190 | **0.182** | 0.182 |
| t₁₀ (4) | 10 | 11.90 | 11.890 | 0.321 | 0.270 | 0.248 | **0.243** |
| Laplace (6) | 10 | 13.70 | 13.683 | 0.521 | 0.432 | 0.382 | **0.343** |
| Laplace (6) | 5 | 8.40 | 8.393 | 1.098 | 0.743 | 0.599 | **0.524** |

All 12 settings (see [`r2_variance_divisor.csv`](r2_variance_divisor.csv)) agree with theory within 1.2 seed-to-seed standard deviations. The unbiased estimator ($n-1$) has the worst MSE in every setting.

![R2](r2_variance_divisor.svg)

**Limitations and next step.** The formula follows directly from classical moment results; it is a derivation exercise, not a new theorem. $D^*$ requires the unknown $\kappa$. Whether a plug-in $\hat\kappa$ still improves MSE at small $n$ is an open, testable hypothesis.

### R3 Misspecified MLE: inverse-Fisher vs. sandwich confidence intervals

**Question.** If the model is wrong, what does the MLE estimate, and are its standard errors still valid?

**Derivation.** Fit Exponential($\lambda$) to data that are actually Gamma(shape $k$, rate 1). $\hat\lambda=1/\bar x\to\lambda^*=1/E[X]=1/k$, the KL-closest exponential (Lecture 1, §2.5). The model-based variance is $I(\lambda)^{-1}/n=\lambda^2/n$. The true asymptotic variance is the sandwich $A^{-1}BA^{-1}/n$ with $A=E[-\ell'']=1/\lambda^2$ and $B=\operatorname{Var}(\ell')=\operatorname{Var}(X)$, which gives $\lambda^4\operatorname{Var}(X)/n$. Because $\operatorname{CV}^2=1/k$, the naive 95% interval has asymptotic coverage $2\Phi(1.96\sqrt k)-1$. **Prediction:** 0.834 for $k=0.5$, 0.95 for $k=1$, 0.994 for $k=2$.

**Experiment.** 20,000 replications × 5 seeds:

| k | n | inverse-Fisher coverage | sandwich coverage | theory (naive, n→∞) |
|---:|---:|---:|---:|---:|
| 0.5 | 20 | 0.846 | 0.922 | 0.834 |
| 0.5 | 1000 | **0.835** | **0.950** | 0.834 |
| 1 (correct model) | 20 | **0.952** | 0.926 | 0.950 |
| 1 (correct model) | 1000 | 0.950 | 0.949 | 0.950 |
| 2 | 1000 | 0.995 | 0.950 | 0.994 |
| 4 | 1000 | 0.9999 | 0.950 | 0.9999 |

The prediction is confirmed: model-based intervals are too narrow when the data are over-dispersed ($k<1$) and too wide when under-dispersed. The sandwich interval is robust as $n$ grows. **Negative result:** at $n=20$ the sandwich interval under-covers (≈0.92–0.93), even when the model is correct. Robustness costs small-sample accuracy.

![R3](r3_misspecification.svg)

**Next step.** Compare with bootstrap percentile and BCa intervals (Lecture 7) at small $n$.

---

### References
- Fisher, R. A. (1922). On the mathematical foundations of theoretical statistics. *Phil. Trans. R. Soc. A*.
- Dempster, Laird & Rubin (1977). Maximum likelihood from incomplete data via the EM algorithm. *JRSS-B*.
- Minka, T. (2002). Estimating a Gamma distribution. Technical note.
- White, H. (1982). Maximum likelihood estimation of misspecified models. *Econometrica*.
- Rosset, Zhu & Hastie (2004). Margin maximizing loss functions. *NeurIPS*.
- Soudry, Hoffer, Nacson, Gunasekar & Srebro (2018). The implicit bias of gradient descent on separable data. *JMLR*.
