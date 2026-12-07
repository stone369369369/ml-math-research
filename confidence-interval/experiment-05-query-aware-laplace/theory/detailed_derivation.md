
# Experiment 05 — Query-Aware Adaptive Low-Rank Laplace Approximation for Transformers

## Perspective 1 — Mathematical Definition

The research target is the latent-logit variance of a local Gaussian posterior over a frozen Transformer's classification head. A likelihood curvature matrix is positive semidefinite; adding positive Gaussian prior precision makes its posterior precision positive definite. Low-rank Laplace keeps the leading curvature directions, while query-aware tail regression learns a scalar covariance for the remaining directions from independent validation queries. The dense Laplace covariance is the numerical reference, not the exact Bayesian posterior.

```math
H=G+\alpha I,\qquad \Sigma=H^{-1},\qquad r_x=g_x^T\Sigma g_x.
```

## Perspective 2 — Symbol Explanation

| Symbol | Meaning |
|---|---|
| $n$ | Number of head-fitting examples |
| $d$ | Number of Bayesian head parameters |
| $X$ | Feature matrix of shape $n\times d$ (including intercept) |
| $\theta$ | Parameter vector |
| $\alpha>0$ | Gaussian prior precision |
| $G$ | Summed negative log-likelihood Hessian |
| $H$ | Posterior precision at MAP |
| $g_x$ | Gradient of the test logit |
| $k$ | Retained rank |
| $m$ | Lanczos iteration budget |

| Additional symbol | Definition |
|---|---|
| $U_k$ | Leading orthonormal curvature directions, shape $d\times k$ |
| $\Lambda_k$ | Diagonal matrix of retained curvature eigenvalues |
| $P_k$ | Orthogonal projector onto the leading subspace |
| $c$ | Scalar covariance on the omitted subspace |
| $\tau$ | Nonnegative tail precision correction |
| $a_i,b_i$ | Leading variance contribution and squared tail projection |
| $r_i$ | Reference latent-logit variance for query i |
| $M$ | Number of validation queries or trace probes, according to context |
| $\epsilon$ | Validation mean relative error tolerance |

## Perspective 3 — Step-by-Step Mathematical Derivation

### 3.1 Bayesian objective, gradient, Hessian and Laplace posterior

For each training example,

```math
z_i=x_i^T\theta,\qquad p_i=\sigma(z_i)=\frac{1}{1+e^{-z_i}}.
```

The likelihood is

```math
p(D\mid\theta)=\prod_{i=1}^{n}p_i^{y_i}(1-p_i)^{1-y_i}.
```

Taking the negative logarithm gives

```math
J(\theta)=-\sum_{i=1}^{n}\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right].
```

Using the Gaussian prior

```math
\theta\sim\mathcal N(0,\alpha^{-1}I_d),
```

its density is

```math
p(\theta)=\left(\frac{\alpha}{2\pi}\right)^{d/2}
\exp\left(-\frac{\alpha}{2}\theta^T\theta\right).
```

Bayes' rule implies

```math
p(\theta\mid D)=\frac{p(D\mid\theta)p(\theta)}{p(D)}.
```

Taking negative logarithms and dropping constants independent of the parameters:

```math
\begin{aligned}
F(\theta)
&=-\log p(D\mid\theta)-\log p(\theta)+C\\
&=J(\theta)+\frac{\alpha}{2}\theta^T\theta+C'.
\end{aligned}
```

Hence the MAP estimator minimizes

```math
\boxed{\theta_{\mathrm{MAP}}=\arg\min_\theta
\left[J(\theta)+\frac{\alpha}{2}\|\theta\|_2^2\right].}
```

#### 3.1.1 Gradient and Hessian from the chain rule

For an individual example, differentiating BCE with respect to its probability gives

```math
\begin{aligned}
\frac{\partial J_i}{\partial p_i}
&=-\frac{y_i}{p_i}+\frac{1-y_i}{1-p_i}\\
&=\frac{-y_i(1-p_i)+(1-y_i)p_i}{p_i(1-p_i)}\\
&=\frac{p_i-y_i}{p_i(1-p_i)}.
\end{aligned}
```

The sigmoid derivative is

```math
\frac{\partial p_i}{\partial z_i}
=\frac{e^{-z_i}}{(1+e^{-z_i})^2}
=p_i(1-p_i).
```

Since $z_i=\sum_j x_{ij}\theta_j$, we have

```math
\frac{\partial z_i}{\partial\theta_j}=x_{ij}.
```

Multiplying the three derivatives,

```math
\begin{aligned}
\frac{\partial J_i}{\partial\theta_j}
&=\frac{\partial J_i}{\partial p_i}
\frac{\partial p_i}{\partial z_i}
\frac{\partial z_i}{\partial\theta_j}\\
&=\frac{p_i-y_i}{p_i(1-p_i)}
p_i(1-p_i)x_{ij}\\
&=(p_i-y_i)x_{ij}.
\end{aligned}
```

Summing and adding the prior derivative gives

```math
\boxed{\nabla F=X^T(p-y)+\alpha\theta.}
```

Differentiate once more:

```math
\begin{aligned}
G_{j\ell}
&=\frac{\partial}{\partial\theta_\ell}
\sum_{i=1}^n(p_i-y_i)x_{ij}\\
&=\sum_{i=1}^n x_{ij}p_i(1-p_i)x_{i\ell}.
\end{aligned}
```

Define $w_i=p_i(1-p_i)$ and $W=\operatorname{diag}(w_1,\ldots,w_n)$. Then

```math
\boxed{G=X^TWX,\qquad H=G+\alpha I_d.}
```

For any nonzero vector $v$,

```math
v^THv=\sum_{i=1}^n w_i(x_i^Tv)^2+\alpha\|v\|_2^2>0.
```

Thus the posterior Hessian of this head is symmetric positive definite (SPD). This property does not automatically extend to the exact Hessian of a nonlinear network.

#### 3.1.2 Laplace approximation

Write $\delta=\theta-\theta_{\mathrm{MAP}}$. The second-order Taylor expansion is

```math
F(\theta_{\mathrm{MAP}}+\delta)
=F(\theta_{\mathrm{MAP}})
+\nabla F(\theta_{\mathrm{MAP}})^T\delta
+\frac12\delta^TH\delta+O(\|\delta\|^3).
```

The MAP gradient vanishes. Substituting into $p(\theta\mid D)\propto e^{-F(\theta)}$ and normalizing the quadratic approximation,

```math
\boxed{
p(\theta\mid D)\approx
\frac{|H|^{1/2}}{(2\pi)^{d/2}}
\exp\left(-\frac12\delta^TH\delta\right)
\quad\text{(density of a Gaussian with covariance }H^{-1}\text{)}.
}
```

### 3.2 Matrix-free Hessian-vector products

#### 3.2.1 Derivation using matrix multiplication

For a vector $v\in\mathbb R^d$,

```math
\begin{aligned}
Hv&=(X^TWX+\alpha I)v\\
&=X^TW(Xv)+\alpha v\\
&=\boxed{X^T(w\odot(Xv))+\alpha v}.
\end{aligned}
```

Here $\odot$ denotes elementwise multiplication. The intermediate dimensions are

```math
\underbrace{v}_{d\times1}
\longrightarrow
\underbrace{Xv}_{n\times1}
\longrightarrow
\underbrace{w\odot(Xv)}_{n\times1}
\longrightarrow
\underbrace{X^T(w\odot(Xv))}_{d\times1}.
```

Each product costs $O(nd)$ for dense stored features, without storing a $d\times d$ curvature matrix.

#### 3.2.2 Derivation using automatic differentiation

Let $s(\theta)=\nabla F(\theta)$ and fix $v$ independently of $\theta$.

```math
s(\theta)^Tv=\sum_{j=1}^d v_j\frac{\partial F}{\partial\theta_j}.
```

Differentiating with respect to coordinate $\theta_i$ gives

```math
\frac{\partial(s^Tv)}{\partial\theta_i}
=\sum_{j=1}^d v_j\frac{\partial^2 F}
{\partial\theta_i\partial\theta_j}.
```

Therefore, for a twice continuously differentiable loss,

```math
\boxed{\nabla_\theta(s^Tv)=Hv.}
```

### 3.3 Lanczos spectral approximation

#### 3.3.1 Krylov subspace

Given a symmetric matrix $G$ and nonzero starting vector $q$,

```math
\mathcal K_m(G,q)=\operatorname{span}\{q,Gq,\ldots,G^{m-1}q\}.
```

Initialize

```math
q_1=\frac{q}{\|q\|_2},\qquad q_0=0,\qquad \beta_0=0.
```

The goal is to construct an orthonormal basis $Q_m=[q_1,\ldots,q_m]$.

#### 3.3.2 Three-term recurrence

Assume the previous vectors satisfy the recurrence. By symmetry, for $i\le j-2$,

```math
q_i^TGq_j=(Gq_i)^Tq_j=0,
```

because $Gq_i$ lies in the span of $q_{i-1},q_i,q_{i+1}$, all orthogonal to $q_j$.

Similarly,

```math
q_{j-1}^TGq_j=(Gq_{j-1})^Tq_j=\beta_{j-1}.
```

Remove the previous component:

```math
z_j=Gq_j-\beta_{j-1}q_{j-1}.
```

Project onto the current basis vector:

```math
a_j=q_j^Tz_j.
```

Subtract the current component and normalize:

```math
\begin{aligned}
r_j&=z_j-a_jq_j,\\
\beta_j&=\|r_j\|_2,\\
q_{j+1}&=\frac{r_j}{\beta_j}.
\end{aligned}
```

If $\beta_j=0$, the subspace is invariant and the recurrence terminates. Rearranging yields

```math
\boxed{Gq_j=\beta_{j-1}q_{j-1}+a_jq_j+\beta_jq_{j+1}.}
```

#### 3.3.3 Tridiagonal projection

Collect the recurrence column by column:

```math
GQ_m=Q_mT_m+\beta_mq_{m+1}e_m^T,
```

where

```math
T_m=\begin{bmatrix}
a_1&\beta_1&0&\cdots&0\\
\beta_1&a_2&\beta_2&\ddots&\vdots\\
0&\beta_2&a_3&\ddots&0\\
\vdots&\ddots&\ddots&\ddots&\beta_{m-1}\\
0&\cdots&0&\beta_{m-1}&a_m
\end{bmatrix}.
```

Multiplying on the left by $Q_m^T$ gives

```math
Q_m^TGQ_m=T_m,
```

using $Q_m^TQ_m=I$ and $Q_m^Tq_{m+1}=0$.

Solve the smaller eigenproblem

```math
T_mv_i=\widehat\lambda_i v_i.
```

The Ritz vector in the original space is

```math
\boxed{\widehat u_i=Q_mv_i.}
```

#### 3.3.4 Ritz residual

```math
\begin{aligned}
G\widehat u_i-\widehat\lambda_i\widehat u_i
&=GQ_mv_i-\widehat\lambda_iQ_mv_i\\
&=Q_m(T_mv_i-\widehat\lambda_iv_i)
+\beta_mq_{m+1}e_m^Tv_i\\
&=\beta_mq_{m+1}e_m^Tv_i.
\end{aligned}
```

Taking norms:

```math
\boxed{\|G\widehat u_i-\widehat\lambda_i\widehat u_i\|_2
=|\beta_m e_m^Tv_i|.}
```

This is an exact-arithmetic identity. In floating-point arithmetic, directly checking the residual is prudent. The experiment uses two-pass reorthogonalization, stops on breakdown, retains leading Ritz values clipped to nonnegative values, and does not log individual residuals.

### 3.4 Hutchinson trace estimation

#### 3.4.1 Rademacher random vectors

Let $z_i$ be independent random variables with

```math
\Pr(z_i=1)=\Pr(z_i=-1)=\frac12.
```

Then

```math
\mathbb E[z_i]=0,\qquad
\mathbb E[z_i^2]=1,\qquad
\mathbb E[z_iz_j]=0\quad(i\ne j).
```

Consequently,

```math
\mathbb E[zz^T]=I.
```

#### 3.4.2 Derivation of unbiasedness

Expand the quadratic form:

```math
z^TGz=\sum_{i=1}^d\sum_{j=1}^dG_{ij}z_iz_j.
```

Taking expectations,

```math
\begin{aligned}
\mathbb E[z^TGz]
&=\sum_{i=1}^d\sum_{j=1}^dG_{ij}\mathbb E[z_iz_j]\\
&=\sum_{i=1}^dG_{ii}\\
&=\boxed{\operatorname{tr}(G)}.
\end{aligned}
```

For $M$ independent probes,

```math
\boxed{\widehat t=\frac1M\sum_{s=1}^M z_s^TGz_s.}
```

#### 3.4.3 Variance derivation

Using symmetry of $G$ and $z_i^2=1$,

```math
z^TGz=\operatorname{tr}(G)+2\sum_{i<j}G_{ij}z_iz_j.
```

Products indexed by distinct unordered pairs have zero covariance, since at least one independent zero-mean factor appears only once. Thus

```math
\begin{aligned}
\operatorname{Var}(z^TGz)
&=4\sum_{i<j}G_{ij}^2\mathbb E[z_i^2z_j^2]\\
&=4\sum_{i<j}G_{ij}^2.
\end{aligned}
```

By independence of probes,

```math
\boxed{\operatorname{Var}(\widehat t)=\frac4M\sum_{i<j}G_{ij}^2.}
```

### 3.5 Posterior spectral tail estimation

The trace is the sum of eigenvalues:

```math
\operatorname{tr}(G)=\sum_{j=1}^k\lambda_j+\sum_{j=k+1}^d\lambda_j.
```

Thus the mean omitted curvature is

```math
\tau_{\mathrm{trace}}=\frac{\operatorname{tr}(G)-\sum_{j=1}^k\lambda_j}{d-k}.
```

For the estimated trace and Ritz values, the implementation clips the result to be nonnegative:

```math
\boxed{\widehat\tau_{\mathrm{trace}}
=\max\left(0,\frac{\widehat t-\sum_{j=1}^k\widehat\lambda_j}{d-k}\right).}
```

Using the eigenvalues $30,15,8,4,2,1$ with $k=2$,

```math
\tau_{\mathrm{trace}}=\frac{60-45}{4}=3.75.
```

For $\alpha=1$, the corresponding constant tail variance is

```math
c_{\mathrm{trace}}=\frac1{1+3.75}=\frac4{19}\approx0.210526.
```

The actual mean omitted variance is

```math
\frac14\left(\frac19+\frac15+\frac13+\frac12\right)
=\frac{103}{360}\approx0.286111.
```

The two are different because $f(\lambda)=1/(\alpha+\lambda)$ is strictly convex:

```math
f''(\lambda)=\frac2{(\alpha+\lambda)^3}>0.
```

Jensen's inequality implies, for exact omitted eigenvalues,

```math
\frac1{\alpha+\overline\lambda}
\le\frac1{d-k}\sum_{j=k+1}^d\frac1{\alpha+\lambda_j}.
```

Hence matching the arithmetic mean of curvature need not match average covariance, let alone a specific predictive direction. Noisy trace subtraction can introduce additional error.

### 3.6 Conjugate Gradient solver

#### 3.6.1 From predictive variance to an optimization problem

For a test-logit gradient $g$, define

```math
s^2=g^TH^{-1}g.
```

Solve $Hu=g$ instead of computing the inverse. Consider

```math
f(u)=\frac12u^THu-g^Tu.
```

Because $H$ is symmetric,

```math
\nabla f(u)=Hu-g.
```

At the unique minimizer (since $H$ is SPD),

```math
Hu=g\quad\Longrightarrow\quad u=H^{-1}g.
```

Therefore

```math
\boxed{s^2=g^Tu.}
```

#### 3.6.2 Derivation of the step size

Initialize $u_0=0$, $r_0=g-Hu_0=g$, $p_0=r_0$.

For a step $\eta$ along $p_t$,

```math
\begin{aligned}
f(u_t+\eta p_t)
&=\frac12(u_t+\eta p_t)^TH(u_t+\eta p_t)-g^T(u_t+\eta p_t)\\
&=f(u_t)+\eta p_t^T(Hu_t-g)+\frac{\eta^2}{2}p_t^THp_t\\
&=f(u_t)-\eta p_t^Tr_t+\frac{\eta^2}{2}p_t^THp_t.
\end{aligned}
```

Set the derivative with respect to $\eta$ equal to zero:

```math
-p_t^Tr_t+\eta p_t^THp_t=0.
```

Using the CG residual orthogonality property $p_t^Tr_t=r_t^Tr_t$,

```math
\boxed{\eta_t=\frac{r_t^Tr_t}{p_t^THp_t}.}
```

#### 3.6.3 Residual and conjugate direction updates

```math
u_{t+1}=u_t+\eta_tp_t.
```

```math
\begin{aligned}
r_{t+1}
&=g-Hu_{t+1}\\
&=g-H(u_t+\eta_tp_t)\\
&=r_t-\eta_tHp_t.
\end{aligned}
```

Require the next search direction to be $H$-conjugate to the previous one:

```math
p_{t+1}=r_{t+1}+\beta_tp_t,\qquad p_{t+1}^THp_t=0.
```

Hence

```math
\beta_t=-\frac{r_{t+1}^THp_t}{p_t^THp_t}.
```

Substitute $Hp_t=(r_t-r_{t+1})/\eta_t$ and use $r_{t+1}^Tr_t=0$:

```math
\begin{aligned}
\beta_t
&=-\frac{r_{t+1}^T(r_t-r_{t+1})}{\eta_t p_t^THp_t}\\
&=\frac{r_{t+1}^Tr_{t+1}}{r_t^Tr_t}.
\end{aligned}
```

Therefore

```math
\boxed{p_{t+1}=r_{t+1}+
\frac{\|r_{t+1}\|_2^2}{\|r_t\|_2^2}p_t.}
```

### 3.7 Query-aware regression

For a frozen encoder feature vector $g_i$ (including the intercept), the latent logit is linear in the Bayesian parameters. Its Laplace variance is

```math
r_i=g_i^TH^{-1}g_i.
```

Use the adaptive covariance:

```math
\begin{aligned}
\widehat r_i
&=g_i^T[U_k(\Lambda_k+\alpha I)^{-1}U_k^T+c(I-U_kU_k^T)]g_i\\
&=\sum_{j=1}^k\frac{(u_j^Tg_i)^2}{\alpha+\lambda_j}
+c\left(\|g_i\|_2^2-\|U_k^Tg_i\|_2^2\right).
\end{aligned}
```

Define

```math
a_i=\sum_{j=1}^k\frac{(u_j^Tg_i)^2}{\alpha+\lambda_j},
\qquad
b_i=\|g_i\|_2^2-\|U_k^Tg_i\|_2^2.
```

Since $P_k$ is an orthogonal projector,

```math
\begin{aligned}
\|(I-P_k)g_i\|_2^2
&=g_i^T(I-P_k)^T(I-P_k)g_i\\
&=g_i^T(I-P_k)g_i=b_i\ge0.
\end{aligned}
```

The prediction is therefore

```math
\boxed{\widehat r_i=a_i+cb_i.}
```

#### 3.7.1 Derive the optimal scalar tail covariance

Given $M$ independent validation queries and CG reference variances, minimize

```math
J(c)=\sum_{i=1}^M(a_i+cb_i-r_i)^2.
```

Expanding each square,

```math
J(c)=\sum_{i=1}^M\left[(a_i-r_i)^2+2cb_i(a_i-r_i)+c^2b_i^2\right].
```

Differentiate:

```math
\begin{aligned}
J'(c)
&=2\sum_{i=1}^M b_i(a_i-r_i)+2c\sum_{i=1}^M b_i^2\\
&=2\sum_{i=1}^M b_i(a_i+cb_i-r_i).
\end{aligned}
```

Set $J'(c)=0$:

```math
c\sum_{i=1}^M b_i^2=\sum_{i=1}^M b_i(r_i-a_i).
```

If at least one $b_i>0$, then

```math
\boxed{c_{\mathrm{LS}}=
\frac{\sum_{i=1}^M b_i(r_i-a_i)}{\sum_{i=1}^M b_i^2}.}
```

The second derivative is positive:

```math
J''(c)=2\sum_{i=1}^M b_i^2>0.
```

Thus this is the unique unconstrained minimizer. The implemented constraint is

```math
\begin{aligned}
c^*&=\operatorname{clip}(c_{\mathrm{LS}},10^{-10},1/\alpha),\\
\boxed{\tau^*&=\frac1{c^*}-\alpha.}
\end{aligned}
```

The pilot uses $\alpha=1$; the clipping interval requires a positive lower bound no larger than $1/\alpha$. When all $b_i=0$, the tail is unidentifiable; the code floors the denominator rather than explicitly flagging this case. This regression minimizes absolute squared errors, not relative errors.

### 3.8 Adaptive rank selection

Candidate ranks in the experiment are

```math
\mathcal R=\{2,4,8,12,16\}.
```

For each rank, fit the scalar $c_k$ using validation reference variances, and then evaluate

```math
E_k=\frac1M\sum_{i=1}^M
\frac{|a_{i,k}+c_kb_{i,k}-r_i|}{r_i}.
```

The pilot chooses the smallest rank satisfying the validation tolerance:

```math
k^*=\begin{cases}
\min\{k\in\mathcal R:E_k\le\epsilon\},&\text{if feasible},\\
\arg\min_{k\in\mathcal R} E_k,&\text{otherwise},
\end{cases}
\qquad\epsilon=0.05.
```

For illustration, suppose validation errors at ranks 2, 4, 8, 12 and 16 are 30%, 15%, 7%, 3%, and 1%. Ranks 12 and 16 satisfy the tolerance, so the chosen rank is 12.

The same validation set is used to fit the tail and select rank in the current pilot. The test set is independent. A future experiment should separate tail fitting and rank selection. Validation tolerance is not a guarantee of test accuracy under distribution shift.

## Perspective 4 — Intermediate Calculations

### 4.1 Matrix-free HVP

Take

```math
X=\begin{bmatrix}1&0\\1&1\\1&2\end{bmatrix},
\quad w=\begin{bmatrix}1/4\\1/4\\1/4\end{bmatrix},
\quad v=\begin{bmatrix}2\\-1\end{bmatrix},
\quad\alpha=1.
```

First,

```math
Xv=\begin{bmatrix}2\\1\\0\end{bmatrix},
\qquad w\odot Xv=\begin{bmatrix}1/2\\1/4\\0\end{bmatrix}.
```

Next,

```math
X^T(w\odot Xv)=
\begin{bmatrix}1&1&1\\0&1&2\end{bmatrix}
\begin{bmatrix}1/2\\1/4\\0\end{bmatrix}
=\begin{bmatrix}3/4\\1/4\end{bmatrix}.
```

Finally,

```math
Hv=\begin{bmatrix}3/4\\1/4\end{bmatrix}
+\begin{bmatrix}2\\-1\end{bmatrix}
=\boxed{\begin{bmatrix}11/4\\-3/4\end{bmatrix}}.
```

### 4.2 Lanczos iteration

Let

```math
G=\begin{bmatrix}4&1\\1&3\end{bmatrix},
\qquad q_1=\begin{bmatrix}1\\0\end{bmatrix}.
```

First iteration:

```math
Gq_1=\begin{bmatrix}4\\1\end{bmatrix},
\qquad a_1=q_1^TGq_1=4.
```

```math
r_1=\begin{bmatrix}4\\1\end{bmatrix}
-4\begin{bmatrix}1\\0\end{bmatrix}
=\begin{bmatrix}0\\1\end{bmatrix}.
```

```math
\beta_1=1,\qquad q_2=\begin{bmatrix}0\\1\end{bmatrix}.
```

Second iteration:

```math
z_2=Gq_2-\beta_1q_1
=\begin{bmatrix}1\\3\end{bmatrix}
-\begin{bmatrix}1\\0\end{bmatrix}
=\begin{bmatrix}0\\3\end{bmatrix}.
```

```math
a_2=3,\qquad r_2=0.
```

Hence

```math
T_2=\begin{bmatrix}4&1\\1&3\end{bmatrix}.
```

Calculate its eigenvalues:

```math
\begin{aligned}
\det(T_2-\lambda I)&=(4-\lambda)(3-\lambda)-1\\
&=\lambda^2-7\lambda+11=0.
\end{aligned}
```

```math
\boxed{\lambda_{1,2}=\frac{7\pm\sqrt5}{2}
\approx4.618034,\;2.381966.}
```

This two-dimensional example reaches the exact eigenvalues because the Krylov subspace spans the whole space. In large dimensions the projected problem is only an approximation.

### 4.3 Trace probes

Use

```math
G=\begin{bmatrix}4&1\\1&3\end{bmatrix},
\quad
z_1=\begin{bmatrix}1\\1\end{bmatrix},
\quad
z_2=\begin{bmatrix}1\\-1\end{bmatrix}.
```

```math
z_1^TGz_1=
\begin{bmatrix}1&1\end{bmatrix}
\begin{bmatrix}5\\4\end{bmatrix}=9.
```

```math
z_2^TGz_2=
\begin{bmatrix}1&-1\end{bmatrix}
\begin{bmatrix}3\\-2\end{bmatrix}=5.
```

```math
\widehat t=\frac{9+5}{2}=7=\operatorname{tr}(G).
```

These two chosen probes illustrate the calculation; arbitrary random probes need not give the exact trace.

## Perspective 5 — Mathematical Proof

### 5.1 Spectral inverse and tail error theorem

Let the symmetric PSD matrix $G$ have eigenvalues sorted in descending order:

```math
G=U\Lambda U^T,\qquad
\lambda_1\ge\cdots\ge\lambda_d\ge0.
```

Since $U^TU=I$, the posterior precision is

```math
H=U(\Lambda+\alpha I)U^T.
```

Multiplying the proposed inverse by $H$ verifies

```math
\begin{aligned}
H\,U(\Lambda+\alpha I)^{-1}U^T
&=U(\Lambda+\alpha I)U^TU(\Lambda+\alpha I)^{-1}U^T\\
&=UU^T=I.
\end{aligned}
```

Therefore

```math
\Sigma_{\mathrm{full}}=H^{-1}
=\sum_{j=1}^d\frac{u_ju_j^T}{\alpha+\lambda_j}.
```

Partition the eigenvectors into leading and omitted subspaces. With $P_k=U_kU_k^T$,

```math
I-P_k=\sum_{j=k+1}^d u_ju_j^T.
```

The prior-tail approximation is

```math
\Sigma_k=U_k(\Lambda_k+\alpha I)^{-1}U_k^T
+\frac1\alpha(I-P_k).
```

Subtract the full covariance:

```math
\begin{aligned}
\Sigma_k-\Sigma_{\mathrm{full}}
&=\sum_{j=k+1}^d
\left(\frac1\alpha-\frac1{\alpha+\lambda_j}\right)u_ju_j^T\\
&=\sum_{j=k+1}^d
\frac{\lambda_j}{\alpha(\alpha+\lambda_j)}u_ju_j^T
\succeq0.
\end{aligned}
```

This positive-semidefinite excess holds for an exact invariant leading subspace; it is not a general guarantee for arbitrary approximate Ritz vectors.

#### 5.1.1 Proposed scalar tail correction

Introduce $\tau\ge0$ and $c=(\alpha+\tau)^{-1}$:

```math
\boxed{
\Sigma_{\mathrm{adaptive}}
=U_k(\Lambda_k+\alpha I)^{-1}U_k^T
+c(I-P_k).
}
```

For every omitted eigenvector $u_j$, the signed variance error is

```math
e_j=c-\frac1{\alpha+\lambda_j}
=\frac{\lambda_j-\tau}{(\alpha+\tau)(\alpha+\lambda_j)}.
```

Thus the correction can either overestimate or underestimate a particular omitted direction. A scalar tail cannot recover heterogeneous omitted eigenvalues exactly.

### 5.2 Exact query-aware correction and its limitations

Assume the retained directions are exact eigenvectors and the remaining eigenvalues are nonnegative. Define the nonnegative weights

```math
w_{ij}=(u_j^Tg_i)^2,\qquad j>k.
```

For a single query, its exact omitted variance is

```math
r_i-a_i=\sum_{j=k+1}^{d}\frac{w_{ij}}{\alpha+\lambda_j}.
```

If the query has nonzero tail energy, divide by that energy:

```math
\begin{aligned}
c_i
&=\frac{r_i-a_i}{b_i}\\
&=\frac{\sum_{j>k}w_{ij}/(\alpha+\lambda_j)}
{\sum_{j>k}w_{ij}}.
\end{aligned}
```

This is a weighted mean of omitted posterior variances, rather than a mean of curvature eigenvalues. Consequently,

```math
\frac1{\alpha+\lambda_{k+1}}\le c_i\le\frac1\alpha.
```

The global least-squares coefficient can be rewritten as

```math
\begin{aligned}
c_{\mathrm{LS}}
&=\frac{\sum_i b_i(r_i-a_i)}{\sum_i b_i^2}\\
&=\frac{\sum_{i:b_i>0}b_i^2c_i}{\sum_i b_i^2}.
\end{aligned}
```

Thus queries with greater tail energy receive greater effective weight. The fitted coefficient minimizes absolute squared error on the validation set, not relative error and not unseen-query error. Approximate Ritz vectors and approximate reference solves weaken the exact spectral interpretation; clipping enforces positivity in the implementation.

### 5.3 Covariance positive definiteness

For orthonormal retained directions and positive c, decompose an arbitrary nonzero vector into its projected and complementary components:

```math
v=U_kU_k^Tv+(I-U_kU_k^T)v.
```

Then

```math
v^T\Sigma_{\mathrm{adaptive}}v
=\sum_{j=1}^k\frac{(u_j^Tv)^2}{\alpha+\lambda_j}
+c\|(I-U_kU_k^T)v\|^2>0.
```

At least one component is nonzero. Therefore the approximation is a valid positive definite Gaussian covariance, assuming orthonormal directions and positive denominators.

### 5.4 CG convergence and residual bound

For SPD $H$, with condition number $\kappa=\lambda_{\max}(H)/\lambda_{\min}(H)$, the standard exact-arithmetic bound is

```math
\|u_t-u_{\ast}\|_H
\le2\left(\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\right)^t
\|u_0-u_{\ast}\|_H,
\qquad \|v\|_H=\sqrt{v^THv}.
```

If $r_t=g-Hu_t$, then $u_{\ast}-u_t=H^{-1}r_t$. Because $H\succeq\alpha I$,

```math
|g^Tu_{\ast}-g^Tu_t|
\le\|g\|_2\|H^{-1}r_t\|_2
\le\frac{\|g\|_2\|r_t\|_2}{\alpha}.
```

This is an absolute error bound, not a direct relative variance guarantee. The pilot also checks validation CG solutions against a dense covariance reference.

## Perspective 6 — Worked Numerical Examples

### 6.1 Full, prior-tail and corrected covariance

Take $G=\operatorname{diag}(30,15,8,4,2,1)$, $\alpha=1$, $k=2$, $\tau=2$.

```math
\Sigma_{\mathrm{full}}=\operatorname{diag}
\left(\frac1{31},\frac1{16},\frac19,\frac15,\frac13,\frac12\right).
```

```math
\Sigma_k=\operatorname{diag}
\left(\frac1{31},\frac1{16},1,1,1,1\right).
```

```math
\Sigma_{\mathrm{adaptive}}=\operatorname{diag}
\left(\frac1{31},\frac1{16},\frac13,\frac13,\frac13,\frac13\right).
```

| Omitted eigenvalue | Full variance | Prior-tail variance | Corrected variance |
|---:|---:|---:|---:|
| 8 | 0.111111 | 1 | 0.333333 |
| 4 | 0.200000 | 1 | 0.333333 |
| 2 | 0.333333 | 1 | 0.333333 |
| 1 | 0.500000 | 1 | 0.333333 |

The correction exactly matches the direction with eigenvalue 2, but underestimates the direction with eigenvalue 1.
### 6.2 Two iterations of CG

Let

```math
H=\begin{bmatrix}4&1\\1&3\end{bmatrix},
\quad g=\begin{bmatrix}1\\2\end{bmatrix}.
```

Initialize

```math
u_0=\begin{bmatrix}0\\0\end{bmatrix},
\quad r_0=p_0=\begin{bmatrix}1\\2\end{bmatrix}.
```

First iteration:

```math
Hp_0=\begin{bmatrix}6\\7\end{bmatrix},
\qquad
\eta_0=\frac{1^2+2^2}{1(6)+2(7)}=\frac14.
```

```math
u_1=\begin{bmatrix}1/4\\1/2\end{bmatrix},
\qquad
r_1=\begin{bmatrix}1\\2\end{bmatrix}
-\frac14\begin{bmatrix}6\\7\end{bmatrix}
=\begin{bmatrix}-1/2\\1/4\end{bmatrix}.
```

```math
\beta_0=\frac{1/4+1/16}{5}=\frac1{16}.
```

```math
p_1=\begin{bmatrix}-1/2\\1/4\end{bmatrix}
+\frac1{16}\begin{bmatrix}1\\2\end{bmatrix}
=\begin{bmatrix}-7/16\\3/8\end{bmatrix}.
```

Second iteration:

```math
Hp_1=\begin{bmatrix}-11/8\\11/16\end{bmatrix},
\qquad
p_1^THp_1=\frac{55}{64}.
```

```math
\eta_1=\frac{5/16}{55/64}=\frac4{11}.
```

```math
\begin{aligned}
u_2
&=\begin{bmatrix}1/4\\1/2\end{bmatrix}
+\frac4{11}\begin{bmatrix}-7/16\\3/8\end{bmatrix}\\
&=\boxed{\begin{bmatrix}1/11\\7/11\end{bmatrix}}.
\end{aligned}
```

Check:

```math
Hu_2=\begin{bmatrix}(4+7)/11\\(1+21)/11\end{bmatrix}
=\begin{bmatrix}1\\2\end{bmatrix}=g.
```

The reference predictive variance is

```math
\boxed{s^2=g^Tu_2=\frac1{11}+\frac{14}{11}=\frac{15}{11}.}
```

### 6.3 Query-aware regression by hand

Let $\alpha=1$ and suppose the two validation queries have the following values:

| Query | Leading variance $a_i$ | Tail norm $b_i$ | CG reference $r_i$ |
|---|---:|---:|---:|
| 1 | 0.2 | 2 | 0.8 |
| 2 | 0.3 | 1 | 0.7 |

The objective becomes

```math
\begin{aligned}
J(c)&=(0.2+2c-0.8)^2+(0.3+c-0.7)^2\\
&=(2c-0.6)^2+(c-0.4)^2\\
&=5c^2-3.2c+0.52.
\end{aligned}
```

Differentiate and solve:

```math
J'(c)=10c-3.2=0
\quad\Longrightarrow\quad c^*=0.32.
```

```math
J''(c)=10>0.
```

Calculate the corrected tail precision:

```math
\boxed{\tau^*=\frac1{0.32}-1=2.125.}
```

Predicted variances:

```math
\widehat r_1=0.2+2(0.32)=0.84,
\qquad
\widehat r_2=0.3+0.32=0.62.
```

Relative errors:

```math
e_1=\frac{|0.84-0.8|}{0.8}=0.05,
\qquad e_2=\frac{|0.62-0.7|}{0.7}\approx0.114286.
```

Mean absolute relative error:

```math
\boxed{\operatorname{MARE}=\frac{0.05+0.114286}{2}\approx8.2143\%.}
```

This worked example shows why minimizing squared error does not guarantee a small relative error for every query.

### 6.4 Worked comparison of trace and query weighting

For omitted eigenvalues 8, 4, 2 and 1, with prior precision 1, consider a query supported only on the last direction, with unit norm.

```math
r=\frac1{1+1}=\frac12.
```

The prior-only tail gives variance 1, so its relative error is

```math
\frac{|1-1/2|}{1/2}=1=100\%.
```

The trace-average correction gives

```math
\tau_{\mathrm{trace}}=\frac{8+4+2+1}{4}=\frac{15}{4},
\qquad
c_{\mathrm{trace}}=\frac4{19}.
```

Its relative error is

```math
\frac{|4/19-1/2|}{1/2}=\frac{11}{19}\approx57.89\%.
```

If a validation query exactly matches this direction, least squares gives

```math
a=0,\quad b=1,\quad c=\frac{1(1/2-0)}{1^2}=\frac12,
\qquad \tau=\frac1c-1=1.
```

Its predicted variance equals the exact value. This constructed example explains the mechanism, not guaranteed generalization.

## Perspective 7 — NumPy Implementation

The following implementation exposes the mathematical operations used in the experimental source. It is a pedagogical snippet; the executed experiment uses run.py.

```python
import numpy as np

def hvp(X, w, v, alpha=1.0):
    return X.T @ (w * (X @ v)) + alpha * v

def query_parts(F, U, eigenvalues, alpha=1.0):
    projections = F @ U
    a = (projections ** 2) @ (1.0 / (alpha + eigenvalues))
    b = np.maximum(0, (F ** 2).sum(1) - (projections ** 2).sum(1))
    return a, b

def fit_tail(a, b, reference, alpha=1.0):
    denominator = b @ b
    if denominator <= 1e-20:
        raise ValueError("Tail covariance is not identifiable")
    c = np.clip(b @ (reference - a) / denominator, 1e-10, 1 / alpha)
    return c, 1 / c - alpha

```

| Code | Mathematical meaning |
|---|---|
| X @ v | Feature-direction product |
| w * (X @ v) | Weighted product without dense W |
| F @ U | Projections onto leading Ritz vectors |
| a | Leading predictive variance |
| b | Squared complementary projection |
| b @ (reference - a) | Least-squares numerator |
| b @ b | Least-squares denominator |

The illustrative routine explicitly raises an error for an unidentified tail, whereas the original experimental code floors the denominator. The archived experiment is unchanged.

## Perspective 8 — PyTorch Verification

For fixed logistic features, let the summed negative log posterior be

```math
F(\theta)=\sum_i[\log(1+e^{x_i^T\theta})-y_ix_i^T\theta]+\frac{\alpha}{2}\|\theta\|^2.
```

Its analytical Hessian-vector product is

```math
Hv=X^T[p\odot(1-p)\odot(Xv)]+\alpha v.
```

Autodifferentiation gives the same vector by taking the derivative of a directional gradient:

```math
\nabla_\theta[(\nabla_\theta F)^Tv]=Hv.
```

```python
import torch

X = torch.tensor([[1., 0.], [1., 1.], [1., 2.]], dtype=torch.float64)
y = torch.tensor([0., 1., 0.], dtype=torch.float64)
theta = torch.zeros(2, dtype=torch.float64, requires_grad=True)
v = torch.tensor([2., -1.], dtype=torch.float64)
z = X @ theta
loss = (torch.nn.functional.softplus(z) - y*z).sum() + theta.square().sum()/2
gradient, = torch.autograd.grad(loss, theta, create_graph=True)
actual, = torch.autograd.grad(gradient @ v, theta)
p = torch.sigmoid(z)
expected = X.T @ (p*(1-p)*(X @ v)) + v
torch.testing.assert_close(actual, expected)
torch.testing.assert_close(actual, torch.tensor([2.75, -.75], dtype=torch.float64))

```

The expected vector is the hand-computed result in Section 4.1. The newly supplied verification example is separate from the previously executed Transformer pilot and is not claimed as executed in this revision.

## Perspective 9 — Experimental Analysis

The archived experiment uses five seeds and a 33-parameter head. At rank 4, the mean ID relative variance error falls from 390.7743% (prior-tail) to 18.4029% (query-tail). At rank 16 it falls from 2.8022% to 0.4488%. Rank-4 shifted errors are 291.7979% and 13.4105%, respectively. These are errors against the dense local Gaussian covariance, not classification error.

The relative reduction in the rank-4 ID mean is

```math
\frac{3.907743-0.184029}{3.907743}\times100\%\approx95.29\%.
```

This is a reduction in aggregated approximation error, not the mean of per-seed reductions and not an accuracy gain.

### 9.1 Ablation definitions

| Method | Approximation |
|---|---|
| Diagonal | Inverse of the diagonal posterior precision |
| Prior-tail | Leading Ritz subspace plus prior variance |
| Trace-tail | Leading Ritz subspace plus Hutchinson mean-curvature correction |
| Query-tail | Leading Ritz subspace plus CG-fitted scalar covariance |
| Full | Dense inverse used only as a small-model reference |

The primary test metric is mean absolute relative latent variance error, not classification accuracy, NLL or probability calibration. Each test query is evaluated against the dense Laplace reference; the result is not a measure of exact Bayesian posterior fidelity.

### 9.2 Computational budget

A fair comparison should count all curvature products:

```math
C_{\mathrm{total}}=
C_{\mathrm{Lanczos}}+C_{\mathrm{trace}}+C_{\mathrm{validation\;CG}}
+C_{\mathrm{test}}.
```

The query-tail approach incurs substantial CG setup cost. A complete scalability study must compare amortized query costs, wall-clock time, memory use, and direct CG baselines. The present experiment uses synthetic sequences, five seeds and a 33-parameter head. MNIST, Fashion-MNIST, full-network Bayesian inference, and calibration experiments remain future work.

See [the experimental report](../reports/research_report.md), [the source code](../run.py), and [the archived results](../results_summary.csv).

These detailed calculations are pedagogical examples; they are distinct from the executed experimental measurements. The project is a research pilot and does not establish algorithmic novelty.

## Perspective 10 — Research Limitations

The study uses synthetic sequences, a frozen encoder, five seeds and one Bayesian classification head. The same validation queries fit the tail and select rank, and only the final tests are disjoint. CG target construction adds 1078–1381 curvature products per seed. No full-network, real-image, calibration, or measured wall-clock superiority is established. The scalar-tail idea must be compared with goal-oriented covariance approximation literature before claiming novelty.

### Appendix A — Full-network and multiclass Transformer extension (proposed)

#### A.1 Current last-layer model

Let $h_\phi(x)$ denote the frozen Transformer representation and set $g_x=[h_\phi(x)^T,1]^T$. Then

```math
f_\theta(x)=g_x^T\theta,
\qquad
\nabla_\theta f_\theta(x)=g_x,
\qquad
\nabla_\theta^2f_\theta(x)=0.
```

Under the head-only Laplace approximation,

```math
f_\theta(x)\mid D\approx\mathcal N(g_x^T\theta_{\mathrm{MAP}},g_x^T\Sigma g_x).
```

This is latent logit uncertainty, not automatically probability uncertainty or calibrated predictive confidence.

#### A.2 Future full-network binary inference

For a general nonlinear logit $f_\theta(x_i)$, define $j_i=\nabla_\theta f_\theta(x_i)$. The chain rule gives

```math
\nabla_\theta J_i=(p_i-y_i)j_i.
```

Apply the product rule:

```math
\boxed{\nabla_\theta^2J_i
=p_i(1-p_i)j_ij_i^T+(p_i-y_i)\nabla_\theta^2f_\theta(x_i).}
```

The generalized Gauss–Newton (GGN) matrix retains the first term:

```math
G_{\mathrm{GGN}}=\sum_i p_i(1-p_i)j_ij_i^T=J_f^TWJ_f.
```

Thus a matrix-free GGN product is

```math
\boxed{Hv=J_f^T[W(J_fv)]+\alpha v.}
```

Here $J_fv$ is a Jacobian-vector product (JVP), and multiplication by $J_f^T$ is a vector-Jacobian product (VJP).

#### A.3 Future multiclass inference

For softmax probabilities

```math
p_a=\frac{e^{z_a}}{\sum_b e^{z_b}},
```

the quotient rule gives

```math
\begin{aligned}
\frac{\partial p_a}{\partial z_b}
&=\frac{\delta_{ab}e^{z_a}\sum_c e^{z_c}-e^{z_a}e^{z_b}}
{(\sum_c e^{z_c})^2}\\
&=p_a(\delta_{ab}-p_b).
\end{aligned}
```

Therefore the softmax cross-entropy logit Hessian is

```math
W_i=\operatorname{diag}(p_i)-p_ip_i^T.
```

For an input with logit Jacobian $J_{\ast}$, the linearized predictive covariance is

```math
\boxed{\Sigma_{\mathrm{logits}}(x_*)\approx J_{\ast}H^{-1}J_{\ast}^T.}
```

This matrix generalizes the scalar binary logit variance. Full-network and multiclass implementations are future work, not completed experiments in this project.

### Appendix B — Lanczos computational complexity

With $m$ iterations, Lanczos requires $m$ curvature products (before separate diagnostics), $O(dm)$ basis storage, and $O(dm^2)$ total work for full reorthogonalization. The method does not require constructing the full Hessian.