# Experiment 05 — Detailed Mathematical Derivations

## Query-Aware Adaptive Low-Rank Laplace Approximation for Transformers

This chapter develops the mathematics from the Bayesian classification objective to matrix-free spectral approximation and query-aware rank selection. Each section includes intermediate algebra and worked calculations. The implemented experiment uses a frozen Transformer encoder and a Bayesian logistic classification head, not full-network posterior inference.

## 1. Notation and Bayesian objective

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

For each training example,

$$
z_i=x_i^T\theta,\qquad p_i=\sigma(z_i)=\frac{1}{1+e^{-z_i}}.
$$

The likelihood is

$$
p(D\mid\theta)=\prod_{i=1}^{n}p_i^{y_i}(1-p_i)^{1-y_i}.
$$

Taking the negative logarithm gives

$$
J(\theta)=-\sum_{i=1}^{n}\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right].
$$

Using the Gaussian prior

$$
\theta\sim\mathcal N(0,\alpha^{-1}I_d),
$$

its density is

$$
p(\theta)=\left(\frac{\alpha}{2\pi}\right)^{d/2}
\exp\left(-\frac{\alpha}{2}\theta^T\theta\right).
$$

Bayes' rule implies

$$
p(\theta\mid D)=\frac{p(D\mid\theta)p(\theta)}{p(D)}.
$$

Taking negative logarithms and dropping constants independent of the parameters:

$$
\begin{aligned}
F(\theta)
&=-\log p(D\mid\theta)-\log p(\theta)+C\\
&=J(\theta)+\frac{\alpha}{2}\theta^T\theta+C'.
\end{aligned}
$$

Hence the MAP estimator minimizes

$$
\boxed{\theta_{\mathrm{MAP}}=\arg\min_\theta
\left[J(\theta)+\frac{\alpha}{2}\|\theta\|_2^2\right].}
$$

### 1.1 Gradient and Hessian from the chain rule

For an individual example, differentiating BCE with respect to its probability gives

$$
\begin{aligned}
\frac{\partial J_i}{\partial p_i}
&=-\frac{y_i}{p_i}+\frac{1-y_i}{1-p_i}\\
&=\frac{-y_i(1-p_i)+(1-y_i)p_i}{p_i(1-p_i)}\\
&=\frac{p_i-y_i}{p_i(1-p_i)}.
\end{aligned}
$$

The sigmoid derivative is

$$
\frac{\partial p_i}{\partial z_i}
=\frac{e^{-z_i}}{(1+e^{-z_i})^2}
=p_i(1-p_i).
$$

Since $z_i=\sum_j x_{ij}\theta_j$, we have

$$
\frac{\partial z_i}{\partial\theta_j}=x_{ij}.
$$

Multiplying the three derivatives,

$$
\begin{aligned}
\frac{\partial J_i}{\partial\theta_j}
&=\frac{\partial J_i}{\partial p_i}
\frac{\partial p_i}{\partial z_i}
\frac{\partial z_i}{\partial\theta_j}\\
&=\frac{p_i-y_i}{p_i(1-p_i)}
p_i(1-p_i)x_{ij}\\
&=(p_i-y_i)x_{ij}.
\end{aligned}
$$

Summing and adding the prior derivative gives

$$
\boxed{\nabla F=X^T(p-y)+\alpha\theta.}
$$

Differentiate once more:

$$
\begin{aligned}
G_{j\ell}
&=\frac{\partial}{\partial\theta_\ell}
\sum_{i=1}^n(p_i-y_i)x_{ij}\\
&=\sum_{i=1}^n x_{ij}p_i(1-p_i)x_{i\ell}.
\end{aligned}
$$

Define $w_i=p_i(1-p_i)$ and $W=\operatorname{diag}(w_1,\ldots,w_n)$. Then

$$
\boxed{G=X^TWX,\qquad H=G+\alpha I_d.}
$$

For any nonzero vector $v$,

$$
v^THv=\sum_{i=1}^n w_i(x_i^Tv)^2+\alpha\|v\|_2^2>0.
$$

Thus the posterior Hessian of this head is symmetric positive definite (SPD). This property does not automatically extend to the exact Hessian of a nonlinear network.

### 1.2 Laplace approximation

Write $\delta=\theta-\theta_{\mathrm{MAP}}$. The second-order Taylor expansion is

$$
F(\theta_{\mathrm{MAP}}+\delta)
=F(\theta_{\mathrm{MAP}})
+\nabla F(\theta_{\mathrm{MAP}})^T\delta
+\frac12\delta^TH\delta+O(\|\delta\|^3).
$$

The MAP gradient vanishes. Substituting into $p(\theta\mid D)\propto e^{-F(\theta)}$ and normalizing the quadratic approximation,

$$
\boxed{
p(\theta\mid D)\approx
\frac{|H|^{1/2}}{(2\pi)^{d/2}}
\exp\left(-\frac12\delta^TH\delta\right)
=\mathcal N(\theta_{\mathrm{MAP}},H^{-1}).
}
$$

## 2. Matrix-Free Hessian-Vector Product

### 2.1 Derivation using matrix multiplication

For a vector $v\in\mathbb R^d$,

$$
\begin{aligned}
Hv&=(X^TWX+\alpha I)v\\
&=X^TW(Xv)+\alpha v\\
&=\boxed{X^T(w\odot(Xv))+\alpha v}.
\end{aligned}
$$

Here $\odot$ denotes elementwise multiplication. The intermediate dimensions are

$$
\underbrace{v}_{d\times1}
\longrightarrow
\underbrace{Xv}_{n\times1}
\longrightarrow
\underbrace{w\odot(Xv)}_{n\times1}
\longrightarrow
\underbrace{X^T(w\odot(Xv))}_{d\times1}.
$$

Each product costs $O(nd)$ for dense stored features, without storing a $d\times d$ curvature matrix.

### 2.2 Derivation using automatic differentiation

Let $s(\theta)=\nabla F(\theta)$ and fix $v$ independently of $\theta$.

$$
s(\theta)^Tv=\sum_{j=1}^d v_j\frac{\partial F}{\partial\theta_j}.
$$

Differentiating with respect to coordinate $\theta_i$ gives

$$
\frac{\partial(s^Tv)}{\partial\theta_i}
=\sum_{j=1}^d v_j\frac{\partial^2 F}
{\partial\theta_i\partial\theta_j}.
$$

Therefore, for a twice continuously differentiable loss,

$$
\boxed{\nabla_\theta(s^Tv)=Hv.}
$$

### 2.3 Worked numerical example

Take

$$
X=\begin{bmatrix}1&0\\1&1\\1&2\end{bmatrix},
\quad w=\begin{bmatrix}1/4\\1/4\\1/4\end{bmatrix},
\quad v=\begin{bmatrix}2\\-1\end{bmatrix},
\quad\alpha=1.
$$

First,

$$
Xv=\begin{bmatrix}2\\1\\0\end{bmatrix},
\qquad w\odot Xv=\begin{bmatrix}1/2\\1/4\\0\end{bmatrix}.
$$

Next,

$$
X^T(w\odot Xv)=
\begin{bmatrix}1&1&1\\0&1&2\end{bmatrix}
\begin{bmatrix}1/2\\1/4\\0\end{bmatrix}
=\begin{bmatrix}3/4\\1/4\end{bmatrix}.
$$

Finally,

$$
Hv=\begin{bmatrix}3/4\\1/4\end{bmatrix}
+\begin{bmatrix}2\\-1\end{bmatrix}
=\boxed{\begin{bmatrix}11/4\\-3/4\end{bmatrix}}.
$$

## 3. Spectral decomposition and posterior tail correction

Let the symmetric PSD matrix $G$ have eigenvalues sorted in descending order:

$$
G=U\Lambda U^T,\qquad
\lambda_1\ge\cdots\ge\lambda_d\ge0.
$$

Since $U^TU=I$, the posterior precision is

$$
H=U(\Lambda+\alpha I)U^T.
$$

Multiplying the proposed inverse by $H$ verifies

$$
\begin{aligned}
H\,U(\Lambda+\alpha I)^{-1}U^T
&=U(\Lambda+\alpha I)U^TU(\Lambda+\alpha I)^{-1}U^T\\
&=UU^T=I.
\end{aligned}
$$

Therefore

$$
\Sigma_{\mathrm{full}}=H^{-1}
=\sum_{j=1}^d\frac{u_ju_j^T}{\alpha+\lambda_j}.
$$

Partition the eigenvectors into leading and omitted subspaces. With $P_k=U_kU_k^T$,

$$
I-P_k=\sum_{j=k+1}^d u_ju_j^T.
$$

The prior-tail approximation is

$$
\Sigma_k=U_k(\Lambda_k+\alpha I)^{-1}U_k^T
+\frac1\alpha(I-P_k).
$$

Subtract the full covariance:

$$
\begin{aligned}
\Sigma_k-\Sigma_{\mathrm{full}}
&=\sum_{j=k+1}^d
\left(\frac1\alpha-\frac1{\alpha+\lambda_j}\right)u_ju_j^T\\
&=\sum_{j=k+1}^d
\frac{\lambda_j}{\alpha(\alpha+\lambda_j)}u_ju_j^T
\succeq0.
\end{aligned}
$$

This positive-semidefinite excess holds for an exact invariant leading subspace; it is not a general guarantee for arbitrary approximate Ritz vectors.

### 3.1 Proposed scalar tail correction

Introduce $\tau\ge0$ and $c=(\alpha+\tau)^{-1}$:

$$
\boxed{
\Sigma_{\mathrm{adaptive}}
=U_k(\Lambda_k+\alpha I)^{-1}U_k^T
+c(I-P_k).
}
$$

For every omitted eigenvector $u_j$, the signed variance error is

$$
e_j=c-\frac1{\alpha+\lambda_j}
=\frac{\lambda_j-\tau}{(\alpha+\tau)(\alpha+\lambda_j)}.
$$

Thus the correction can either overestimate or underestimate a particular omitted direction. A scalar tail cannot recover heterogeneous omitted eigenvalues exactly.

### 3.2 Worked numerical example

Take $G=\operatorname{diag}(30,15,8,4,2,1)$, $\alpha=1$, $k=2$, $\tau=2$.

$$
\Sigma_{\mathrm{full}}=\operatorname{diag}
\left(\frac1{31},\frac1{16},\frac19,\frac15,\frac13,\frac12\right).
$$

$$
\Sigma_k=\operatorname{diag}
\left(\frac1{31},\frac1{16},1,1,1,1\right).
$$

$$
\Sigma_{\mathrm{adaptive}}=\operatorname{diag}
\left(\frac1{31},\frac1{16},\frac13,\frac13,\frac13,\frac13\right).
$$

| Omitted eigenvalue | Full variance | Prior-tail variance | Corrected variance |
|---:|---:|---:|---:|
| 8 | 0.111111 | 1 | 0.333333 |
| 4 | 0.200000 | 1 | 0.333333 |
| 2 | 0.333333 | 1 | 0.333333 |
| 1 | 0.500000 | 1 | 0.333333 |

The correction exactly matches the direction with eigenvalue 2, but underestimates the direction with eigenvalue 1.

## 4. Lanczos algorithm: step-by-step derivation

### 4.1 Krylov subspace

Given a symmetric matrix $G$ and nonzero starting vector $q$,

$$
\mathcal K_m(G,q)=\operatorname{span}\{q,Gq,\ldots,G^{m-1}q\}.
$$

Initialize

$$
q_1=\frac{q}{\|q\|_2},\qquad q_0=0,\qquad \beta_0=0.
$$

The goal is to construct an orthonormal basis $Q_m=[q_1,\ldots,q_m]$.

### 4.2 Three-term recurrence

Assume the previous vectors satisfy the recurrence. By symmetry, for $i\le j-2$,

$$
q_i^TGq_j=(Gq_i)^Tq_j=0,
$$

because $Gq_i$ lies in the span of $q_{i-1},q_i,q_{i+1}$, all orthogonal to $q_j$.

Similarly,

$$
q_{j-1}^TGq_j=(Gq_{j-1})^Tq_j=\beta_{j-1}.
$$

Remove the previous component:

$$
z_j=Gq_j-\beta_{j-1}q_{j-1}.
$$

Project onto the current basis vector:

$$
a_j=q_j^Tz_j.
$$

Subtract the current component and normalize:

$$
\begin{aligned}
r_j&=z_j-a_jq_j,\\
\beta_j&=\|r_j\|_2,\\
q_{j+1}&=\frac{r_j}{\beta_j}.
\end{aligned}
$$

If $\beta_j=0$, the subspace is invariant and the recurrence terminates. Rearranging yields

$$
\boxed{Gq_j=\beta_{j-1}q_{j-1}+a_jq_j+\beta_jq_{j+1}.}
$$

### 4.3 Tridiagonal projection

Collect the recurrence column by column:

$$
GQ_m=Q_mT_m+\beta_mq_{m+1}e_m^T,
$$

where

$$
T_m=\begin{bmatrix}
a_1&\beta_1&0&\cdots&0\\
\beta_1&a_2&\beta_2&\ddots&\vdots\\
0&\beta_2&a_3&\ddots&0\\
\vdots&\ddots&\ddots&\ddots&\beta_{m-1}\\
0&\cdots&0&\beta_{m-1}&a_m
\end{bmatrix}.
$$

Multiplying on the left by $Q_m^T$ gives

$$
Q_m^TGQ_m=T_m,
$$

using $Q_m^TQ_m=I$ and $Q_m^Tq_{m+1}=0$.

Solve the smaller eigenproblem

$$
T_mv_i=\widehat\lambda_i v_i.
$$

The Ritz vector in the original space is

$$
\boxed{\widehat u_i=Q_mv_i.}
$$

### 4.4 Ritz residual

$$
\begin{aligned}
G\widehat u_i-\widehat\lambda_i\widehat u_i
&=GQ_mv_i-\widehat\lambda_iQ_mv_i\\
&=Q_m(T_mv_i-\widehat\lambda_iv_i)
+\beta_mq_{m+1}e_m^Tv_i\\
&=\beta_mq_{m+1}e_m^Tv_i.
\end{aligned}
$$

Taking norms:

$$
\boxed{\|G\widehat u_i-\widehat\lambda_i\widehat u_i\|_2
=|\beta_m e_m^Tv_i|.}
$$

This is an exact-arithmetic identity. In floating-point arithmetic, directly checking the residual is prudent. The experiment uses two-pass reorthogonalization, stops on breakdown, retains leading Ritz values clipped to nonnegative values, and does not log individual residuals.

### 4.5 Worked numerical example

Let

$$
G=\begin{bmatrix}4&1\\1&3\end{bmatrix},
\qquad q_1=\begin{bmatrix}1\\0\end{bmatrix}.
$$

First iteration:

$$
Gq_1=\begin{bmatrix}4\\1\end{bmatrix},
\qquad a_1=q_1^TGq_1=4.
$$

$$
r_1=\begin{bmatrix}4\\1\end{bmatrix}
-4\begin{bmatrix}1\\0\end{bmatrix}
=\begin{bmatrix}0\\1\end{bmatrix}.
$$

$$
\beta_1=1,\qquad q_2=\begin{bmatrix}0\\1\end{bmatrix}.
$$

Second iteration:

$$
z_2=Gq_2-\beta_1q_1
=\begin{bmatrix}1\\3\end{bmatrix}
-\begin{bmatrix}1\\0\end{bmatrix}
=\begin{bmatrix}0\\3\end{bmatrix}.
$$

$$
a_2=3,\qquad r_2=0.
$$

Hence

$$
T_2=\begin{bmatrix}4&1\\1&3\end{bmatrix}.
$$

Calculate its eigenvalues:

$$
\begin{aligned}
\det(T_2-\lambda I)&=(4-\lambda)(3-\lambda)-1\\
&=\lambda^2-7\lambda+11=0.
\end{aligned}
$$

$$
\boxed{\lambda_{1,2}=\frac{7\pm\sqrt5}{2}
\approx4.618034,\;2.381966.}
$$

This two-dimensional example reaches the exact eigenvalues because the Krylov subspace spans the whole space. In large dimensions the projected problem is only an approximation.

### 4.6 Complexity

With $m$ iterations, Lanczos requires $m$ curvature products (before separate diagnostics), $O(dm)$ basis storage, and $O(dm^2)$ total work for full reorthogonalization. The method does not require constructing the full Hessian.

## 5. Hutchinson trace estimation

### 5.1 Rademacher random vectors

Let $z_i$ be independent random variables with

$$
\Pr(z_i=1)=\Pr(z_i=-1)=\frac12.
$$

Then

$$
\mathbb E[z_i]=0,\qquad
\mathbb E[z_i^2]=1,\qquad
\mathbb E[z_iz_j]=0\quad(i\ne j).
$$

Consequently,

$$
\mathbb E[zz^T]=I.
$$

### 5.2 Derivation of unbiasedness

Expand the quadratic form:

$$
z^TGz=\sum_{i=1}^d\sum_{j=1}^dG_{ij}z_iz_j.
$$

Taking expectations,

$$
\begin{aligned}
\mathbb E[z^TGz]
&=\sum_{i=1}^d\sum_{j=1}^dG_{ij}\mathbb E[z_iz_j]\\
&=\sum_{i=1}^dG_{ii}\\
&=\boxed{\operatorname{tr}(G)}.
\end{aligned}
$$

For $M$ independent probes,

$$
\boxed{\widehat t=\frac1M\sum_{s=1}^M z_s^TGz_s.}
$$

### 5.3 Variance derivation

Using symmetry of $G$ and $z_i^2=1$,

$$
z^TGz=\operatorname{tr}(G)+2\sum_{i<j}G_{ij}z_iz_j.
$$

Products indexed by distinct unordered pairs have zero covariance, since at least one independent zero-mean factor appears only once. Thus

$$
\begin{aligned}
\operatorname{Var}(z^TGz)
&=4\sum_{i<j}G_{ij}^2\mathbb E[z_i^2z_j^2]\\
&=4\sum_{i<j}G_{ij}^2.
\end{aligned}
$$

By independence of probes,

$$
\boxed{\operatorname{Var}(\widehat t)=\frac4M\sum_{i<j}G_{ij}^2.}
$$

### 5.4 Numerical calculation

Use

$$
G=\begin{bmatrix}4&1\\1&3\end{bmatrix},
\quad
z_1=\begin{bmatrix}1\\1\end{bmatrix},
\quad
z_2=\begin{bmatrix}1\\-1\end{bmatrix}.
$$

$$
z_1^TGz_1=
\begin{bmatrix}1&1\end{bmatrix}
\begin{bmatrix}5\\4\end{bmatrix}=9.
$$

$$
z_2^TGz_2=
\begin{bmatrix}1&-1\end{bmatrix}
\begin{bmatrix}3\\-2\end{bmatrix}=5.
$$

$$
\widehat t=\frac{9+5}{2}=7=\operatorname{tr}(G).
$$

These two chosen probes illustrate the calculation; arbitrary random probes need not give the exact trace.

## 6. Posterior spectral tail estimation

The trace is the sum of eigenvalues:

$$
\operatorname{tr}(G)=\sum_{j=1}^k\lambda_j+\sum_{j=k+1}^d\lambda_j.
$$

Thus the mean omitted curvature is

$$
\tau_{\mathrm{trace}}=\frac{\operatorname{tr}(G)-\sum_{j=1}^k\lambda_j}{d-k}.
$$

For the estimated trace and Ritz values, the implementation clips the result to be nonnegative:

$$
\boxed{\widehat\tau_{\mathrm{trace}}
=\max\left(0,\frac{\widehat t-\sum_{j=1}^k\widehat\lambda_j}{d-k}\right).}
$$

Using the eigenvalues $30,15,8,4,2,1$ with $k=2$,

$$
\tau_{\mathrm{trace}}=\frac{60-45}{4}=3.75.
$$

For $\alpha=1$, the corresponding constant tail variance is

$$
c_{\mathrm{trace}}=\frac1{1+3.75}=\frac4{19}\approx0.210526.
$$

The actual mean omitted variance is

$$
\frac14\left(\frac19+\frac15+\frac13+\frac12\right)
=\frac{103}{360}\approx0.286111.
$$

The two are different because $f(\lambda)=1/(\alpha+\lambda)$ is strictly convex:

$$
f''(\lambda)=\frac2{(\alpha+\lambda)^3}>0.
$$

Jensen's inequality implies, for exact omitted eigenvalues,

$$
\frac1{\alpha+\overline\lambda}
\le\frac1{d-k}\sum_{j=k+1}^d\frac1{\alpha+\lambda_j}.
$$

Hence matching the arithmetic mean of curvature need not match average covariance, let alone a specific predictive direction. Noisy trace subtraction can introduce additional error.

## 7. Conjugate Gradient solver

### 7.1 From predictive variance to an optimization problem

For a test-logit gradient $g$, define

$$
s^2=g^TH^{-1}g.
$$

Solve $Hu=g$ instead of computing the inverse. Consider

$$
f(u)=\frac12u^THu-g^Tu.
$$

Because $H$ is symmetric,

$$
\nabla f(u)=Hu-g.
$$

At the unique minimizer (since $H$ is SPD),

$$
Hu=g\quad\Longrightarrow\quad u=H^{-1}g.
$$

Therefore

$$
\boxed{s^2=g^Tu.}
$$

### 7.2 Derivation of the step size

Initialize $u_0=0$, $r_0=g-Hu_0=g$, $p_0=r_0$.

For a step $\eta$ along $p_t$,

$$
\begin{aligned}
f(u_t+\eta p_t)
&=\frac12(u_t+\eta p_t)^TH(u_t+\eta p_t)-g^T(u_t+\eta p_t)\\
&=f(u_t)+\eta p_t^T(Hu_t-g)+\frac{\eta^2}{2}p_t^THp_t\\
&=f(u_t)-\eta p_t^Tr_t+\frac{\eta^2}{2}p_t^THp_t.
\end{aligned}
$$

Set the derivative with respect to $\eta$ equal to zero:

$$
-p_t^Tr_t+\eta p_t^THp_t=0.
$$

Using the CG residual orthogonality property $p_t^Tr_t=r_t^Tr_t$,

$$
\boxed{\eta_t=\frac{r_t^Tr_t}{p_t^THp_t}.}
$$

### 7.3 Residual and conjugate direction updates

$$
u_{t+1}=u_t+\eta_tp_t.
$$

$$
\begin{aligned}
r_{t+1}
&=g-Hu_{t+1}\\
&=g-H(u_t+\eta_tp_t)\\
&=r_t-\eta_tHp_t.
\end{aligned}
$$

Require the next search direction to be $H$-conjugate to the previous one:

$$
p_{t+1}=r_{t+1}+\beta_tp_t,\qquad p_{t+1}^THp_t=0.
$$

Hence

$$
\beta_t=-\frac{r_{t+1}^THp_t}{p_t^THp_t}.
$$

Substitute $Hp_t=(r_t-r_{t+1})/\eta_t$ and use $r_{t+1}^Tr_t=0$:

$$
\begin{aligned}
\beta_t
&=-\frac{r_{t+1}^T(r_t-r_{t+1})}{\eta_t p_t^THp_t}\\
&=\frac{r_{t+1}^Tr_{t+1}}{r_t^Tr_t}.
\end{aligned}
$$

Therefore

$$
\boxed{p_{t+1}=r_{t+1}+
\frac{\|r_{t+1}\|_2^2}{\|r_t\|_2^2}p_t.}
$$

### 7.4 Worked example: two CG iterations

Let

$$
H=\begin{bmatrix}4&1\\1&3\end{bmatrix},
\quad g=\begin{bmatrix}1\\2\end{bmatrix}.
$$

Initialize

$$
u_0=\begin{bmatrix}0\\0\end{bmatrix},
\quad r_0=p_0=\begin{bmatrix}1\\2\end{bmatrix}.
$$

First iteration:

$$
Hp_0=\begin{bmatrix}6\\7\end{bmatrix},
\qquad
\eta_0=\frac{1^2+2^2}{1(6)+2(7)}=\frac14.
$$

$$
u_1=\begin{bmatrix}1/4\\1/2\end{bmatrix},
\qquad
r_1=\begin{bmatrix}1\\2\end{bmatrix}
-\frac14\begin{bmatrix}6\\7\end{bmatrix}
=\begin{bmatrix}-1/2\\1/4\end{bmatrix}.
$$

$$
\beta_0=\frac{1/4+1/16}{5}=\frac1{16}.
$$

$$
p_1=\begin{bmatrix}-1/2\\1/4\end{bmatrix}
+\frac1{16}\begin{bmatrix}1\\2\end{bmatrix}
=\begin{bmatrix}-7/16\\3/8\end{bmatrix}.
$$

Second iteration:

$$
Hp_1=\begin{bmatrix}-11/8\\11/16\end{bmatrix},
\qquad
p_1^THp_1=\frac{55}{64}.
$$

$$
\eta_1=\frac{5/16}{55/64}=\frac4{11}.
$$

$$
\begin{aligned}
u_2
&=\begin{bmatrix}1/4\\1/2\end{bmatrix}
+\frac4{11}\begin{bmatrix}-7/16\\3/8\end{bmatrix}\\
&=\boxed{\begin{bmatrix}1/11\\7/11\end{bmatrix}}.
\end{aligned}
$$

Check:

$$
Hu_2=\begin{bmatrix}(4+7)/11\\(1+21)/11\end{bmatrix}
=\begin{bmatrix}1\\2\end{bmatrix}=g.
$$

The reference predictive variance is

$$
\boxed{s^2=g^Tu_2=\frac1{11}+\frac{14}{11}=\frac{15}{11}.}
$$

### 7.5 Convergence and a residual-based bound

For SPD $H$, with condition number $\kappa=\lambda_{\max}(H)/\lambda_{\min}(H)$, the standard exact-arithmetic bound is

$$
\|u_t-u_*\|_H
\le2\left(\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\right)^t
\|u_0-u_*\|_H,
\qquad \|v\|_H=\sqrt{v^THv}.
$$

If $r_t=g-Hu_t$, then $u_*-u_t=H^{-1}r_t$. Because $H\succeq\alpha I$,

$$
|g^Tu_*-g^Tu_t|
\le\|g\|_2\|H^{-1}r_t\|_2
\le\frac{\|g\|_2\|r_t\|_2}{\alpha}.
$$

This is an absolute error bound, not a direct relative variance guarantee. The pilot also checks validation CG solutions against a dense covariance reference.

## 8. Query-aware predictive variance and tail regression

For a frozen encoder feature vector $g_i$ (including the intercept), the latent logit is linear in the Bayesian parameters. Its Laplace variance is

$$
r_i=g_i^TH^{-1}g_i.
$$

Use the adaptive covariance:

$$
\begin{aligned}
\widehat r_i
&=g_i^T[U_k(\Lambda_k+\alpha I)^{-1}U_k^T+c(I-U_kU_k^T)]g_i\\
&=\sum_{j=1}^k\frac{(u_j^Tg_i)^2}{\alpha+\lambda_j}
+c\left(\|g_i\|_2^2-\|U_k^Tg_i\|_2^2\right).
\end{aligned}
$$

Define

$$
a_i=\sum_{j=1}^k\frac{(u_j^Tg_i)^2}{\alpha+\lambda_j},
\qquad
b_i=\|g_i\|_2^2-\|U_k^Tg_i\|_2^2.
$$

Since $P_k$ is an orthogonal projector,

$$
\begin{aligned}
\|(I-P_k)g_i\|_2^2
&=g_i^T(I-P_k)^T(I-P_k)g_i\\
&=g_i^T(I-P_k)g_i=b_i\ge0.
\end{aligned}
$$

The prediction is therefore

$$
\boxed{\widehat r_i=a_i+cb_i.}
$$

### 8.1 Derive the optimal scalar tail covariance

Given $M$ independent validation queries and CG reference variances, minimize

$$
J(c)=\sum_{i=1}^M(a_i+cb_i-r_i)^2.
$$

Expanding each square,

$$
J(c)=\sum_{i=1}^M\left[(a_i-r_i)^2+2cb_i(a_i-r_i)+c^2b_i^2\right].
$$

Differentiate:

$$
\begin{aligned}
J'(c)
&=2\sum_{i=1}^M b_i(a_i-r_i)+2c\sum_{i=1}^M b_i^2\\
&=2\sum_{i=1}^M b_i(a_i+cb_i-r_i).
\end{aligned}
$$

Set $J'(c)=0$:

$$
c\sum_{i=1}^M b_i^2=\sum_{i=1}^M b_i(r_i-a_i).
$$

If at least one $b_i>0$, then

$$
\boxed{c_{\mathrm{LS}}=
\frac{\sum_{i=1}^M b_i(r_i-a_i)}{\sum_{i=1}^M b_i^2}.}
$$

The second derivative is positive:

$$
J''(c)=2\sum_{i=1}^M b_i^2>0.
$$

Thus this is the unique unconstrained minimizer. The implemented constraint is

$$
\begin{aligned}
c^*&=\operatorname{clip}(c_{\mathrm{LS}},10^{-10},1/\alpha),\\
\boxed{\tau^*&=\frac1{c^*}-\alpha.}
\end{aligned}
$$

The pilot uses $\alpha=1$; the clipping interval requires a positive lower bound no larger than $1/\alpha$. When all $b_i=0$, the tail is unidentifiable; the code floors the denominator rather than explicitly flagging this case. This regression minimizes absolute squared errors, not relative errors.

### 8.2 Detailed numerical calculation

Let $\alpha=1$ and suppose the two validation queries have the following values:

| Query | Leading variance $a_i$ | Tail norm $b_i$ | CG reference $r_i$ |
|---|---:|---:|---:|
| 1 | 0.2 | 2 | 0.8 |
| 2 | 0.3 | 1 | 0.7 |

The objective becomes

$$
\begin{aligned}
J(c)&=(0.2+2c-0.8)^2+(0.3+c-0.7)^2\\
&=(2c-0.6)^2+(c-0.4)^2\\
&=5c^2-3.2c+0.52.
\end{aligned}
$$

Differentiate and solve:

$$
J'(c)=10c-3.2=0
\quad\Longrightarrow\quad c^*=0.32.
$$

$$
J''(c)=10>0.
$$

Calculate the corrected tail precision:

$$
\boxed{\tau^*=\frac1{0.32}-1=2.125.}
$$

Predicted variances:

$$
\widehat r_1=0.2+2(0.32)=0.84,
\qquad
\widehat r_2=0.3+0.32=0.62.
$$

Relative errors:

$$
e_1=\frac{|0.84-0.8|}{0.8}=0.05,
\qquad e_2=\frac{|0.62-0.7|}{0.7}\approx0.114286.
$$

Mean absolute relative error:

$$
\boxed{\operatorname{MARE}=\frac{0.05+0.114286}{2}\approx8.2143\%.}
$$

This worked example shows why minimizing squared error does not guarantee a small relative error for every query.

## 9. Adaptive rank selection

Candidate ranks in the experiment are

$$
\mathcal R=\{2,4,8,12,16\}.
$$

For each rank, fit the scalar $c_k$ using validation reference variances, and then evaluate

$$
E_k=\frac1M\sum_{i=1}^M
\frac{|a_{i,k}+c_kb_{i,k}-r_i|}{r_i}.
$$

The pilot chooses the smallest rank satisfying the validation tolerance:

$$
k^*=\begin{cases}
\min\{k\in\mathcal R:E_k\le\epsilon\},&\text{if feasible},\\
\arg\min_{k\in\mathcal R} E_k,&\text{otherwise},
\end{cases}
\qquad\epsilon=0.05.
$$

For illustration, suppose validation errors at ranks 2, 4, 8, 12 and 16 are 30%, 15%, 7%, 3%, and 1%. Ranks 12 and 16 satisfy the tolerance, so the chosen rank is 12.

The same validation set is used to fit the tail and select rank in the current pilot. The test set is independent. A future experiment should separate tail fitting and rank selection. Validation tolerance is not a guarantee of test accuracy under distribution shift.

## 10. Transformer extension and full-network generalized Gauss–Newton

### 10.1 Current last-layer model

Let $h_\phi(x)$ denote the frozen Transformer representation and set $g_x=[h_\phi(x)^T,1]^T$. Then

$$
f_\theta(x)=g_x^T\theta,
\qquad
\nabla_\theta f_\theta(x)=g_x,
\qquad
\nabla_\theta^2f_\theta(x)=0.
$$

Under the head-only Laplace approximation,

$$
f_\theta(x)\mid D\approx\mathcal N(g_x^T\theta_{\mathrm{MAP}},g_x^T\Sigma g_x).
$$

This is latent logit uncertainty, not automatically probability uncertainty or calibrated predictive confidence.

### 10.2 Future full-network binary inference

For a general nonlinear logit $f_\theta(x_i)$, define $j_i=\nabla_\theta f_\theta(x_i)$. The chain rule gives

$$
\nabla_\theta J_i=(p_i-y_i)j_i.
$$

Apply the product rule:

$$
\boxed{\nabla_\theta^2J_i
=p_i(1-p_i)j_ij_i^T+(p_i-y_i)\nabla_\theta^2f_\theta(x_i).}
$$

The generalized Gauss–Newton (GGN) matrix retains the first term:

$$
G_{\mathrm{GGN}}=\sum_i p_i(1-p_i)j_ij_i^T=J_f^TWJ_f.
$$

Thus a matrix-free GGN product is

$$
\boxed{Hv=J_f^T[W(J_fv)]+\alpha v.}
$$

Here $J_fv$ is a Jacobian-vector product (JVP), and multiplication by $J_f^T$ is a vector-Jacobian product (VJP).

### 10.3 Future multiclass inference

For softmax probabilities

$$
p_a=\frac{e^{z_a}}{\sum_b e^{z_b}},
$$

the quotient rule gives

$$
\begin{aligned}
\frac{\partial p_a}{\partial z_b}
&=\frac{\delta_{ab}e^{z_a}\sum_c e^{z_c}-e^{z_a}e^{z_b}}
{(\sum_c e^{z_c})^2}\\
&=p_a(\delta_{ab}-p_b).
\end{aligned}
$$

Therefore the softmax cross-entropy logit Hessian is

$$
W_i=\operatorname{diag}(p_i)-p_ip_i^T.
$$

For an input with logit Jacobian $J_*$, the linearized predictive covariance is

$$
\boxed{\Sigma_{\mathrm{logits}}(x_*)\approx J_*H^{-1}J_*^T.}
$$

This matrix generalizes the scalar binary logit variance. Full-network and multiclass implementations are future work, not completed experiments in this project.

## 11. Research evaluation and reproducibility

### 11.1 Ablation definitions

| Method | Approximation |
|---|---|
| Diagonal | Inverse of the diagonal posterior precision |
| Prior-tail | Leading Ritz subspace plus prior variance |
| Trace-tail | Leading Ritz subspace plus Hutchinson mean-curvature correction |
| Query-tail | Leading Ritz subspace plus CG-fitted scalar covariance |
| Full | Dense inverse used only as a small-model reference |

The primary test metric is mean absolute relative latent variance error, not classification accuracy, NLL or probability calibration. Each test query is evaluated against the dense Laplace reference; the result is not a measure of exact Bayesian posterior fidelity.

### 11.2 Computational budget

A fair comparison should count all curvature products:

$$
C_{\mathrm{total}}=
C_{\mathrm{Lanczos}}+C_{\mathrm{trace}}+C_{\mathrm{validation\;CG}}
+C_{\mathrm{test}}.
$$

The query-tail approach incurs substantial CG setup cost. A complete scalability study must compare amortized query costs, wall-clock time, memory use, and direct CG baselines. The present experiment uses synthetic sequences, five seeds and a 33-parameter head. MNIST, Fashion-MNIST, full-network Bayesian inference, and calibration experiments remain future work.

See [the experimental report](../reports/research_report.md), [the source code](../run.py), and [the archived results](../results_summary.csv).

These detailed calculations are pedagogical examples; they are distinct from the executed experimental measurements. The project is a research pilot and does not establish algorithmic novelty.
