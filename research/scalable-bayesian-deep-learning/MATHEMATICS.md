# Mathematical foundations and derivations
## Scalable and Uncertainty-Aware Bayesian Deep Learning through Adaptive Gradient Estimation, Variational Inference, and Budget-Efficient Posterior Prediction

All displayed equations use standard mathematical notation. Column vectors are the default. The analysis below separates exact identities, assumptions, and empirical hypotheses.

## 1. Mathematical Definition — 数学定义

For observed data $\mathcal D$ and unknown weights $\theta\in\mathbb R^d$,

$$
p(\theta\mid\mathcal D)=\frac{p(\mathcal D\mid\theta)p(\theta)}{p(\mathcal D)},\qquad
p(\mathcal D)=\int p(\mathcal D,\theta)\,d\theta.
$$

Variational inference (VI) optimizes a tractable density $q_\phi(\theta)$ by minimizing the reverse KL divergence

$$
D_{\mathrm{KL}}(q_\phi\Vert p)=\int q_\phi(\theta)\log\frac{q_\phi(\theta)}{p(\theta\mid\mathcal D)}\,d\theta.
$$

The evidence lower bound (ELBO) is

$$
\mathcal L(\phi)=\mathbb E_{q_\phi}[\log p(\mathcal D,\theta)-\log q_\phi(\theta)].
$$

A normalizing flow maps an easy-to-sample density into a richer density. Let $z_0\sim q_0$, $z_k=f_k(z_{k-1};\phi_k)$, $k=1,\ldots,K$. Every $f_k$ is an invertible continuously differentiable transformation with continuously differentiable inverse (a diffeomorphism). An affine coupling has a tractable triangular Jacobian.

Prediction integrates over the posterior:

$$
p(y_*\mid x_*,\mathcal D)=\int p(y_*\mid x_*,\theta)p(\theta\mid\mathcal D)\,d\theta.
$$

When $q_\phi$ substitutes for the exact posterior, this is a *variational predictive approximation*, not the true Bayesian predictive distribution.

## 2. Symbol Explanation — 符号及维度

| Symbol | Shape | Meaning |
|---|---|---|
| $\mathcal D=(X,y)$ | $X\in\mathbb R^{n\times d}$, $y\in\mathbb R^n$ in regression | Observations |
| $\theta,z_0,z_k$ | $d\times1$ | Weights / base / transformed vector |
| $\phi$ | $m\times1$ | Variational parameters |
| $J_{f_k}$ | $d\times d$ | Forward Jacobian; row $i$, column $j$: $\partial f_{k,i}/\partial z_{k-1,j}$ |
| $D_k$ | positive scalar | Absolute determinant $\lvert\det J_{f_k}\rvert$ |
| $a_k$ | scalar | Log absolute determinant $\log D_k$ |
| $\mu,\Sigma$ | $d\times1$, $d\times d$ | Gaussian mean and covariance |
| $g$ | $m\times1$ | One-sample gradient of negative ELBO |
| $C$ | $m\times m$ | Gradient covariance |
| $c,\lambda$ | scalar in controlled experiment | Zero-mean control and coefficient |
| $M,P,B_{\mathrm{MC}}$ | positive integers | Main samples, pilot samples, total sample budget |
| $h_i$ | scalar-valued function | Conditional probability or prediction functional for query $i$ |
| $\sigma_i^2,w_i$ | nonnegative scalars | Predictive MC variance and utility weight |

In the nonlinear toy model, $b=1.2$ is a known target shear; $a$ is its learned scalar variational counterpart. Neither denotes the log determinant $a_k$.

## 3. Step-by-Step Derivation — 逐步推导

### 3.1 One-layer and multi-layer change of variables

Let $z=f(u)$; for a small volume $du$, $dz=\lvert\det J_f(u)\rvert du$. Conservation of probability gives

$$
\begin{aligned}
q_z(z)\,dz &= q_u(u)\,du,\\
q_z(f(u))\lvert\det J_f(u)\rvert &= q_u(u),\\
q_z(z)&=\frac{q_u(f^{-1}(z))}{\lvert\det J_f(f^{-1}(z))\rvert}.
\end{aligned}
$$

Define $D_k=\lvert\det J_{f_k}(z_{k-1})\rvert$. Then

$$
\begin{aligned}
q_1(z_1)&=q_0(z_0)/D_1,\\
q_2(z_2)&=q_1(z_1)/D_2=q_0(z_0)/(D_1D_2),\\
q_3(z_3)&=q_0(z_0)/(D_1D_2D_3),\\
q_K(z_K)&=q_0(z_0)\prod_{k=1}^{K}D_k^{-1}.
\end{aligned}
$$

Taking logarithms:

$$
\boxed{\log q_K(z_K)=\log q_0(z_0)-\sum_{k=1}^K\log D_k.}
$$

The last formula is evaluated along the forward trajectory or using the inverse trajectory from $z_K$. For Gaussian base $z_0\sim\mathcal N(0,I_d)$,

$$\log q_0(z_0)=-\frac d2\log(2\pi)-\frac12 z_0^Tz_0.$$

### 3.2 Affine coupling and explicit inverse

Split $u=(u_A,u_B)$ with sizes $r$ and $d-r$. Let $s,t:\mathbb R^r\to\mathbb R^{d-r}$ be differentiable. Here $\odot$ denotes elementwise multiplication.

$$
z_A=u_A,\qquad z_B=u_B\odot\exp(s(u_A))+t(u_A).
$$

Since the exponential is positive, solve the second equation:

$$
u_A=z_A,\qquad u_B=(z_B-t(z_A))\odot\exp(-s(z_A)).
$$

Differentiate each block:

$$
J_f=
\begin{bmatrix}
I_r & 0\\
\operatorname{diag}(u_B\odot e^{s(u_A)})J_s+J_t & \operatorname{diag}(e^{s(u_A)})
\end{bmatrix}.
$$

Hence

$$
\det J_f=\det(I_r)\prod_{j=1}^{d-r}e^{s_j(u_A)}
=e^{\sum_j s_j(u_A)},\qquad
\log\lvert\det J_f\rvert=\sum_j s_j(u_A).
$$

This avoids evaluating a dense determinant. Computing $s,t$ themselves still incurs model-dependent cost. Alternating partitions is normally needed for flexible high-dimensional flows.

### 3.3 ELBO and flow-based reparameterization

From Bayes' rule,

$$
\begin{aligned}
D_{\mathrm{KL}}(q\Vert p(\theta\mid\mathcal D))
&=\mathbb E_q\left[\log q(\theta)-\log p(\mathcal D,\theta)+\log p(\mathcal D)\right]\\
&=\log p(\mathcal D)-\mathcal L(\phi).
\end{aligned}
$$

Consequently,

$$\log p(\mathcal D)=\mathcal L(\phi)+D_{\mathrm{KL}}(q\Vert p).$$

Substitute the flow density and move the expectation to the base distribution:

$$
\begin{aligned}
\mathcal L(\phi)
&=\mathbb E_{q_K}\left[\log p(\mathcal D,z_K)-\log q_K(z_K)\right]\\
&=\mathbb E_{q_0}\left[\log p(\mathcal D,f_K\circ\cdots\circ f_1(z_0))-\log q_0(z_0)+\sum_{k=1}^K\log D_k\right].
\end{aligned}
$$

Take the base density independent of $\phi$; any base location/scale parameters are included in the first transformation. Define the integrand $F(\phi,z_0)$. Under differentiability and an integrable dominating bound on the derivative in a neighborhood,

$$
\nabla_\phi\mathcal L=\int q_0(u)\nabla_\phi F(\phi,u)\,du
=\mathbb E_{q_0}[\nabla_\phi F(\phi,u)].
$$

The Monte Carlo estimate is $\widehat{\nabla_\phi\mathcal L}=M^{-1}\sum_{j=1}^M\nabla_\phi F(\phi,u_j)$. For minimization set $g=-\nabla_\phi F$. For i.i.d. draws with finite covariance $C$,

$$
\operatorname{Cov}\left(\frac1M\sum_{j=1}^M g_j\right)=\frac{C}{M}.
$$

For comparison, the score-function identity (assuming fixed support and legitimate differentiation under the integral) is

$$
\begin{aligned}
\nabla_\phi\mathcal L
&=\int \nabla_\phi q_\phi(\theta)[\log p(\mathcal D,\theta)-\log q_\phi(\theta)]d\theta-\int\nabla_\phi q_\phi(\theta)d\theta\\
&=\mathbb E_{q_\phi}\left[(\log p(\mathcal D,\theta)-\log q_\phi(\theta))\nabla_\phi\log q_\phi(\theta)\right].
\end{aligned}
$$

The second integral vanishes because the density integrates to one. Pathwise and score estimators need not have the same variance.

### 3.4 Adaptive gradient estimation: control variates

Let $g$ be a scalar pathwise gradient and $c$ a scalar, zero-mean control computed from the same draw. With a fixed coefficient $\lambda$,

$$
\widetilde g=g-\lambda c.
$$

Expand the variance:

$$
\begin{aligned}
V(\lambda)&=\mathbb E[(g-\mathbb Eg-\lambda c)^2]\\
&=\operatorname{Var}(g)-2\lambda\operatorname{Cov}(g,c)+\lambda^2\operatorname{Var}(c),\\
V'(\lambda)&=-2\operatorname{Cov}(g,c)+2\lambda\operatorname{Var}(c).
\end{aligned}
$$

If $\operatorname{Var}(c)>0$, set $V'(\lambda)=0$:

$$
\lambda^*=\frac{\operatorname{Cov}(g,c)}{\operatorname{Var}(c)},\qquad
V(\lambda^*)=\operatorname{Var}(g)-\frac{\operatorname{Cov}(g,c)^2}{\operatorname{Var}(c)}.
$$

Estimate $\widehat\lambda$ from an independent pilot of $P$ draws; use regularization and clipping for numerical stability. The actual update uses a fresh set of $M=B_{\mathrm{MC}}-P$ draws:

$$
\widehat g_{\mathrm{CV}}=\frac1M\sum_{j=1}^M(g_j-\widehat\lambda c_j),\qquad
\phi_{t+1}=\phi_t-\eta_t\widehat g_{\mathrm{CV}}.
$$

This is not guaranteed more efficient than using all $B_{\mathrm{MC}}$ draws without a pilot. In a vector model, a matrix control coefficient $A^*=\operatorname{Cov}(g,c)\operatorname{Cov}(c,c)^{-1}$ (when invertible) generalizes the scalar formula; dense covariance costs motivate diagonal/block/low-rank estimates.

### 3.5 Budget-efficient posterior predictive allocation

Let $h_i(\theta)=p(y_i=1\mid x_i,\theta)$ and $\mu_i=\mathbb E_q h_i(\theta)$. Given independent draws per query, $\widehat\mu_i=N_i^{-1}\sum_{j=1}^{N_i}h_i(\theta_{ij})$. For fixed counts,

$$
\mathbb E_q\widehat\mu_i=\mu_i,\qquad
\operatorname{MSE}(\widehat\mu_i)=\frac{\sigma_i^2}{N_i}.
$$

Optimize a weighted sum under budget $B$ of *main* samples (pilot excluded from this symbol), constant cost per evaluation:

$$
\min_{N_i>0}\sum_{i=1}^Q\frac{w_i\sigma_i^2}{N_i}\quad\text{subject to }\sum_{i=1}^Q N_i=B.
$$

Using multiplier $\nu$,

$$
\mathcal J=\sum_i w_i\sigma_i^2/N_i+\nu(\sum_i N_i-B),\qquad
\partial_{N_i}\mathcal J=-w_i\sigma_i^2/N_i^2+\nu.
$$

Set derivative to zero and enforce the constraint:

$$
N_i=\frac{\sqrt{w_i}\sigma_i}{\sqrt\nu},\quad
\sqrt\nu=\frac{\sum_j\sqrt{w_j}\sigma_j}{B},\quad
\boxed{N_i^*=\frac{B\sqrt{w_i}\sigma_i}{\sum_j\sqrt{w_j}\sigma_j}.}
$$

If evaluation costs $k_i$ vary, constraint $\sum_i k_iN_i=B$ instead gives $N_i\propto\sqrt{w_i}\sigma_i/\sqrt{k_i}$, with normalization by the cost constraint. In practice independent pilot SD estimates replace unknown SDs, a minimum main count is reserved, and largest-remainder rounding enforces the exact integer budget.

For classification with class probabilities $\pi_\theta(x)$, posterior predictive entropy may be decomposed (under the variational distribution):

$$
H[\mathbb E_q\pi_\theta]-\mathbb E_qH[\pi_\theta]
=I_q(Y;\Theta\mid x,\mathcal D).
$$

It is a measure of epistemic uncertainty under the chosen model, not a guarantee of calibration. Plug-in entropy estimates may be biased even when probability estimates are unbiased.

## 4. Intermediate Calculations — 中间计算

### 4.1 Two-dimensional affine coupling with non-unit determinant

Take $u=(0.7,-0.4)^T$, $a=0.8$, $\alpha=0.3$,

$$
s(u_1)=\alpha\tanh(u_1),\qquad t(u_1)=a(u_1^2-1).
$$

Calculate:

$$
\begin{aligned}
s&=0.3\tanh(0.7)\approx0.18131,\\
e^s&\approx1.19879,\\
t&=0.8(0.49-1)=-0.408,\\
z&=(0.7,\,-0.4e^s-0.408)^T\approx(0.7,-0.8875)^T.
\end{aligned}
$$

The four partial derivatives are

$$
\begin{aligned}
\frac{\partial z_1}{\partial u_1}&=1,&\frac{\partial z_1}{\partial u_2}&=0,\\
\frac{\partial z_2}{\partial u_1}&=e^s u_2\alpha(1-\tanh^2u_1)+2au_1,&
\frac{\partial z_2}{\partial u_2}&=e^s.
\end{aligned}
$$

Numerically the lower-left value is about $1.0287$.

$$
J_f\approx\begin{bmatrix}1&0\\1.0287&1.1988\end{bmatrix},\quad
\det J_f=1\cdot1.1988-0\cdot1.0287=1.1988.
$$

The log density is $-\log(2\pi)-\tfrac12(0.49+0.16)-0.18131\approx-2.34419$.

Central finite differences independently compute column $i$:

$$
J_{:,i}^{FD}=\frac{f(u+he_i)-f(u-he_i)}{2h},\qquad h=10^{-5}.
$$

### 4.2 Nonlinear posterior and exact objective

Let $U,V\overset{iid}{\sim}\mathcal N(0,1)$ and $h(U)=U^2-1$. Define

$$
f_a(U,V)=(U,V+ah(U))^T,\qquad
p=f_b\#\mathcal N(0,I_2),\quad q_a=f_a\#\mathcal N(0,I_2).
$$

The pushforward symbol $\#$ denotes the distribution induced by a transformation. Since the shear has determinant one, the log ratio is

$$
\begin{aligned}
\log q_a(z)-\log p(z)
&=-\tfrac12(U^2+V^2)+\tfrac12[U^2+(V+(a-b)h(U))^2]\\
&=(a-b)Vh(U)+\tfrac12(a-b)^2h(U)^2.
\end{aligned}
$$

Now $\mathbb Eh=0$, $\mathbb EVh=0$, and

$$\mathbb Eh^2=\mathbb EU^4-2\mathbb EU^2+1=3-2+1=2.$$

Thus

$$D_{\mathrm{KL}}(q_a\Vert p)=(a-b)^2,\quad \frac{d}{da}D_{\mathrm{KL}}=2(a-b),\quad \frac{d^2}{da^2}D_{\mathrm{KL}}=2.$$

The gradient contribution and control are

$$
g=(a-b)h^2+Vh,\qquad c=Vh.
$$

Independence gives $\operatorname{Cov}(h^2,c)=0$ and $\operatorname{Var}(c)=2$. Also,

$$\mathbb Eh^4=105-4(15)+6(3)-4(1)+1=60,$$

so $\operatorname{Var}(h^2)=60-4=56$. Therefore

$$
\operatorname{Var}(g)=56(a-b)^2+2,\quad \operatorname{Cov}(g,c)=2,\quad \lambda^*=1.
$$

For $a=0.7,b=1.2,$ exact gradient $=-1$; the fixed 64-draw estimator has theoretical variance $16/64=0.25$. An oracle control with 48 main samples gives $14/48\approx0.2917$, already larger because of pilot overhead; estimating the coefficient can further increase variance. Near $a=b$, the oracle removes all variance, explaining why convergence can improve even when a pointwise comparison farther from optimum does not.

### 4.3 Restricted diagonal reference for the banana target

Let $q=\mathcal N(0,v)\otimes\mathcal N(m,t^2)$. For this restricted centered first marginal, entropy and expected squared residual give

$$
D_{\mathrm{KL}}(q\Vert p)=\tfrac12\left[v-1-\log v+t^2-1-\log t^2+(m-b(v-1))^2+2b^2v^2\right].
$$

Set $m=b(v-1)$ and $t^2=1$. Differentiate the remaining objective:

$$
L(v)=\tfrac12(v-1-\log v)+b^2v^2,\quad
L'(v)=\tfrac12(1-1/v)+2b^2v=0.
$$

Multiplying by $2v$ yields $4b^2v^2+v-1=0$, whose positive root is

$$
v^*=\frac{2}{1+\sqrt{1+16b^2}}.
$$

For $b=1.2$, $v^*\approx0.338807$, $m\approx-0.793431$, and KL $\approx0.375864$ (restricted family). This is not a claim that it is the best Gaussian among every possible parametrization.

## 5. Mathematical Proof — 六项证明

**Theorem 1: Affine-coupling invertibility.** Given $z_A,z_B$, uniquely recover $u_A=z_A$ and then $u_B=(z_B-t(z_A))\odot e^{-s(z_A)}$. Both forward and inverse are differentiable when $s,t$ are continuously differentiable. Composition preserves invertibility and differentiability. This proves the transformation is a diffeomorphism.

**Theorem 2: Density normalization.** Assume $q_0$ integrates to one. For each layer, the multivariate change-of-variables theorem gives

$$
\int q_k(z_k)dz_k=\int\frac{q_{k-1}(u)}{|\det J_{f_k}(u)|}|\det J_{f_k}(u)|du=1.
$$

Induction gives normalization for every finite composition. Positivity follows from positive determinants in absolute value and a nonnegative base density.

**Theorem 3: ELBO is a lower bound.** For normalized posterior $p$, $q$ absolutely continuous with respect to $p$, and finite relevant integrals, the inequality $-\log x\ge 1-x$ for $x>0$ gives

$$D_{\mathrm{KL}}(q\Vert p)=\mathbb E_q[-\log(p/q)]\ge1-\int_{q>0}p\ge0.$$

Combining with the identity in §3.3 proves $\mathcal L\le\log p(\mathcal D)$. Equality holds if and only if $q=p$ almost everywhere. If support/integrability fails, the KL may be infinite, and the finite derivation does not apply.

**Theorem 4: Conditional unbiasedness and optimal scalar coefficient.** Condition on the current parameters and independent pilot $\mathcal P$. Then $\widehat\lambda$ is fixed and each fresh draw has $\mathbb E[c\mid\mathcal P]=0$:

$$
\mathbb E[\widehat g_{\mathrm{CV}}\mid\mathcal P]=\frac1M\sum_j(\mathbb E[g]-\widehat\lambda\mathbb E[c])=\mathbb E[g].
$$

Taking total expectation proves unbiasedness. The strictly convex quadratic $V(\lambda)$ when $\operatorname{Var}(c)>0$ has its unique minimizer in §3.4. With a pilot, total variance equals $\mathbb E[V(\widehat\lambda)]/M$ provided moments are finite; the variance of the conditional mean is zero. The gain must outweigh the lower main count.

**Theorem 5: Optimal continuous allocation.** For $w_i\sigma_i^2>0$, each term $w_i\sigma_i^2/N_i$ is strictly convex on $N_i>0$ (second derivative $2w_i\sigma_i^2/N_i^3>0$). The linear constraint preserves convexity. The Lagrange solution §3.5 is the unique global minimizer. The minimal value is $(\sum_i\sqrt{w_i}\sigma_i)^2/B$. Cauchy–Schwarz yields the same lower bound directly. If some SDs vanish, assign required minimums and optimize over nonzero terms. Estimation, rounding, or unequal costs change the realized solution.

**Theorem 6: Predictive unbiasedness versus posterior bias.** With independent pilot, positive integer $N_i(\mathcal P)$ and fresh main samples, conditional expectation of the sample mean is $\mu_i^{(q)}$. Total expectation yields unbiasedness for $q$. Relative to exact posterior target $\mu_i^{(p)}$, however,

$$
\mathbb E[(\widehat\mu_i-\mu_i^{(p)})^2]
=\mathbb E[\sigma_i^2(q)/N_i(\mathcal P)]+(\mu_i^{(q)}-\mu_i^{(p)})^2.
$$

The first term is MC error; increasing sample budget cannot eliminate the second term, which is variational approximation error. This establishes the need to jointly study the flow expressivity and sampling policy.

## 6. Worked Numerical Examples — 四个 ML/DL 例题

### Example 1 — Bayesian linear regression

Let prior $\theta\sim\mathcal N(0,I_2)$ and $y\mid\theta\sim\mathcal N(X\theta,I_3)$.

$$
X=\begin{bmatrix}1&0\\1&1\\1&2\end{bmatrix},\quad y=\begin{bmatrix}1\\2\\2\end{bmatrix}.
$$

Expand the negative twice-log joint (ignoring constants):

$$
\begin{aligned}
\|y-X\theta\|^2+\|\theta\|^2
&=\theta^T(X^TX+I)\theta-2\theta^TX^Ty+y^Ty.
\end{aligned}
$$

Compute

$$
X^TX=\begin{bmatrix}3&3\\3&5\end{bmatrix},\quad X^Ty=\begin{bmatrix}5\\6\end{bmatrix},\quad
\Lambda=\begin{bmatrix}4&3\\3&6\end{bmatrix}.
$$

Complete the square using $\Lambda\mu=X^Ty$. Then

$$
\Sigma=\Lambda^{-1}=\frac1{24-9}\begin{bmatrix}6&-3\\-3&4\end{bmatrix},\qquad
\mu=\frac1{15}\begin{bmatrix}30-18\\-15+24\end{bmatrix}=\begin{bmatrix}0.8\\0.6\end{bmatrix}.
$$

At $x_*=(1,3)^T$, the exact posterior predictive mean is $2.6$, latent variance is $0.4-1.2+2.4=1.6$, and observation variance is $1+1.6=2.6$. The affine transformation $\theta=\mu+L\epsilon$, $LL^T=\Sigma$, realizes the exact posterior.

For a probit prediction functional $h_x(\theta)=\Phi(x^T\theta)$, introduce independent $Z\sim\mathcal N(0,1)$:

$$
\mathbb E\Phi(x^T\theta)=\Pr(Z\le x^T\theta)=\Phi\left(\frac{x^T\mu}{\sqrt{1+x^T\Sigma x}}\right).
$$

This is the analytic reference used by the adaptive prediction experiment.

### Example 2 — Nonlinear banana posterior

Use the target in §4.2 with $b=1.2$. The standard base $a=0$ has KL $1.44$. At $a=0.8$, KL $(0.8-1.2)^2=0.16$, its derivative $2(-0.4)=-0.8$. With learning rate 0.1, an exact-gradient step gives $a'=0.8-0.1(-0.8)=0.88$ and new KL $(0.88-1.2)^2=0.1024$. At $a=1.2$ the flow is exact. Although the target has covariance diagonal $(1,1+2b^2)=(1,3.88)$, it is not a product Gaussian: $\mathbb E[z_2\mid z_1]=1.2(z_1^2-1)$.

### Example 3 — Flow density inside an encoder

Using the affine-coupling numbers in §4.1, the base log density at $u$ equals $-1.837877-0.325=-2.162877$. The log determinant is $0.18131$, so transformed log density $\approx-2.34419$. Inverting gives $u_1=0.7$, $u_2=(-0.8875+0.408)e^{-0.18131}\approx-0.4$. With a hypothetical joint log density at this point of $-3.0$, the single-sample ELBO integrand is $-3-(-2.34419)=-0.65581$. A single integrand is not itself a certified lower bound; the expectation is.

### Example 4 — Gaussian VAE latent posterior

Use a one-dimensional latent model $p(z)=\mathcal N(0,1)$, $p(x\mid z)=\mathcal N(z,0.25)$, observed $x=2$. The posterior precision is $1+1/0.25=5$; its mean is $(2/0.25)/5=1.6$, posterior variance $1/5=0.2$. The marginal evidence is $x\sim\mathcal N(0,1.25)$, so

$$
\log p(2)=-\tfrac12[\log(2\pi\cdot1.25)+4/1.25]\approx-2.630510.
$$

For encoder $q=\mathcal N(1,0.25)$ (variance, not SD), compute

$$
\begin{aligned}
D_{\mathrm{KL}}(q\Vert p)&=\tfrac12\left[\log(0.2/0.25)+\frac{0.25+(1-1.6)^2}{0.2}-1\right]\\
&=\tfrac12[-0.223144+3.05-1]\approx0.913428,\\
\mathcal L&=-2.630510-0.913428=-3.543939.
\end{aligned}
$$

Using $z=1+0.5\epsilon$ with $\epsilon\sim\mathcal N(0,1)$ enables pathwise differentiation. The exact encoder gives zero KL and ELBO equal to log evidence. In a nonlinear VAE, $p(z\mid x)$ is generally not analytically Gaussian; the learned coupling flow can enrich $q_\phi(z\mid x)$.

## 7. Research connection

This mathematical decomposition supports three complementary research questions: (i) can structured flows reduce posterior approximation bias without dense Jacobians? (ii) can pilot-estimated controls reduce stochastic gradient error at the same total cost? (iii) can query-adaptive allocation reduce predictive MC error at fixed budget? These are hypotheses for broad models, not a claim of universal benefits.

### 7.1 Nonlinear amortized-inference pilot: reference evidence

In this controlled VAE-style inference experiment the decoder is fixed, not jointly learned:

$$
z_1,z_2\overset{iid}{\sim}\mathcal N(0,1),\qquad
x_1=z_1+\epsilon_1,\quad x_2=z_2+b(z_1^2-1)+\epsilon_2,\quad
\epsilon_i\overset{iid}{\sim}\mathcal N(0,\tau^2).
$$

Set $\tau=0.7$. Complete the square for the first coordinate:

$$
p(x_1)=\mathcal N(x_1;0,1+\tau^2),\quad
z_1\mid x_1\sim\mathcal N\left(\frac{x_1}{1+\tau^2},\frac{\tau^2}{1+\tau^2}\right).
$$

Marginalize $z_2$ analytically, obtaining

$$
p(x_2\mid z_1)=\mathcal N(x_2;b(z_1^2-1),1+\tau^2).
$$

Then

$$
p(x)=p(x_1)\int p(x_2\mid z_1)p(z_1\mid x_1)dz_1.
$$

For mean $m$ and SD $s$ of $z_1\mid x_1$, change variable $z_1=m+\sqrt2 s t$:

$$
p(x)\approx\frac{p(x_1)}{\sqrt\pi}\sum_{j=1}^{J}\omega_j p(x_2\mid m+\sqrt2s t_j),
$$

where $t_j,\omega_j$ are Gauss–Hermite nodes and weights. This is a numerical reference checked at 64, 128 and 256 nodes, not a symbolic exact integral.

The encoder is a two-hidden-layer MLP producing $\mu_\phi(x)$, bounded $\log s_\phi(x)$, and shear coefficient $a_\phi(x)$. Let $u=\mu_\phi(x)+s_\phi(x)\odot\epsilon$, $\epsilon\sim\mathcal N(0,I_2)$; the flow encoder maps $z=f_{a_\phi(x)}(u)$, while the diagonal encoder uses $z=u$. The shear Jacobian determinant is one, hence

$$
\log q_\phi(z\mid x)=-\log(2\pi)-\tfrac12\|\epsilon\|^2-\sum_{j=1}^2\log s_{\phi,j}(x).
$$

Both train using stochastic maximization of $\mathbb E_{q_\phi}[\log p(x\mid z)+\log p(z)-\log q_\phi(z\mid x)]$. Held-out posterior KL is estimated by the quadrature log evidence minus the MC ELBO. It includes both approximation and amortization gaps and some optimization error; this pilot does not separate those components.
