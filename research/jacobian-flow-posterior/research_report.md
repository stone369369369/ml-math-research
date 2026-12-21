# Jacobian-Aware Normalizing Flows for Accurate and Efficient Variational Posterior Inference
## 基于 Jacobian 变量代换的归一化流与高效变分后验推断研究

**Research portfolio manuscript — 21 December 2026**

### Abstract / 摘要

Variational inference reduces posterior approximation to optimization but can incur substantial approximation error when a Gaussian family cannot represent nonlinear dependencies or multiple modes. This study investigates normalizing flows with affine coupling transformations whose log-density correction is computed from triangular Jacobians. It derives the change-of-variables formula and the flow evidence lower bound (ELBO), demonstrates invertibility and density normalization, and verifies analytical derivatives using NumPy finite differences and PyTorch automatic differentiation. An empirical study compares mean-field and full-covariance Gaussian baselines with four RealNVP configurations across three tractable targets. Reverse KL, forward KL, moment errors, training cost, and log-volume diagnostics are evaluated. The objective is not to establish universal flow superiority but to characterize where added posterior flexibility repays its computational cost and where reverse-KL optimization can fail.

中文：本研究把重积分中的变量代换公式应用于变分推断，通过可逆变换扩大后验表示能力。独立检验 Jacobian、对数行列式与反向传播，并使用已知真实密度的基准比较近似误差及训练成本。此研究属于可复现科研训练，非同行评议发表论文。

### Research question and hypotheses / 科研问题

Can flexible, Jacobian-based transformations improve posterior approximation accuracy under a limited computational budget?

- **H1 (expressivity):** a nonlinear flow may decrease KL for curved posteriors compared with Gaussian families; full Gaussian should remain competitive on Gaussian targets.
- **H2 (cost):** increasing coupling depth increases parameters and per-update work, so deeper need not be preferable at a fixed resource limit.
- **H3 (robustness):** bounding the log-scale limits each layer's volume expansion, but does not guarantee good conditioning, global optimization, or multimodal coverage.

The contribution here is a transparent comparative study and diagnostic framework, not a new family of normalizing flows. The underlying change-of-variables and affine coupling methodology are established in [1–3].

## 1. Mathematical Definition — 数学定义

### 1.1 Bayesian posterior and variational inference

Let observations be $`x`$, latent variables $`z\in\mathbb R^d`$, and model parameters $`\theta`$. Bayes' rule is

```math
p_\theta(z\mid x)=\frac{p_\theta(x,z)}{p_\theta(x)},\qquad p_\theta(x)=\int_{\mathbb R^d}p_\theta(x,z)\,dz.
```

The posterior is fixed for a given model and observation. A tractable variational density $`q_\phi(z\mid x)`$ approximates it:

```math
\phi^*=\arg\min_\phi D_{\mathrm{KL}}(q_\phi\|p_\theta(\cdot\mid x)),\qquad D_{\mathrm{KL}}(q\|p)=\int q(z)\log\frac{q(z)}{p(z)}\,dz.
```

Mean-field Gaussian $`q(z)=\mathcal N(z;\mu,\operatorname{diag}(\sigma^2))`$ cannot model dependence. Full Gaussian $`\mathcal N(\mu,LL^T)`$ can model linear covariance but not arbitrary curved or multimodal shapes.

### 1.2 Flow and Jacobian

Choose a base density $`q_0`$, typically Gaussian. Apply $`K`$ differentiable invertible maps $`f_k:\mathbb R^d\to\mathbb R^d`$:

```math
z_0\sim q_0,\quad z_k=f_k(z_{k-1}),\quad z_K=f_K\circ\cdots\circ f_1(z_0).
```

```math
J_{f_k}(z_{k-1})=\left[\frac{\partial (f_k)_i}{\partial (z_{k-1})_j}\right]_{i,j=1}^d.
```

For a diffeomorphism, the transformed density is

```math
\boxed{\log q_K(z_K)=\log q_0(z_0)-\sum_{k=1}^K\log|\det J_{f_k}(z_{k-1})|.}
```

The determinant describes local volume change, not a probability; the absolute value makes orientation irrelevant. A negative log-determinant denotes contraction.

### 1.3 Affine coupling (RealNVP)

Split $`z=(z_A,z_B)`$ and define

```math
y_A=z_A,\qquad y_B=z_B\odot\exp(s_\phi(z_A))+t_\phi(z_A).
```

Here $`s,t`$ are neural functions with dimension $`|B|`$. For the controlled scale ablation, $`s=c\tanh(\tilde s)`$, with $`c\in\{1,3\}`$; $`c`$ is a chosen hyperparameter, not learned or adaptive. Alternating the split updates all coordinates.

## 2. Symbol Explanation — 数学符号

| Symbol | Shape/domain | Meaning |
|---|---|---|
| $`x`$ | observation | observed data / 观测数据 |
| $`z,z_k`$ | $`d\times1`$ | latent/parameter vector and intermediate transformed state / 潜变量 |
| $`\theta,\phi`$ | model/variational parameters | generative and approximation parameters / 生成与后验参数 |
| $`q_0,q_K,p`$ | nonnegative densities | base, transformed approximation, true posterior |
| $`\mu,\sigma`$ | $`d\times1`$, $`\sigma_i>0`$ | mean and diagonal standard deviations |
| $`L`$ | $`d\times d`$ triangular | Gaussian Cholesky factor, positive diagonal |
| $`\epsilon`$ | $`\mathcal N(0,I_d)`$ | reparameterization noise |
| $`f_k,J_{f_k}`$ | map, $`d\times d`$ | reversible transformation, derivative matrix |
| $`K`$ | integer | number of coupling layers |
| $`s,t`$ | $`d_B\times1`$ ($`d_B`$ is block B size) | log-scale and translation functions |
| $`c`$ | positive scalar | maximum absolute element of coupling log-scale |
| $`\odot`$ | elementwise product | Hadamard product |
| $`\ell`$ | scalar | accumulated log absolute determinant |
| $`\mathcal L`$ | scalar | ELBO, to maximize |
| $`M`$ | positive integer | Monte Carlo sample count |

## 3. Step-by-Step Derivation — 逐步数学推导

### 3.1 Change of variables: 1D then dD

For increasing scalar $`y=f(z)`$, equality of mass on corresponding intervals gives

```math
q_y(y)\,dy=q_z(z)\,dz.
```

Because $`dy=f'(z)dz`$, the density becomes $`q_y(y)=q_z(f^{-1}(y))/|f'(f^{-1}(y))|`$ (the absolute value also covers decreasing functions).

For $`d`$ dimensions, linearize a small neighborhood: $`\Delta y\approx J_f(z)\Delta z`$. Its volume transforms by $`|\det J_f(z)|`$. The multivariable change-of-variables theorem gives

```math
\int_{f(A)}q_y(y)dy=\int_A q_y(f(z))|\det J_f(z)|dz=\int_Aq_z(z)dz.
```

Equality for measurable $`A`$ yields

```math
q_y(f(z))=q_z(z)|\det J_f(z)|^{-1}.
```

#### 3.1.1 Detailed scalar derivation from a cumulative distribution

Let $`Z`$ have density $`q_0`$ and let $`Y=f(Z)`$, where $`f`$ is a differentiable bijection with nonzero derivative and differentiable inverse $`g=f^{-1}`$.

**Case I: increasing $`f`$.** The event $`f(Z)\le y`$ is equivalent to $`Z\le g(y)`$. Therefore,

```math
\begin{aligned}
F_Y(y)
&=\Pr(Y\le y)\\
&=\Pr(f(Z)\le y)\\
&=\Pr(Z\le g(y))\\
&=\int_{-\infty}^{g(y)}q_0(u)\,du.
\end{aligned}
```

Apply the fundamental theorem of calculus and the chain rule:

```math
\begin{aligned}
q_Y(y)
&=\frac{d}{dy}F_Y(y)\\
&=\frac{d}{dg(y)}\left[\int_{-\infty}^{g(y)}q_0(u)\,du\right]\frac{dg(y)}{dy}\\
&=q_0(g(y))g'(y).
\end{aligned}
```

To calculate the inverse derivative, differentiate $`f(g(y))=y`$:

```math
f'(g(y))g'(y)=1
\quad\Longrightarrow\quad
g'(y)=\frac1{f'(g(y))}.
```

For a decreasing $`f`$, the event becomes $`Z\ge g(y)`$, and differentiation of $`\int_{g(y)}^\infty q_0(u)du`$ instead gives $`-q_0(g(y))g'(y)`$. Since $`g'(y)<0`$ in this case, the density is again nonnegative. Combining the two cases yields

```math
\boxed{q_Y(y)=q_0(g(y))|g'(y)|
=\frac{q_0(z)}{|f'(z)|},\qquad z=g(y).}
```

The formula holds almost everywhere (a density is only determined up to null sets); if the densities are continuous, it can be read pointwise. The absolute value is necessary because a derivative may reverse orientation, whereas probability mass and volume are nonnegative.

中文：从累计分布函数开始求导，先使用微积分基本定理，再使用链式法则和反函数求导，得到一维变量代换公式。

#### 3.1.2 Detailed multivariate derivation: local volume and probability conservation

Write $`z=(z_1,\ldots,z_d)^T`$, $`y=f(z)=(f_1(z),\ldots,f_d(z))^T`$, and $`g=f^{-1}`$. Here the subscripts on components denote coordinates, not flow-layer indices.

The first-order multivariate Taylor expansion is

```math
f(z+\Delta z)=f(z)+J_f(z)\Delta z+o(\|\Delta z\|),
```

where

```math
J_f(z)=\begin{bmatrix}
\partial f_1/\partial z_1&\cdots&\partial f_1/\partial z_d\\
\vdots&\ddots&\vdots\\
\partial f_d/\partial z_1&\cdots&\partial f_d/\partial z_d
\end{bmatrix}\in\mathbb R^{d\times d}.
```

For a small rectangular volume of side lengths $`h_1,\ldots,h_d`$, the original volume is $`\prod_{i=1}^d h_i`$. The linearized transformation maps its edge-vector matrix $`\operatorname{diag}(h_1,\ldots,h_d)`$ to $`J_f(z)\operatorname{diag}(h_1,\ldots,h_d)`$. Its transformed parallelepiped has volume

```math
\left|\det\left(J_f(z)\operatorname{diag}(h_1,\ldots,h_d)\right)\right|
=|\det J_f(z)|\prod_{i=1}^d h_i.
```

The exact integral identity for a $`C^1`$ diffeomorphism follows from the multivariate change-of-variables theorem, rather than from a finite-size linear approximation. For every measurable set $`A`$,

```math
\begin{aligned}
\Pr(Z\in A)&=\int_Aq_0(z)\,dz,\\
\Pr(Y\in f(A))&=\int_{f(A)}q_1(y)\,dy\\
&=\int_A q_1(f(z))|\det J_f(z)|\,dz.
\end{aligned}
```

These first two probabilities are equal because $`Y=f(Z)`$ is bijective. Subtracting the integrals gives

```math
\int_A[q_0(z)-q_1(f(z))|\det J_f(z)|]\,dz=0.
```

As this holds for every measurable $`A`$, the integrand vanishes almost everywhere. Rearranging yields

```math
q_1(f(z))=\frac{q_0(z)}{|\det J_f(z)|}.
```

Equivalently, differentiation of $`g(f(z))=z`$ gives

```math
J_g(f(z))J_f(z)=I_d,\qquad J_g(f(z))=J_f(z)^{-1}.
```

Take determinants and absolute values:

```math
|\det J_g(f(z))|\,|\det J_f(z)|=1.
```

Therefore both forward and inverse expressions agree:

```math
\boxed{q_1(y)=q_0(g(y))|\det J_g(y)|
=\frac{q_0(z)}{|\det J_f(z)|}.}
```

A flow with a large local volume expansion has lower density at the transformed point, and a contraction increases density there; the mass of corresponding regions is preserved. This result assumes invertibility and nonzero Jacobian determinants, not merely differentiability.

### 3.2 Composition: why determinants become a sum

The chain rule yields

```math
J_F(z_0)=J_{f_K}(z_{K-1})\cdots J_{f_1}(z_0).
```

By multiplicativity of determinants,

```math
|\det J_F|=\prod_{k=1}^K|\det J_{f_k}|.
```

Taking logarithms and subtracting from $`\log q_0`$ gives the boxed log-density in §1.2. Log space avoids explicitly multiplying many potentially large or small determinants.

#### 3.2.1 Density recurrence: from one layer to K layers

Let $`f_k`$ be the $`k`$th diffeomorphism, $`z_k=f_k(z_{k-1})`$, and define

```math
D_k=|\det J_{f_k}(z_{k-1})|>0,\qquad a_k=\log D_k.
```

**First transformation:**

```math
q_1(z_1)=q_0(z_0)D_1^{-1}=\frac{q_0(z_0)}{D_1}.
```

**Second transformation:**

```math
\begin{aligned}
q_2(z_2)&=\frac{q_1(z_1)}{D_2}\\
&=\frac{q_0(z_0)/D_1}{D_2}\\
&=\frac{q_0(z_0)}{D_1D_2}.
\end{aligned}
```

**Third transformation:**

```math
\begin{aligned}
q_3(z_3)&=\frac{q_2(z_2)}{D_3}\\
&=\frac{q_0(z_0)/(D_1D_2)}{D_3}\\
&=\frac{q_0(z_0)}{D_1D_2D_3}.
\end{aligned}
```

For general $`k`$, the one-layer change of variables gives $`q_k(z_k)=q_{k-1}(z_{k-1})/D_k`$. Repeated substitution gives

```math
q_K(z_K)=q_0(z_0)\prod_{k=1}^K D_k^{-1}
=\frac{q_0(z_0)}{\prod_{k=1}^K D_k}.
```

Now take logarithms at points with positive base density. Each flow in this study starts from a Gaussian, so its base density is positive everywhere.

```math
\begin{aligned}
\log q_K(z_K)
&=\log\left(\frac{q_0(z_0)}{\prod_{k=1}^K D_k}\right)\\
&=\log q_0(z_0)-\log\left(\prod_{k=1}^K D_k\right)\\
&=\log q_0(z_0)-\log(D_1D_2\cdots D_K)\\
&=\log q_0(z_0)-(\log D_1+\log D_2+\cdots+\log D_K)\\
&=\log q_0(z_0)-\sum_{k=1}^K\log D_k\\
&=\boxed{\log q_0(z_0)-\sum_{k=1}^K
\log|\det J_{f_k}(z_{k-1})|}.
\end{aligned}
```

The inner determinant is a scalar representing the volume change of one layer; the outer summation runs over the $`K`$ sequential layers. The negative sign arises from division by the volume, not an arbitrary modeling convention.

#### 3.2.2 Alternative derivation from the multivariable chain rule

For a two-layer composition $`F=f_2\circ f_1`$, differentiate its $`i`$th output with respect to its $`j`$th input:

```math
\frac{\partial (z_2)_i}{\partial(z_0)_j}
=\sum_{r=1}^d
\underbrace{\frac{\partial(z_2)_i}{\partial(z_1)_r}}_{(J_{f_2})_{ir}}
\underbrace{\frac{\partial(z_1)_r}{\partial(z_0)_j}}_{(J_{f_1})_{rj}}.
```

By the definition of matrix multiplication, this equals the $`(i,j)`$ entry of $`J_{f_2}(z_1)J_{f_1}(z_0)`$. With three layers, the complete intermediate-index calculation is

```math
\frac{\partial(z_3)_i}{\partial(z_0)_j}
=\sum_{r=1}^d\sum_{s=1}^d
\frac{\partial(z_3)_i}{\partial(z_2)_r}
\frac{\partial(z_2)_r}{\partial(z_1)_s}
\frac{\partial(z_1)_s}{\partial(z_0)_j}.
```

Consequently

```math
J_F(z_0)=J_{f_K}(z_{K-1})\cdots J_{f_2}(z_1)J_{f_1}(z_0).
```

The order matters for the matrices themselves: the rightmost Jacobian acts on the input perturbation first. The determinant property $`\det(AB)=\det(A)\det(B)`$ nevertheless allows scalar multiplication:

```math
\begin{aligned}
\det J_F(z_0)&=\prod_{k=1}^K\det J_{f_k}(z_{k-1}),\\
|\det J_F(z_0)|&=\prod_{k=1}^K|\det J_{f_k}(z_{k-1})|,\\
\log|\det J_F(z_0)|&=\sum_{k=1}^K\log|\det J_{f_k}(z_{k-1})|.
\end{aligned}
```

Substitute into the single composite change-of-variables formula
$`\log q_K(z_K)=\log q_0(z_0)-\log|\det J_F(z_0)|`$ to recover the same result independently.

**Induction check.** The recurrence holds for $`K=1`$ by the change-of-variables theorem. Assume $`\log q_m=\log q_0-\sum_{k=1}^m a_k`$. The next layer satisfies $`\log q_{m+1}=\log q_m-a_{m+1}=\log q_0-\sum_{k=1}^{m+1}a_k`$. Therefore it holds for every positive integer $`K`$.

中文：这里有两种等价推导。第一种逐层递推概率密度，第二种通过多元链式法则求整个复合变换的 Jacobian，然后利用行列式乘法性质。两种方法最终都将乘积转换为对数求和。

### 3.3 Coupling Jacobian and complexity

Differentiate each output block with respect to both inputs:

```math
\frac{\partial y_A}{\partial z_A}=I,\quad \frac{\partial y_A}{\partial z_B}=0,
```

```math
\frac{\partial y_B}{\partial z_B}=\operatorname{diag}(e^s),\quad
\frac{\partial(y_B)_i}{\partial(z_A)_j}=(z_B)_i e^{s_i}\frac{\partial s_i}{\partial(z_A)_j}+\frac{\partial t_i}{\partial(z_A)_j}.
```

Therefore

```math
J_f=\begin{bmatrix}I&0\\C&\operatorname{diag}(e^s)\end{bmatrix},\qquad
\det J_f=\prod_{i\in B}e^{s_i},\qquad \boxed{\log|\det J_f|=\sum_{i\in B}s_i.}
```

No dense determinant or inverse matrix is constructed. The determinant reduction costs $`O(|B|)`$ once scales are computed, versus $`O(d^3)`$ for generic dense LU determinant decomposition plus the cost of forming the Jacobian. Network evaluation and backpropagation are additional costs; the complete flow is not generically $`O(d)`$.

#### 3.3.1 Component-by-component derivation of the affine coupling determinant

In two dimensions consider $`f(u,v)=(y_1,y_2)`$, where

```math
y_1=u,\qquad y_2=v\exp(s(u))+t(u).
```

Compute all four partial derivatives separately:

```math
\begin{aligned}
\frac{\partial y_1}{\partial u}&=\frac{\partial u}{\partial u}=1,\\
\frac{\partial y_1}{\partial v}&=\frac{\partial u}{\partial v}=0,\\
\frac{\partial y_2}{\partial u}
&=v\frac{d\exp(s(u))}{du}+\frac{dt(u)}{du}\\
&=v\exp(s(u))s'(u)+t'(u),\\
\frac{\partial y_2}{\partial v}
&=\frac{\partial v}{\partial v}\exp(s(u))
+v\underbrace{\frac{\partial\exp(s(u))}{\partial v}}_{0}
+\underbrace{\frac{\partial t(u)}{\partial v}}_{0}\\
&=\exp(s(u)).
\end{aligned}
```

Assemble the Jacobian:

```math
J_f=\begin{bmatrix}
1&0\\
v e^{s(u)}s'(u)+t'(u)&e^{s(u)}
\end{bmatrix}.
```

Use the ordinary two-by-two determinant formula $`ad-bc`$:

```math
\begin{aligned}
\det J_f
&=1\cdot e^{s(u)}-0\cdot(ve^{s(u)}s'(u)+t'(u))\\
&=e^{s(u)}>0,\\
\log|\det J_f|&=\log(e^{s(u)})=s(u).
\end{aligned}
```

For $`d_A`$ unchanged coordinates and $`d_B`$ transformed coordinates, let $`C=\partial y_B/\partial z_A`$ and $`D=\operatorname{diag}(e^{s_1},\ldots,e^{s_{d_B}})`$. The entire block derivative is triangular, even though $`C`$ can be dense. Multiply on the left by a block lower-triangular elimination matrix:

```math
\underbrace{\begin{bmatrix}I&0\\-C&I\end{bmatrix}}_{E}
\underbrace{\begin{bmatrix}I&0\\C&D\end{bmatrix}}_{J_f}
=\begin{bmatrix}I&0\\0&D\end{bmatrix}.
```

Since $`\det E=1`$, this implies

```math
\det J_f=\det I\,\det D=\prod_{i=1}^{d_B}e^{s_i}
=\exp\left(\sum_{i=1}^{d_B}s_i\right).
```

Thus

```math
\boxed{\log|\det J_f|=\sum_{i=1}^{d_B}s_i}.
```

Substitute this into the full $`K`$-layer flow density:

```math
\boxed{\log q_K(z_K)=\log q_0(z_0)-
\sum_{k=1}^K\sum_{i=1}^{d_{B_k}}
s_{k,i}((z_{k-1})_{A_k}).}
```

The **outer sum** runs over flow layers; the **inner sum** runs over transformed coordinates within layer $`k`$. In the two-dimensional experiment one coordinate is transformed per layer, so each inner sum contains one entry. This double summation is the direct mathematical basis of the accumulated scalar log-determinant in the PyTorch implementation.

### 3.4 Derive the ELBO and its reparameterized estimator

Starting with KL:

```math
\begin{aligned}
D_{\mathrm{KL}}(q_K\|p_\theta(z\mid x))
&=\mathbb E_{q_K}[\log q_K(z)-\log p_\theta(x,z)+\log p_\theta(x)]\\
&=\log p_\theta(x)-\mathcal L(\theta,\phi).
\end{aligned}
```

Thus $`\mathcal L=\mathbb E_{q_K}[\log p_\theta(x,z_K)-\log q_K(z_K)]`$ and $`\mathcal L\le\log p_\theta(x)`$.

Substitute the transformed density:

```math
\mathcal L=\mathbb E_{z_0\sim q_0}\left[\log p_\theta(x,z_K)-\log q_0(z_0)+\sum_{k=1}^K\log|\det J_{f_k}|\right].
```

With $`z_0=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon`$ and $`\epsilon\sim\mathcal N(0,I)`$, this expectation is over parameter-independent noise. In this code the Gaussian base is instead written as a learned first affine transformation from standard normal, so its log-determinant is included in the total $`\ell`$:

```math
\widehat{\mathcal L}=\frac1M\sum_{m=1}^M[\log p_\theta(x,F_\phi(\epsilon_m))-\log\mathcal N(\epsilon_m;0,I)+\ell_\phi(\epsilon_m)].
```

For differentiable integrands dominated locally by an integrable envelope (so derivative and expectation may interchange), the pathwise gradient is

```math
\nabla_\phi\mathcal L=\mathbb E_\epsilon\left[J_{F_\phi,\phi}(\epsilon)^T\nabla_z\log p_\theta(x,z)\big|_{z=F_\phi(\epsilon)}+\nabla_\phi\ell_\phi(\epsilon)\right].
```

Here the derivative of total $`\ell`$ includes dependence of every intermediate state on $`\phi`$. The minus sign in the density becomes a plus sign in the ELBO. The benchmark minimizes Monte Carlo reverse KL because its target $`p(z)`$ is normalized; in ordinary VI, one substitutes the unnormalized joint in the objective, which differs only by a constant for fixed model parameters.

#### 3.4.1 Expand reverse KL from the integral definition

Assume $`0<p_\theta(x)<\infty`$, and that the relevant expectations and KL are finite. With $`q=q_K(\cdot\mid x)`$,

```math
\begin{aligned}
D_{\rm KL}(q\|p_\theta(\cdot\mid x))
&=\int q(z)\log\left(\frac{q(z)}{p_\theta(z\mid x)}\right)dz\\
&=\int q(z)[\log q(z)-\log p_\theta(z\mid x)]\,dz\\
&=\int q(z)[\log q(z)-\log p_\theta(x,z)+\log p_\theta(x)]\,dz\\
&=\int q(z)\log q(z)\,dz-\int q(z)\log p_\theta(x,z)\,dz\\
&\qquad+\log p_\theta(x)\underbrace{\int q(z)dz}_{1}\\
&=\log p_\theta(x)-\int q(z)[\log p_\theta(x,z)-\log q(z)]\,dz.
\end{aligned}
```

Define the integral on the last line as $`\mathcal L(\theta,\phi)`$; this gives the exact identity
$`\log p_\theta(x)=\mathcal L(\theta,\phi)+D_{\rm KL}(q\|p_\theta(\cdot\mid x))`$.

As $`p_\theta(x,z)=p_\theta(x\mid z)p_\theta(z)`$, the ELBO can also be decomposed as

```math
\begin{aligned}
\mathcal L
&=\mathbb E_q[\log p_\theta(x\mid z)+\log p_\theta(z)-\log q(z)]\\
&=\mathbb E_q[\log p_\theta(x\mid z)]
-\mathbb E_q\left[\log\frac{q(z)}{p_\theta(z)}\right]\\
&=\underbrace{\mathbb E_q[\log p_\theta(x\mid z)]}_{\text{expected reconstruction log-likelihood}}
-\underbrace{D_{\rm KL}(q\|p_\theta(z))}_{\text{prior regularization}}.
\end{aligned}
```

#### 3.4.2 Insert the Jacobian correction into the ELBO

Let $`F=f_K\circ\cdots\circ f_1`$. Start from the integral over $`z_K`$:

```math
\mathcal L=\int q_K(z_K)[\log p_\theta(x,z_K)-\log q_K(z_K)]\,dz_K.
```

Apply the variable substitution $`z_K=F(z_0)`$ with $`dz_K=|\det J_F(z_0)|dz_0`$:

```math
\begin{aligned}
\mathcal L
&=\int q_K(F(z_0))|\det J_F(z_0)|\\
&\qquad \times[\log p_\theta(x,F(z_0))-\log q_K(F(z_0))]\,dz_0\\
&=\int q_0(z_0)[\log p_\theta(x,F(z_0))-\log q_K(F(z_0))]\,dz_0.
\end{aligned}
```

Use the log-density formula derived in §3.2.1:

```math
\begin{aligned}
\mathcal L
&=\int q_0(z_0)\bigg[\log p_\theta(x,F(z_0))\\
&\qquad-\left(\log q_0(z_0)-\sum_{k=1}^K\log|\det J_{f_k}(z_{k-1})|\right)\bigg]dz_0\\
&=\boxed{\mathbb E_{q_0}\left[
\log p_\theta(x,z_K)-\log q_0(z_0)
+\sum_{k=1}^K\log|\det J_{f_k}(z_{k-1})|
\right]}.
\end{aligned}
```

The minus sign of the density correction becomes a plus sign in the maximization objective because the ELBO subtracts the transformed log density.

An equivalent entropy relation, when both sides are finite, is
$`H(q_K)=H(q_0)+\mathbb E_{q_0}[\sum_k\log|\det J_{f_k}|]`$.
It explains how flow geometry changes entropy, but a larger determinant alone cannot guarantee a larger ELBO: the expected log joint also changes.

#### 3.4.3 Reparameterized differentiation through every flow layer

For a diagonal Gaussian base, $`z_0=\mu+\sigma\odot\epsilon`$ and $`\epsilon\sim\mathcal N(0,I_d)`$, with $`\sigma_i>0`$. Its density evaluated on a sampled point is

```math
\begin{aligned}
\log q_0(z_0)
&=-\frac d2\log(2\pi)-\sum_{i=1}^d\log\sigma_i
-\frac12\sum_{i=1}^d\left(\frac{(z_0)_i-\mu_i}{\sigma_i}\right)^2\\
&=-\frac d2\log(2\pi)-\sum_{i=1}^d\log\sigma_i-\frac12\|\epsilon\|^2\\
&=\log\mathcal N(\epsilon;0,I_d)-\sum_{i=1}^d\log\sigma_i.
\end{aligned}
```

Let $`\ell_k=\log|\det J_{f_k}(z_{k-1})|`$ for the coupling layers. Including the base affine contribution $`\ell_0=\sum_i\log\sigma_i`$, one sample contributes

```math
h_\phi(\epsilon)=\log p_\theta(x,z_K)-\log\mathcal N(\epsilon;0,I_d)+\ell_0+\sum_{k=1}^{K}\ell_k.
```

For a variational parameter $`\phi_j`$, hold the sampled $`\epsilon`$ fixed and define the state sensitivity $`v_{k,j}=d z_k/d\phi_j\in\mathbb R^d`$. The chain rule gives

```math
\begin{aligned}
v_{0,j}&=\frac{\partial\mu}{\partial\phi_j}
+\frac{\partial\sigma}{\partial\phi_j}\odot\epsilon,\\
v_{k,j}&=J_{f_k}(z_{k-1})v_{k-1,j}
+\left.\frac{\partial f_k(z_{k-1};\phi)}{\partial\phi_j}\right|_{z_{k-1}\ \mathrm{fixed}}.
\end{aligned}
```

The total derivative of each log-determinant is

```math
\frac{d\ell_k}{d\phi_j}
=(\nabla_{z_{k-1}}\ell_k)^Tv_{k-1,j}
+\left.\frac{\partial\ell_k}{\partial\phi_j}\right|_{z_{k-1}\ \mathrm{fixed}}.
```

Consequently, for fixed $`\theta`$ and independent variational parameters,

```math
\frac{\partial h_\phi}{\partial\phi_j}
=(\nabla_{z_K}\log p_\theta(x,z_K))^Tv_{K,j}+
\frac{\partial\ell_0}{\partial\phi_j}+
\sum_{k=1}^K\frac{d\ell_k}{d\phi_j}.
```

Take the expectation over fixed-distribution noise to obtain $`\partial\mathcal L/\partial\phi_j`$, provided derivative-expectation interchange is justified. Replace the expectation by the mean of $`M`$ IID samples for the Monte Carlo pathwise gradient. This formula makes clear that autodiff must backpropagate through both the transformed latent state and its log-density correction; differentiating only the likelihood is incomplete.

For a generic nonsingular matrix $`J(\phi)`$ of constant determinant sign locally, the additional identity
$`\frac{d}{d\phi_j}\log|\det J|=\operatorname{tr}(J^{-1}\frac{dJ}{d\phi_j})`$ follows from Jacobi's determinant derivative. RealNVP avoids forming this dense inverse: its triangular log-determinant is the sum of the log-scale outputs, whose derivatives are computed directly.

## 4. Intermediate Calculations — 中间计算过程

Consider a scalar conditioner and two latent coordinates:

```math
f(u,v)=(u,ve^{0.3\tanh u}+0.5u^2).
```

At $`z_0=(1,2)`$:

1. $`\tanh(1)=0.76159416`$, so $`s=0.22847825`$.
2. $`e^s\approx1.25669`$, $`t=0.5`$.
3. $`z_1=(1,2e^s+0.5)\approx(1,3.01337)`$.
4. $`s'(1)=0.3(1-\tanh^2(1))\approx0.1259923`$; $`t'(1)=1`$.
5. Jacobian lower-left entry: $`2e^{0.22847825}(0.1259923)+1\approx1.31667`$.

```math
J_f\approx\begin{bmatrix}1&0\\1.31667&1.25669\end{bmatrix},\quad \det J_f\approx1.25669,\quad\log|\det J_f|=0.22847825.
```

For standard 2D Gaussian base,

```math
\log q_0(1,2)=-\log(2\pi)-\tfrac12(1^2+2^2)=-4.33787707,
```

```math
\log q_1(z_1)=-4.33787707-0.22847825=-4.56635532.
```

Inverse check: $`v=(z_{1,2}-0.5)e^{-0.22847825}=2`$. See the exact numerical output in `results/verification.json`.

ELBO sign check: if $`\log p(x,z_1)=-6`$, this sample contributes $`-6-(-4.56635532)=-1.43364468`$; omitting the Jacobian would incorrectly give $`-1.66212293`$.

### 4.1 Complete two-layer numerical derivation: Jacobian, product and log-sum agreement

This independent worked example validates the exact algebra of the central formula with two alternating affine coupling layers. It is a hand-checkable calculation, not an additional training experiment.

Let $`z_0=(u,v)^T=(1,2)^T`$ and $`q_0=\mathcal N(0,I_2)`$.

**Layer 1, update the second coordinate.** Choose $`s_1(u)=\log 2`$ and $`t_1(u)=u`$:

```math
f_1(u,v)=\begin{bmatrix}u\\v\exp(\log2)+u\end{bmatrix}
=\begin{bmatrix}u\\2v+u\end{bmatrix}.
```

Substitute the sample:

```math
z_1=\begin{bmatrix}1\\2(2)+1\end{bmatrix}
=\begin{bmatrix}1\\5\end{bmatrix}.
```

Differentiate each coordinate:

```math
J_{f_1}=\begin{bmatrix}
\partial u/\partial u & \partial u/\partial v\\
\partial(2v+u)/\partial u & \partial(2v+u)/\partial v
\end{bmatrix}
=\begin{bmatrix}1&0\\1&2\end{bmatrix}.
```

Compute the determinant:

```math
\det J_{f_1}=1(2)-0(1)=2,\qquad a_1=\log2\approx0.69314718.
```

**Layer 2, update the first coordinate.** Write $`z_1=(a,b)^T`$ and use $`s_2(b)=\log3`$ and $`t_2(b)=b`$:

```math
f_2(a,b)=\begin{bmatrix}3a+b\\b\end{bmatrix},\qquad
z_2=\begin{bmatrix}3(1)+5\\5\end{bmatrix}=\begin{bmatrix}8\\5\end{bmatrix}.
```

The partial derivatives are

```math
J_{f_2}=\begin{bmatrix}3&1\\0&1\end{bmatrix},\quad
\det J_{f_2}=3(1)-1(0)=3,\quad a_2=\log3\approx1.09861229.
```

**Step 3, form the complete Jacobian in the correct order.**

```math
\begin{aligned}
J_F&=J_{f_2}J_{f_1}\\
&=\begin{bmatrix}3&1\\0&1\end{bmatrix}
\begin{bmatrix}1&0\\1&2\end{bmatrix}\\
&=\begin{bmatrix}
3(1)+1(1)&3(0)+1(2)\\
0(1)+1(1)&0(0)+1(2)
\end{bmatrix}\\
&=\begin{bmatrix}4&2\\1&2\end{bmatrix}.
\end{aligned}
```

Its determinant is $`4(2)-2(1)=6`$. The direct determinant and the product of individual determinants agree:
$`\det J_F=6=3\cdot2`$.

**Step 4, calculate the original and transformed densities.**

```math
\begin{aligned}
q_0(1,2)&=\frac{1}{2\pi}\exp\left(-\frac12(1^2+2^2)\right)\\
&=\frac{e^{-2.5}}{2\pi}\approx0.0130642333,\\
\log q_0(1,2)&=-\log(2\pi)-2.5\approx-4.3378770664.
\end{aligned}
```

First layer: $`q_1(1,5)=q_0(1,2)/2`$:

```math
\log q_1(1,5)=-4.3378770664-0.6931471806
=-5.0310242470.
```

Second layer: $`q_2(8,5)=q_1(1,5)/3`$:

```math
\begin{aligned}
\log q_2(8,5)
&=-5.0310242470-1.0986122887\\
&=\boxed{-6.1296365356}.
\end{aligned}
```

Evaluate the same density with the flow formula:

```math
\begin{aligned}
\log q_2(z_2)
&=\log q_0(z_0)-\sum_{k=1}^2 a_k\\
&=-4.3378770664-(0.6931471806+1.0986122887)\\
&=-4.3378770664-\log6\\
&=-6.1296365356.
\end{aligned}
```

Finally $`q_2(z_2)=e^{-6.1296365356}\approx0.0021773722`$. Both methods agree because $`q_2=q_0/6`$: the composite map expanded local area sixfold.

| Quantity | Result |
|---|---|
| Base sample | $`(1,2)^T`$ |
| Layer 1 sample | $`(1,5)^T`$ |
| Layer 2 sample | $`(8,5)^T`$ |
| Layer 1 determinant | $`2`$ |
| Layer 2 determinant | $`3`$ |
| Composite determinant | $`6`$ |
| Sum of log-determinants | $`1.7917594692`$ |
| Final log-density | $`-6.1296365356`$ |

**Step 5, reverse the flow.** First invert the last layer: $`b=5`$, $`a=(8-5)/3=1`$. Then invert the first layer: $`u=a=1`$, $`v=(b-u)/2=(5-1)/2=2`$. Thus the original sample is recovered exactly.

**Step 6, independent Gaussian sanity check.** Because this particular composite map is linear, its pushforward is $`\mathcal N(0,AA^T)`$ for $`A=J_F`$. Direct matrix multiplication gives

```math
AA^T=\begin{bmatrix}4&2\\1&2\end{bmatrix}
\begin{bmatrix}4&1\\2&2\end{bmatrix}
=\begin{bmatrix}20&8\\8&5\end{bmatrix},
```

whose determinant is $`20(5)-8^2=36`$. Its inverse is $`\frac1{36}\begin{bmatrix}5&-8\\-8&20\end{bmatrix}`$. Evaluate the Mahalanobis term at $`(8,5)^T`$:

```math
\begin{aligned}
z_2^T(AA^T)^{-1}z_2
&=\frac1{36}[8,5]\begin{bmatrix}40-40\\-64+100\end{bmatrix}\\
&=\frac{180}{36}=5.
\end{aligned}
```

The direct bivariate Gaussian log-density is

```math
-\log(2\pi)-\tfrac12\log36-\tfrac12(5)
=-6.1296365356,
```

providing a third independent derivation of the same value.

### 4.2 Worked ELBO arithmetic and sign check for the two-layer example

Suppose the illustrative joint log-density at the final state is $`\log p_\theta(x,z_2)=-9`$. This is a chosen arithmetic value, not an experimental measurement.

Using the final transformed density,

```math
\begin{aligned}
\widehat{\mathcal L}_1
&=\log p_\theta(x,z_2)-\log q_2(z_2)\\
&=-9-(-6.1296365356)\\
&=-2.8703634644.
\end{aligned}
```

Using the base density plus Jacobian terms,

```math
\begin{aligned}
\widehat{\mathcal L}_1
&=-9-(-4.3378770664)+0.6931471806+1.0986122887\\
&=-2.8703634644.
\end{aligned}
```

Omitting both log-determinants would instead produce $`-9+4.3378770664=-4.6621229336`$, which differs from the correct sample contribution by $`\log6=1.7917594692`$. This establishes the importance of the correction for the objective used in variational learning.

## 5. Mathematical Proof — 数学证明

The five propositions below formalize the mathematical prerequisites and limits of the method. They are properties of established flow variational inference, not claims of new theorems.

### 5.1 Proposition 1 — Density normalization (probability conservation)

**Statement.** If $`q_0`$ is a probability density on $`\mathbb R^d`$ and $`F=f_K\circ\cdots\circ f_1`$ is a $`C^1`$ diffeomorphism of $`\mathbb R^d`$ onto itself, then $`q_K(y)=q_0(F^{-1}(y))|\det J_{F^{-1}}(y)|`$ is a probability density.

**Proof.**

1. $`q_0(F^{-1}(y))\ge0`$ and $`|\det J_{F^{-1}}(y)|>0`$, so $`q_K(y)\ge0`$.
2. Substitute $`y=F(z)`$, $`dy=|\det J_F(z)|dz`$.
3. Differentiating the identity $`F^{-1}(F(z))=z`$ gives $`J_{F^{-1}}(F(z))J_F(z)=I_d`$.
4. Taking determinants and absolute values yields $`|\det J_{F^{-1}}(F(z))|=1/|\det J_F(z)|`$.

Thus

```math
\begin{aligned}
\int_{\mathbb R^d} q_K(y)\,dy
&=\int_{\mathbb R^d}q_0(F^{-1}(F(z)))|\det J_{F^{-1}}(F(z))|\,|\det J_F(z)|dz\\
&=\int_{\mathbb R^d}q_0(z)\frac{|\det J_F(z)|}{|\det J_F(z)|}dz\\
&=\int_{\mathbb R^d}q_0(z)dz\\
&=1.
\end{aligned}
```

Nonnegativity and unit integral prove that $`q_K`$ is a probability density. $`\square`$

中文：密度的修正因子恰好抵消积分中的体积变化，因此概率归一化没有被破坏。

### 5.2 Proposition 2 — Invertibility of affine coupling

**Statement.** If $`s,t:\mathbb R^{d_A}\rightarrow\mathbb R^{d_B}`$ are finite-valued continuously differentiable functions, then

```math
f(z_A,z_B)=(z_A,\;z_B\odot e^{s(z_A)}+t(z_A))
```

is a diffeomorphism.

**Proof: explicit solution.** From $`y_A=z_A`$ obtain $`z_A=y_A`$. Then

```math
\begin{aligned}
y_B&=z_B\odot e^{s(y_A)}+t(y_A),\\
y_B-t(y_A)&=z_B\odot e^{s(y_A)},\\
(y_B-t(y_A))\odot e^{-s(y_A)}&=z_B.
\end{aligned}
```

Because every exponential is strictly positive, division is well-defined and the solution is unique for every $`y\in\mathbb R^d`$. Define

```math
g(y_A,y_B)=\left(y_A,(y_B-t(y_A))\odot e^{-s(y_A)}\right).
```

Check both compositions (elementwise operations):

```math
\begin{aligned}
g(f(z))_B
&=[z_B\odot e^{s(z_A)}+t(z_A)-t(z_A)]\odot e^{-s(z_A)}\\
&=z_B\odot e^0=z_B;\\
f(g(y))_B
&=[(y_B-t(y_A))\odot e^{-s(y_A)}]\odot e^{s(y_A)}+t(y_A)\\
&=y_B-t(y_A)+t(y_A)=y_B.
\end{aligned}
```

The first blocks are unchanged. Therefore $`g\circ f=I`$ and $`f\circ g=I`$, proving bijectivity and $`g=f^{-1}`$. Both maps are continuously differentiable; also $`\det J_f=e^{\sum_i s_i}>0`$. A composition is invertible, with inverse applied in reverse order:

```math
F^{-1}=f_1^{-1}\circ f_2^{-1}\circ\cdots\circ f_K^{-1}.
```

This proves the validity of all coupling transformations used in the study. The mathematical argument concerns exact real arithmetic; floating-point overflow or underflow is a numerical limitation. $`\square`$

### 5.3 Proposition 3 — Bounded log-volume change and its limitation

**Statement.** For bounded log-scale $`s_{k,i}=c\tanh(\widetilde s_{k,i})`$ with $`c>0`$,

```math
-c\sum_{k=1}^K d_{B_k}\le\sum_{k=1}^K\log|\det J_{f_k}|
\le c\sum_{k=1}^K d_{B_k}.
```

**Proof.**

```math
-1\le \tanh(\widetilde s_{k,i})\le1
\quad\Longrightarrow\quad -c\le s_{k,i}\le c.
```

Sum over the $`d_{B_k}`$ transformed coordinates:

```math
-cd_{B_k}\le\sum_{i=1}^{d_{B_k}} s_{k,i}\le cd_{B_k}.
```

Because $`\log|\det J_{f_k}|=\sum_i s_{k,i}`$, summing across layers produces the claimed bound. Exponentiating yields

```math
e^{-c\sum_k d_{B_k}}\le|\det J_F|\le e^{c\sum_k d_{B_k}}.
```

This excludes the separate learned Gaussian base transformation. It does not bound all singular values.

**Counterexample: determinant control does not prove good conditioning.** For the shear

```math
J=\begin{bmatrix}1&0\\a&1\end{bmatrix},\qquad\det J=1,
```

```math
J^TJ=\begin{bmatrix}1+a^2&a\\a&1\end{bmatrix}.
```

Its eigenvalues are roots of

```math
\lambda^2-(2+a^2)\lambda+1=0,
```

so

```math
\lambda_\pm=\frac{2+a^2\pm\sqrt{a^4+4a^2}}{2}.
```

Their product is 1. For $`|a|\rightarrow\infty`$, $`\lambda_+\rightarrow\infty`$ and $`\lambda_-=1/\lambda_+\rightarrow0`$. The spectral condition number is $`\kappa_2(J)=\sqrt{\lambda_+/\lambda_-}=\lambda_+`$, which diverges. Thus even unit determinant can coexist with severe ill-conditioning. The scale cap is a useful volume diagnostic, not a proof of general numerical stability. $`\square`$

### 5.4 Proposition 4 — ELBO lower bound and equality

**Statement.** For a proper posterior $`p_\theta(z\mid x)`$ and variational density $`q_K`$ with finite relevant KL and expectations, $`\mathcal L(\theta,\phi)\le\log p_\theta(x)`$, with equality exactly when $`q_K=p_\theta(\cdot\mid x)`$ almost everywhere.

**Proof via Gibbs' inequality.** Let $`p=p_\theta(\cdot\mid x)`$ and $`q=q_K`$. For $`r>0`$, define $`u(r)=r-1-\log r`$. Since $`u'(r)=1-1/r`$ vanishes at $`1`$ and $`u''(r)=1/r^2>0`$, the global minimum is $`u(1)=0`$. Hence $`-\log r\ge1-r`$ with equality only at $`r=1`$.

On the set $`\{q>0\}`$, put $`r=p/q`$ (finite KL rules out positive $`q`$ with zero $`p`$ on a set of positive $`q`$ mass). Integrate:

```math
\begin{aligned}
D_{\rm KL}(q\|p)
&=\int_{\{q>0\}}q\left[-\log\left(\frac{p}{q}\right)\right]dz\\
&\ge\int_{\{q>0\}}q\left(1-\frac pq\right)dz\\
&=1-\int_{\{q>0\}}p(z)dz\\
&\ge0.
\end{aligned}
```

Equality holds only if $`p/q=1`$ almost everywhere under $`q`$ and $`p`$ places no mass outside the support of $`q`$, i.e. the two densities agree almost everywhere. The exact identity proved in §3.4.1 now yields

```math
\log p_\theta(x)-\mathcal L(\theta,\phi)
=D_{\rm KL}(q_K\|p_\theta(\cdot\mid x))\ge0.
```

Therefore the ELBO is a lower bound on the log evidence, and maximizing it with fixed $`\theta`$ is equivalent to minimizing reverse KL. $`\square`$

**Independent Jensen argument.** Because the flow starts from a positive Gaussian and is a diffeomorphism, $`q_K>0`$ everywhere. Under the integrability assumptions,

```math
\begin{aligned}
\log p_\theta(x)
&=\log\int q_K(z)\frac{p_\theta(x,z)}{q_K(z)}\,dz\\
&=\log \mathbb E_{q_K}\left[\frac{p_\theta(x,z)}{q_K(z)}\right]\\
&\ge\mathbb E_{q_K}\left[\log\frac{p_\theta(x,z)}{q_K(z)}\right]\\
&=\mathcal L(\theta,\phi).
\end{aligned}
```

Here Jensen's inequality applies because $`\log`$ is concave. If the ratio is constant almost surely, integrating it under $`q_K`$ shows that the constant must be $`p_\theta(x)`$, which implies $`q_K(z)=p_\theta(z\mid x)`$ almost everywhere.

### 5.5 Proposition 5 — Expressivity versus achieved optimization accuracy

**Statement.** For the experiment's alternating affine coupling architecture with fixed hidden width and fixed scale cap, the best possible reverse KL at depth $`K+2`$ cannot exceed the best possible reverse KL at depth $`K`$.

**Proof.** Let $`\mathcal Q_K`$ be the family of densities obtained from all allowed depth-$`K`$ parameters and let a particular $`q\in\mathcal Q_K`$ be produced by $`F_K`$.

For each of two added layers, set the network output weights and biases to zero, so $`s=0`$ and $`t=0`$. This makes $`y_A=z_A`$ and

```math
y_B=z_B\odot e^0+0=z_B.
```

The layer is the identity on all input coordinates, regardless of mask. Its Jacobian is $`I_d`$ and log-determinant is $`\log1=0`$. Therefore

```math
F_{K+2}=I\circ I\circ F_K=F_K,
```

and

```math
\log q_{K+2}(z)=\log q_K(z)-0-0=\log q_K(z).
```

This constructs a depth-$`(K+2)`$ representation of every density in $`\mathcal Q_K`$; hence $`\mathcal Q_K\subseteq\mathcal Q_{K+2}`$. Minimization over a superset gives

```math
\inf_{q\in\mathcal Q_{K+2}}D_{\rm KL}(q\|p)
\le\inf_{q\in\mathcal Q_K}D_{\rm KL}(q\|p).
```

However, an optimizer run for a finite number of updates need not attain either infimum. The proposition also does not assert a strict improvement or equal computation cost. It is compatible with the empirical finding that some deeper models obtain worse results than shallower flows at the tested budget. $`\square`$

## 6. Worked Numerical Examples — 机器学习与深度学习数值例题

### Example A — scalar variational posterior scale correction

Let $`\epsilon=1`$, $`z=3+2\epsilon=5`$, $`q_0(\epsilon)=\mathcal N(0,1)`$. The Jacobian is $`2`$.

```math
q(z=5)=\frac{\exp(-1/2)}{2\sqrt{2\pi}}\approx0.120985.
```

```math
\log q(5)=-1.41893853-\log2=-2.11208571.
```

Gaussian reparameterization in a VAE uses precisely this affine correction; without division by scale the density will not integrate to one.

### Example B — correlated Bayesian linear regression posterior

Suppose the known posterior is $`\mathcal N(0,\Sigma)`$, with $`\Sigma=\begin{bmatrix}1&0.85\\0.85&1\end{bmatrix}`$. It is a valid conjugate linear-regression posterior, e.g. take prior covariance $`3I`$, Gaussian unit noise and a design satisfying $`X^TX=\Sigma^{-1}-I/3`$ (positive definite), with zero response.

A Cholesky factor is

```math
L=\begin{bmatrix}1&0\\0.85&\sqrt{1-0.85^2}\end{bmatrix}=\begin{bmatrix}1&0\\0.85&0.526783\end{bmatrix}.
```

For $`\epsilon=(1,2)`$,

```math
z=L\epsilon=(1,1.903565),\quad \log|\det L|=\tfrac12\log(0.2775)\approx-0.64097.
```

Therefore $`\log q(z)=-4.337877+0.64097\approx-3.69691`$. The affine full Gaussian is exact; a flow cannot improve population KL below zero.

For an independent Gaussian $`q=\mathcal N(m,D)`$, with diagonal $`D`$, the analytic reverse KL is

```math
D_{KL}=\tfrac12[\operatorname{tr}(\Sigma^{-1}D)+m^T\Sigma^{-1}m-2+\log\det\Sigma-\log\det D].
```

Differentiation gives $`m^*=0`$, $`D_{ii}^*=1/(\Sigma^{-1})_{ii}=0.2775`$, with optimal KL $`-\tfrac12\log(0.2775)\approx0.64097`$ nats. This is an analytical sanity benchmark for the code.

### Example C — nonlinear latent posterior / banana

Let $`\epsilon=(1,2)`$ and transform

```math
z_1=\epsilon_1,\qquad z_2=0.8(z_1^2-1)+0.5z_1+0.5\epsilon_2.
```

Then $`z=(1,1.5)`$ and

```math
J=\begin{bmatrix}1&0\\1.6z_1+0.5&0.5\end{bmatrix}=\begin{bmatrix}1&0\\2.1&0.5\end{bmatrix}.
```

The determinant is $`0.5`$, and $`\log p(z)=-4.337877-\log(0.5)=-3.644730`$. The marginal is standard normal in $`z_1`$, but the conditional mean bends quadratically. A single ideal coupling with a quadratic shift and constant log-scale could exactly represent it; the finite neural conditioner must approximate that shift.

### Example D — flow-based VAE objective

Given $`\log p_\theta(x\mid z_K)=-10`$, $`\log p(z_K)=-3`$, $`\log q_0(z_0)=-4`$, and coupling log-determinants $`0.2,-0.1,0.3`$, the total is $`0.4`$.

```math
\widehat{\mathcal L}=(-10-3)-(-4)+0.4=-8.6.
```

The negative ELBO optimized by gradient descent is $`8.6`$. In amortized inference, the encoder predicts the base parameters and may also condition the flows on $`x`$. This is a worked arithmetic example, not measured MNIST performance.

## 7. NumPy Implementation — 公式与代码对应

See [numpy_checks.py](numpy_checks.py). The NumPy study implements the exact nonlinear map from §4 without autodiff:

| Mathematical operation | Implementation |
|---|---|
| $`s=0.3\tanh u`$ | `s = a * np.tanh(u)` |
| $`y=(u,ve^s+bu^2)`$ | `forward(z)` |
| $`J_{ij}=\partial y_i/\partial z_j`$ | `jacobian(z)` |
| $`\partial f/\partial z_j\approx[f(z+he_j)-f(z-he_j)]/(2h)`$ | `fd_jacobian(f, z, h=1e-5)` |
| $`\log\lvert\det J\rvert`$ | `np.linalg.slogdet(J)[1]` |
| $`\log q_y=\log q_0-\ell`$ | base log density minus forward logdet |

The script tests 100 standard-normal points using seed 2026 and asserts inverse, Jacobian and determinant tolerances. Finite differences have competing truncation ($`O(h^2)`$ for sufficiently smooth functions) and floating-point cancellation error; they are a numerical check, not a proof.

## 8. PyTorch Verification — 自动微分验证

See [experiment.py](experiment.py), function `verification()`. The code constructs a four-layer flow with nonzero perturbed weights in float64 and performs:

- Forward/inverse consistency: $`F^{-1}(F(\epsilon))\approx\epsilon`$.
- Log-determinant cancellation: $`\ell_F(\epsilon)+\ell_{F^{-1}}(F(\epsilon))\approx0`$.
- Calculate the dense automatic-differentiation Jacobian at 16 points with `torch.autograd.functional.jacobian`, compare its logdet against the analytic sum.
- Compare density from the forward transform with density evaluated via inverse.
- Verify a parameter gradient of a fixed-noise reverse-KL objective against centered finite differences. Fixed noise avoids contaminating the numerical derivative with fresh Monte Carlo randomness.

Every numerical tolerance is asserted before training. The verification outputs are stored in `results/verification.json`.

## 9. Experimental Analysis — 科研实验与结果分析

### 9.1 Protocol

The targets have known normalized density and direct IID samplers. This eliminates reference-MCMC bias on this narrowly scoped benchmark. For each target, compare:

- Diagonal Gaussian (4 trainable parameters);
- Full-covariance Gaussian (5 parameters in 2D);
- RealNVP depth 2, 4, or 8, cap 1;
- RealNVP depth 4, cap 3 (scale-bound ablation).

Each flow has a learned diagonal base and alternating scalar conditioners (two 24-unit tanh hidden layers, zero-initialized final layers). All architectures start from the standard normal transformation. Three random seeds (11, 22, 33), 350 Adam updates, learning rate 0.005, batch 256, float64 and one CPU thread. The training random number stream is shared across models per seed, independent of the evaluation stream. Evaluation uses 8,192 base draws and 8,192 target draws per seed, reused only for comparable checkpoint estimates. No selection on the basis of a test score is claimed. Raw metrics record the start, quarter, half and final update.

Targets:
- **Gaussian:** $`z_1\sim N(0,1)`$, $`z_2\mid z_1\sim N(0.85z_1,0.2775)`$.
- **Banana:** $`z_1\sim N(0,1)`$, $`z_2\mid z_1\sim N(0.8(z_1^2-1)+0.5z_1,0.25)`$.
- **Mixture:** balanced mixture with $`m\in\{-3,3\}`$, $`z_1\mid m\sim N(m,0.64)`$, $`z_2\mid z_1,m\sim N(0.3(z_1-m),0.36)`$; log-sum-exp implements the normalized mixture density.

### 9.2 Evaluation metrics

Reverse KL estimates (the optimization target):
$$`\widehat{D}_{KL}(q\|p)=M^{-1}\sum_{i=1}^M[\log q(z_i)-\log p(z_i)],\qquad z_i\sim q.`$$

Forward KL (diagnostic, not optimized):
$$`\widehat{D}_{KL}(p\|q)=M^{-1}\sum_{i=1}^M[\log p(w_i)-\log q(w_i)],\qquad w_i\sim p.`$$

Both are in nats; finite sample estimates can be slightly negative. For either mean, MC standard error is sample SD of its log-ratio divided by $`\sqrt M`$; between-seed SD is calculated separately and does not imply a precise confidence interval with three runs.

Additional metrics: $`\|\widehat\mu_q-\widehat\mu_p\|_2`$, $`\|\widehat\Sigma_q-\widehat\Sigma_p\|_F`$, probability mass estimate $`\Pr_q(z_1<0)`$ (mixture mode-coverage proxy, balanced true target has 0.5), and the 95th percentile of $`|\ell_F|`$ including the Gaussian base. The latter is a volume-change diagnostic, not a condition-number estimate and not a bound on individual scales.

Training seconds sum the timed training-update blocks (sampling, forward, loss, backward and optimizer update), excluding model construction, evaluation, plotting, and startup. An equal-update comparison controls target evaluation and MC samples during training, not equal FLOPs or wall time. Use the cost plot to inspect this trade-off, not as a definitive equal-time benchmark.

### 9.3 Executed results (mean ± sample SD across three seeds)

All 54 training runs completed successfully. The following table is rounded; the CSV and JSON retain full precision. Time is measured CPU training-update time in seconds.

| Target | Method | Parameters | Reverse KL (nats) | Forward KL (nats) | Train seconds |
|---|---|---:|---:|---:|---:|
| gaussian | diag | 4 | 0.6416 ± 0.0116 | 1.9107 ± 0.0713 | 0.1622 ± 0.0119 |
| gaussian | full | 5 | 0.0165 ± 0.0014 | 0.0190 ± 0.0036 | 0.1653 ± 0.0034 |
| gaussian | flow2-cap1 | 1400 | 0.0097 ± 0.0041 | 0.0113 ± 0.0061 | 0.4802 ± 0.0226 |
| gaussian | flow4-cap1 | 2796 | 0.0101 ± 0.0058 | 0.0105 ± 0.0062 | 0.7730 ± 0.0291 |
| gaussian | flow4-cap3 | 2796 | 0.0112 ± 0.0034 | 0.0115 ± 0.0036 | 0.7858 ± 0.0767 |
| gaussian | flow8-cap1 | 5588 | 0.0094 ± 0.0051 | 0.0095 ± 0.0058 | 1.4375 ± 0.1099 |
| banana | diag | 4 | 0.5222 ± 0.0098 | 4.4429 ± 0.1820 | 0.1597 ± 0.0020 |
| banana | full | 5 | 0.4876 ± 0.0074 | 3.7048 ± 0.1079 | 0.1785 ± 0.0111 |
| banana | flow2-cap1 | 1400 | 0.0570 ± 0.0093 | 0.6858 ± 0.1176 | 0.4829 ± 0.0326 |
| banana | flow4-cap1 | 2796 | 0.0522 ± 0.0154 | 0.2773 ± 0.1132 | 0.7864 ± 0.0348 |
| banana | flow4-cap3 | 2796 | 0.0608 ± 0.0125 | 0.4060 ± 0.3229 | 0.9571 ± 0.1094 |
| banana | flow8-cap1 | 5588 | 0.0562 ± 0.0199 | 0.2742 ± 0.0160 | 1.4563 ± 0.1575 |
| mixture | diag | 4 | 1.9210 ± 0.0211 | 0.7860 ± 0.0120 | 0.2400 ± 0.0190 |
| mixture | full | 5 | 1.9119 ± 0.0192 | 0.7709 ± 0.0061 | 0.2502 ± 0.0132 |
| mixture | flow2-cap1 | 1400 | 0.2191 ± 0.0062 | 1.1405 ± 0.0395 | 0.5971 ± 0.0187 |
| mixture | flow4-cap1 | 2796 | 0.0877 ± 0.0252 | 0.0840 ± 0.0206 | 0.9581 ± 0.0344 |
| mixture | flow4-cap3 | 2796 | 0.0769 ± 0.0280 | 0.0672 ± 0.0302 | 0.9551 ± 0.0057 |
| mixture | flow8-cap1 | 5588 | 0.1136 ± 0.0333 | 0.1520 ± 0.0992 | 1.6301 ± 0.1020 |

### 9.4 Numerical verification results

| Test | Maximum absolute error |
|---|---:|
| NumPy max_inverse_error | 4.441e-16 |
| NumPy max_fd_jacobian_error | 5.707e-11 |
| NumPy max_logdet_error | 1.388e-16 |
| PyTorch inverse_max_abs | 8.882e-16 |
| PyTorch logdet_cancel_max_abs | 1.110e-16 |
| PyTorch dense_logdet_max_abs | 4.441e-16 |
| PyTorch density_agreement_max_abs | 1.332e-15 |
| PyTorch parameter_gradient_error | 5.771e-11 |

For the scalar gradient check, autodiff = 6.221413747673505, centered finite difference = 6.221413747731218. All assertion thresholds were satisfied. This verifies the implemented 2D transformations and a representative gradient, not every possible architecture or parameter setting.

### 9.5 Findings, trade-offs, and interpretation

**Gaussian.** The diagonal baseline's 0.6416 nats is close to the analytic mean-field optimum 0.64097. The full Gaussian achieved 0.0165 nats with only five parameters and roughly 0.165 s training time. Flow8 achieved a slightly smaller empirical reverse KL (0.0094) at about 8.7 times the measured update time. This does not show a population expressivity advantage: the full Gaussian contains the exact target and was not necessarily fully optimized. For this setting H1 favors the Gaussian family when computational cost matters.

**Banana.** Flow2-cap1 achieved 0.0570 nats compared with 0.4875 for the full Gaussian, an approximately 88.3% relative reduction in the mean reverse KL, at approximately 2.7 times training-update time. Flow4-cap1 reduced forward KL from 3.7048 to 0.2773 nats. Flow8-cap1 had similar mean forward KL (0.2742) but greater time and no clear reverse-KL improvement at this resource setting. This supports H1 on this specific nonlinear density, while emphasizing the cost in H2.

**Mixture.** Flow4-cap3 achieved 0.0769 versus 1.9119 nats for full Gaussian (about 96.0% relative reduction in reverse KL). Its forward KL was 0.0672 versus 0.7709 nats and its mean left mass was 0.4974. But the two-layer flow had forward KL 1.1405, worse than the full Gaussian despite greatly improved reverse KL. This is critical: optimizing the reverse divergence can underrepresent low-density or narrow regions even when the optimized score looks favorable. Left mass alone is not a full coverage metric; it can hide poor within-mode density. The 4-layer cap-1 result (0.0877 ± 0.0252) is close to cap-3 (0.0769 ± 0.0280); three seeds cannot establish cap-3 superiority. On banana, the direction of the cap comparison differs. H3 is thus a stability motivation, not evidence that one cap is universally better.

**Cost-aware interpretation.** At 350 updates, flow2-cap1 offers a relatively inexpensive nonlinear approximation on banana; depth 4 is more compelling on mixture when forward KL matters. Depth 8 costs more without an evident advantage on mixture or banana. These are task-specific observations under equal updates. A practical research decision rule would define a validation objective, a measured wall-clock or FLOP budget, and then select the lowest-cost configuration whose validation KL and coverage meet specified tolerances. A fresh reference set and separate random seeds must be retained for final evaluation. That selection procedure and equal-clock comparison remain future experiments.

![Posterior samples](figures/posterior_samples.png)

*Figure 1. IID reference and variational samples from seed 11. All methods shown on the same target-specific axes; tails beyond the reference quantiles are clipped for visibility. The figure omits the diagonal baseline to improve visual comparability; its metrics remain in the tables.*

![Convergence](figures/convergence.png)

*Figure 2. Reverse KL versus training updates. The symmetric-log vertical scale makes near-zero errors visible; it does not imply linear differences. Means are over three seeds.*

![Cost–accuracy](figures/cost_accuracy.png)

*Figure 3. Final reverse KL versus timed CPU training-update seconds. Error bars show one sample SD across three seeds, not confidence intervals. This is neither a fixed-time nor a fixed-parameter-budget experiment.*

中文结果：在已知真后验的二维实验中，非线性流可显著减小香蕉形与混合分布上的近似误差；若真后验本身是高斯，简单模型仍有计算优势。混合分布的浅层流反向 KL 明显降低，但正向 KL 反而变大，说明必须同时检验多个误差指标。增加层数不保证获得更好的有限步数结果。

## 10. Research Limitations — 研究局限性与后续计划

1. **Dimension and task scope.** Only three normalized 2D targets were executed. Gaussian target has a Bayesian linear-regression interpretation; banana and mixture are synthetic posterior-like benchmarks. This is not evidence about actual image datasets, large networks, or Transformer posteriors.
2. **Architecture and training confound.** Families differ in parameter count and optimization geometry. All receive equal steps and learning rate, which need not be optimal for each; full Gaussian is intentionally included as a stronger baseline than mean-field. Runtime excludes evaluation and model startup, and no memory or GPU benchmark has been performed.
3. **Monte Carlo uncertainty.** Both KL estimates have sampling error and the empirical comparisons have only three seeds. Reverse KL is mode-seeking; forward KL and the mass proxy are imperfect diagnostics. The true mixture density is positive everywhere; a bijection from a Gaussian cannot map to genuinely disconnected support without degeneracy.
4. **Numerical stability.** Scale bounding mitigates extreme single-layer multiplicative factors; large translations/derivatives and compositions can still be poorly conditioned. Total log-volume may conceal cancellation. Future checks should measure singular values, gradient variance and inverse conditioning.
5. **Research originality.** RealNVP, flow ELBO and Jacobian formulas are established. This portfolio study is an implementation and evaluation, not a claim of a novel algorithm. H1-H3 are descriptive, not formal hypothesis-test results.
6. **A stronger next-stage research plan (not executed):** train conditional flow VAE on MNIST/Fashion-MNIST with a fixed encoder and decoder and matched wall-clock as well as parameter/update budgets; compare held-out IWAE bounds (with matched importance sample counts), ELBO, reconstruction, latent posterior covariance, training stability, and actual runtime/peak memory. Use repeated seeds and prespecified selection criteria. For Bayesian neural networks, compare diagonal/full Gaussian, Laplace and flows on regression predictive log density, calibration and distribution shift. For Transformers, evaluate uncertainty in a tractable low-dimensional weight subspace or last layer and compare with low-rank Laplace. No Transformer or MNIST numerical result is claimed here.

**PhD research preparedness.** This study illustrates the ability to connect multivariate calculus and change of variables with Bayesian VI; isolate an implementation invariant and test it numerically; design meaningful baselines and report negative findings; and distinguish model capacity from optimization and computational constraints. It should be presented as a reproducible research portfolio project, accompanied by the applicant's own explanation of the mathematics and independent extensions.

## References

1. Rezende, D. J., & Mohamed, S. (2015). Variational Inference with Normalizing Flows. *Proceedings of ICML*, PMLR 37, 1530–1538. https://proceedings.mlr.press/v37/rezende15.html
2. Dinh, L., Sohl-Dickstein, J., & Bengio, S. (2017). Density Estimation Using Real NVP. *ICLR*. https://arxiv.org/abs/1605.08803
3. Papamakarios, G., Nalisnick, E., Rezende, D. J., Mohamed, S., & Lakshminarayanan, B. (2021). Normalizing Flows for Probabilistic Modeling and Inference. *Journal of Machine Learning Research*, 22(57), 1–64. https://jmlr.org/papers/v22/19-1028.html
