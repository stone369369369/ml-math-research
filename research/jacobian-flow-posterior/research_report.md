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

Let observations be $x$, latent variables $z\in\mathbb R^d$, and model parameters $\theta$. Bayes' rule is

$$p_\theta(z\mid x)=\frac{p_\theta(x,z)}{p_\theta(x)},\qquad p_\theta(x)=\int_{\mathbb R^d}p_\theta(x,z)\,dz.$$

The posterior is fixed for a given model and observation. A tractable variational density $q_\phi(z\mid x)$ approximates it:

$$\phi^*=\arg\min_\phi D_{\mathrm{KL}}(q_\phi\|p_\theta(\cdot\mid x)),\qquad D_{\mathrm{KL}}(q\|p)=\int q(z)\log\frac{q(z)}{p(z)}\,dz.$$

Mean-field Gaussian $q(z)=\mathcal N(z;\mu,\operatorname{diag}(\sigma^2))$ cannot model dependence. Full Gaussian $\mathcal N(\mu,LL^T)$ can model linear covariance but not arbitrary curved or multimodal shapes.

### 1.2 Flow and Jacobian

Choose a base density $q_0$, typically Gaussian. Apply $K$ differentiable invertible maps $f_k:\mathbb R^d\to\mathbb R^d$:

$$z_0\sim q_0,\quad z_k=f_k(z_{k-1}),\quad z_K=f_K\circ\cdots\circ f_1(z_0).$$

$$J_{f_k}(z_{k-1})=\left[\frac{\partial (f_k)_i}{\partial (z_{k-1})_j}\right]_{i,j=1}^d.$$

For a diffeomorphism, the transformed density is

$$\boxed{\log q_K(z_K)=\log q_0(z_0)-\sum_{k=1}^K\log|\det J_{f_k}(z_{k-1})|.}$$

The determinant describes local volume change, not a probability; the absolute value makes orientation irrelevant. A negative log-determinant denotes contraction.

### 1.3 Affine coupling (RealNVP)

Split $z=(z_A,z_B)$ and define

$$y_A=z_A,\qquad y_B=z_B\odot\exp(s_\phi(z_A))+t_\phi(z_A).$$

Here $s,t$ are neural functions with dimension $|B|$. For the controlled scale ablation, $s=c\tanh(\tilde s)$, with $c\in\{1,3\}$; $c$ is a chosen hyperparameter, not learned or adaptive. Alternating the split updates all coordinates.

## 2. Symbol Explanation — 数学符号

| Symbol | Shape/domain | Meaning |
|---|---|---|
| $x$ | observation | observed data / 观测数据 |
| $z,z_k$ | $d\times1$ | latent/parameter vector and intermediate transformed state / 潜变量 |
| $\theta,\phi$ | model/variational parameters | generative and approximation parameters / 生成与后验参数 |
| $q_0,q_K,p$ | nonnegative densities | base, transformed approximation, true posterior |
| $\mu,\sigma$ | $d\times1$, $\sigma_i>0$ | mean and diagonal standard deviations |
| $L$ | $d\times d$ triangular | Gaussian Cholesky factor, positive diagonal |
| $\epsilon$ | $\mathcal N(0,I_d)$ | reparameterization noise |
| $f_k,J_{f_k}$ | map, $d\times d$ | reversible transformation, derivative matrix |
| $K$ | integer | number of coupling layers |
| $s,t$ | $d_B\times1$ ($d_B$ is block B size) | log-scale and translation functions |
| $c$ | positive scalar | maximum absolute element of coupling log-scale |
| $\odot$ | elementwise product | Hadamard product |
| $\ell$ | scalar | accumulated log absolute determinant |
| $\mathcal L$ | scalar | ELBO, to maximize |
| $M$ | positive integer | Monte Carlo sample count |

## 3. Step-by-Step Derivation — 逐步数学推导

### 3.1 Change of variables: 1D then dD

For increasing scalar $y=f(z)$, equality of mass on corresponding intervals gives

$$q_y(y)\,dy=q_z(z)\,dz.$$

Because $dy=f'(z)dz$, the density becomes $q_y(y)=q_z(f^{-1}(y))/|f'(f^{-1}(y))|$ (the absolute value also covers decreasing functions).

For $d$ dimensions, linearize a small neighborhood: $\Delta y\approx J_f(z)\Delta z$. Its volume transforms by $|\det J_f(z)|$. The multivariable change-of-variables theorem gives

$$\int_{f(A)}q_y(y)dy=\int_A q_y(f(z))|\det J_f(z)|dz=\int_Aq_z(z)dz.$$

Equality for measurable $A$ yields

$$q_y(f(z))=q_z(z)|\det J_f(z)|^{-1}.$$

### 3.2 Composition: why determinants become a sum

The chain rule yields

$$J_F(z_0)=J_{f_K}(z_{K-1})\cdots J_{f_1}(z_0).$$

By multiplicativity of determinants,

$$|\det J_F|=\prod_{k=1}^K|\det J_{f_k}|.$$

Taking logarithms and subtracting from $\log q_0$ gives the boxed log-density in §1.2. Log space avoids explicitly multiplying many potentially large or small determinants.

### 3.3 Coupling Jacobian and complexity

Differentiate each output block with respect to both inputs:

$$\frac{\partial y_A}{\partial z_A}=I,\quad \frac{\partial y_A}{\partial z_B}=0,$$

$$\frac{\partial y_B}{\partial z_B}=\operatorname{diag}(e^s),\quad
\frac{\partial(y_B)_i}{\partial(z_A)_j}=(z_B)_i e^{s_i}\frac{\partial s_i}{\partial(z_A)_j}+\frac{\partial t_i}{\partial(z_A)_j}.$$

Therefore

$$J_f=\begin{bmatrix}I&0\\C&\operatorname{diag}(e^s)\end{bmatrix},\qquad
\det J_f=\prod_{i\in B}e^{s_i},\qquad \boxed{\log|\det J_f|=\sum_{i\in B}s_i.}$$

No dense determinant or inverse matrix is constructed. The determinant reduction costs $O(|B|)$ once scales are computed, versus $O(d^3)$ for generic dense LU determinant decomposition plus the cost of forming the Jacobian. Network evaluation and backpropagation are additional costs; the complete flow is not generically $O(d)$.

### 3.4 Derive the ELBO and its reparameterized estimator

Starting with KL:

$$\begin{aligned}
D_{\mathrm{KL}}(q_K\|p_\theta(z\mid x))
&=\mathbb E_{q_K}[\log q_K(z)-\log p_\theta(x,z)+\log p_\theta(x)]\\
&=\log p_\theta(x)-\mathcal L(\theta,\phi).
\end{aligned}$$

Thus $\mathcal L=\mathbb E_{q_K}[\log p_\theta(x,z_K)-\log q_K(z_K)]$ and $\mathcal L\le\log p_\theta(x)$.

Substitute the transformed density:

$$\mathcal L=\mathbb E_{z_0\sim q_0}\left[\log p_\theta(x,z_K)-\log q_0(z_0)+\sum_{k=1}^K\log|\det J_{f_k}|\right].$$

With $z_0=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon$ and $\epsilon\sim\mathcal N(0,I)$, this expectation is over parameter-independent noise. In this code the Gaussian base is instead written as a learned first affine transformation from standard normal, so its log-determinant is included in the total $\ell$:

$$\widehat{\mathcal L}=\frac1M\sum_{m=1}^M[\log p_\theta(x,F_\phi(\epsilon_m))-\log\mathcal N(\epsilon_m;0,I)+\ell_\phi(\epsilon_m)].$$

For differentiable integrands dominated locally by an integrable envelope (so derivative and expectation may interchange), the pathwise gradient is

$$\nabla_\phi\mathcal L=\mathbb E_\epsilon\left[J_{F_\phi,\phi}(\epsilon)^T\nabla_z\log p_\theta(x,z)\big|_{z=F_\phi(\epsilon)}+\nabla_\phi\ell_\phi(\epsilon)\right].$$

Here the derivative of total $\ell$ includes dependence of every intermediate state on $\phi$. The minus sign in the density becomes a plus sign in the ELBO. The benchmark minimizes Monte Carlo reverse KL because its target $p(z)$ is normalized; in ordinary VI, one substitutes the unnormalized joint in the objective, which differs only by a constant for fixed model parameters.

## 4. Intermediate Calculations — 中间计算过程

Consider a scalar conditioner and two latent coordinates:

$$f(u,v)=(u,ve^{0.3\tanh u}+0.5u^2).$$

At $z_0=(1,2)$:

1. $\tanh(1)=0.76159416$, so $s=0.22847825$.
2. $e^s\approx1.25669$, $t=0.5$.
3. $z_1=(1,2e^s+0.5)\approx(1,3.01337)$.
4. $s'(1)=0.3(1-\tanh^2(1))\approx0.1259923$; $t'(1)=1$.
5. Jacobian lower-left entry: $2e^{0.22847825}(0.1259923)+1\approx1.31667$.

$$J_f\approx\begin{bmatrix}1&0\\1.31667&1.25669\end{bmatrix},\quad \det J_f\approx1.25669,\quad\log|\det J_f|=0.22847825.$$

For standard 2D Gaussian base,

$$\log q_0(1,2)=-\log(2\pi)-\tfrac12(1^2+2^2)=-4.33787707,$$

$$\log q_1(z_1)=-4.33787707-0.22847825=-4.56635532.$$

Inverse check: $v=(z_{1,2}-0.5)e^{-0.22847825}=2$. See the exact numerical output in `results/verification.json`.

ELBO sign check: if $\log p(x,z_1)=-6$, this sample contributes $-6-(-4.56635532)=-1.43364468$; omitting the Jacobian would incorrectly give $-1.66212293$.

## 5. Mathematical Proof — 数学证明

**Proposition 1 (normalization).** If $q_0$ is a probability density and $F$ is a continuously differentiable bijection with continuously differentiable inverse, then $q_K(y)=q_0(F^{-1}(y))|\det J_{F^{-1}}(y)|$ integrates to 1.

*Proof.* Substitute $y=F(z)$:

$$\int q_K(y)dy=\int q_0(z)|\det J_F(z)|^{-1}|\det J_F(z)|dz=\int q_0(z)dz=1.\quad\square$$

**Proposition 2 (coupling is invertible).** For finite $s,t$, each affine coupling has explicit inverse:

$$z_A=y_A,\qquad z_B=(y_B-t(y_A))\odot e^{-s(y_A)}.$$

*Proof.* First block uniquely fixes $z_A$. Since $e^{s_i}>0$, each second-block equation uniquely fixes one $z_{B,i}$. If $s,t$ are continuously differentiable, both forward and inverse are differentiable, with nonzero Jacobian determinant. Composition preserves these properties. $\square$

**Proposition 3 (bounded volume change).** With $s_i=c\tanh(\tilde s_i)$, $|s_i|\le c$. Thus

$$|\log|\det J_{f_k}||\le c|B_k|,\qquad
\left|\sum_{k=1}^K\log|\det J_{f_k}|\right|\le c\sum_{k=1}^K|B_k|.$$

*Proof.* Apply the triangle inequality to the sum of $s_i$. This bound excludes the separate learned Gaussian base log-determinant. It bounds volume change but not the spectral condition number: even a shear $\begin{bmatrix}1&0\\a&1\end{bmatrix}$ has determinant one while its condition number grows unboundedly with $|a|$. $\square$

**Proposition 4 (ELBO lower bound).** Since $D_{KL}(q\|p)\ge0$ (Gibbs' inequality), $\log p(x)-\mathcal L=D_{KL}\ge0$; equality holds exactly when the densities coincide almost everywhere, assuming finiteness. Gibbs follows from $-\log u\ge1-u$ with $u=p/q$ integrated under $q$.

**Proposition 5 (expressivity is not a training guarantee).** For this architecture at fixed cap and width, an added pair of alternating layers can be made exactly identity by setting output weights/biases to zero. Hence the infimum of reverse KL for depth $K+2$ is no greater than at $K$. This is a statement about globally optimal expressivity, not achieved finite-update loss. Approximate optimization, sampling noise and higher computational cost can reverse observed rankings.

## 6. Worked Numerical Examples — 机器学习与深度学习数值例题

### Example A — scalar variational posterior scale correction

Let $\epsilon=1$, $z=3+2\epsilon=5$, $q_0(\epsilon)=\mathcal N(0,1)$. The Jacobian is $2$.

$$q(z=5)=\frac{\exp(-1/2)}{2\sqrt{2\pi}}\approx0.120985.$$

$$\log q(5)=-1.41893853-\log2=-2.11208571.$$

Gaussian reparameterization in a VAE uses precisely this affine correction; without division by scale the density will not integrate to one.

### Example B — correlated Bayesian linear regression posterior

Suppose the known posterior is $\mathcal N(0,\Sigma)$, with $\Sigma=\begin{bmatrix}1&0.85\\0.85&1\end{bmatrix}$. It is a valid conjugate linear-regression posterior, e.g. take prior covariance $3I$, Gaussian unit noise and a design satisfying $X^TX=\Sigma^{-1}-I/3$ (positive definite), with zero response.

A Cholesky factor is

$$L=\begin{bmatrix}1&0\\0.85&\sqrt{1-0.85^2}\end{bmatrix}=\begin{bmatrix}1&0\\0.85&0.526783\end{bmatrix}.$$

For $\epsilon=(1,2)$,

$$z=L\epsilon=(1,1.903565),\quad \log|\det L|=\tfrac12\log(0.2775)\approx-0.64097.$$

Therefore $\log q(z)=-4.337877+0.64097\approx-3.69691$. The affine full Gaussian is exact; a flow cannot improve population KL below zero.

For an independent Gaussian $q=\mathcal N(m,D)$, with diagonal $D$, the analytic reverse KL is

$$D_{KL}=\tfrac12[\operatorname{tr}(\Sigma^{-1}D)+m^T\Sigma^{-1}m-2+\log\det\Sigma-\log\det D].$$

Differentiation gives $m^*=0$, $D_{ii}^*=1/(\Sigma^{-1})_{ii}=0.2775$, with optimal KL $-\tfrac12\log(0.2775)\approx0.64097$ nats. This is an analytical sanity benchmark for the code.

### Example C — nonlinear latent posterior / banana

Let $\epsilon=(1,2)$ and transform

$$z_1=\epsilon_1,\qquad z_2=0.8(z_1^2-1)+0.5z_1+0.5\epsilon_2.$$

Then $z=(1,1.5)$ and

$$J=\begin{bmatrix}1&0\\1.6z_1+0.5&0.5\end{bmatrix}=\begin{bmatrix}1&0\\2.1&0.5\end{bmatrix}.$$

The determinant is $0.5$, and $\log p(z)=-4.337877-\log(0.5)=-3.644730$. The marginal is standard normal in $z_1$, but the conditional mean bends quadratically. A single ideal coupling with a quadratic shift and constant log-scale could exactly represent it; the finite neural conditioner must approximate that shift.

### Example D — flow-based VAE objective

Given $\log p_\theta(x\mid z_K)=-10$, $\log p(z_K)=-3$, $\log q_0(z_0)=-4$, and coupling log-determinants $0.2,-0.1,0.3$, the total is $0.4$.

$$\widehat{\mathcal L}=(-10-3)-(-4)+0.4=-8.6.$$

The negative ELBO optimized by gradient descent is $8.6$. In amortized inference, the encoder predicts the base parameters and may also condition the flows on $x$. This is a worked arithmetic example, not measured MNIST performance.

## 7. NumPy Implementation — 公式与代码对应

See [numpy_checks.py](numpy_checks.py). The NumPy study implements the exact nonlinear map from §4 without autodiff:

| Mathematical operation | Implementation |
|---|---|
| $s=0.3\tanh u$ | `s = a * np.tanh(u)` |
| $y=(u,ve^s+bu^2)$ | `forward(z)` |
| $J_{ij}=\partial y_i/\partial z_j$ | `jacobian(z)` |
| $\partial f/\partial z_j\approx[f(z+he_j)-f(z-he_j)]/(2h)$ | `fd_jacobian(f, z, h=1e-5)` |
| $\log|\det J|$ | `np.linalg.slogdet(J)[1]` |
| $\log q_y=\log q_0-\ell$ | base log density minus forward logdet |

The script tests 100 standard-normal points using seed 2026 and asserts inverse, Jacobian and determinant tolerances. Finite differences have competing truncation ($O(h^2)$ for sufficiently smooth functions) and floating-point cancellation error; they are a numerical check, not a proof.

## 8. PyTorch Verification — 自动微分验证

See [experiment.py](experiment.py), function `verification()`. The code constructs a four-layer flow with nonzero perturbed weights in float64 and performs:

- Forward/inverse consistency: $F^{-1}(F(\epsilon))\approx\epsilon$.
- Log-determinant cancellation: $\ell_F(\epsilon)+\ell_{F^{-1}}(F(\epsilon))\approx0$.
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
- **Gaussian:** $z_1\sim N(0,1)$, $z_2\mid z_1\sim N(0.85z_1,0.2775)$.
- **Banana:** $z_1\sim N(0,1)$, $z_2\mid z_1\sim N(0.8(z_1^2-1)+0.5z_1,0.25)$.
- **Mixture:** balanced mixture with $m\in\{-3,3\}$, $z_1\mid m\sim N(m,0.64)$, $z_2\mid z_1,m\sim N(0.3(z_1-m),0.36)$; log-sum-exp implements the normalized mixture density.

### 9.2 Evaluation metrics

Reverse KL estimates (the optimization target):
$$\widehat{D}_{KL}(q\|p)=M^{-1}\sum_{i=1}^M[\log q(z_i)-\log p(z_i)],\qquad z_i\sim q.$$

Forward KL (diagnostic, not optimized):
$$\widehat{D}_{KL}(p\|q)=M^{-1}\sum_{i=1}^M[\log p(w_i)-\log q(w_i)],\qquad w_i\sim p.$$

Both are in nats; finite sample estimates can be slightly negative. For either mean, MC standard error is sample SD of its log-ratio divided by $\sqrt M$; between-seed SD is calculated separately and does not imply a precise confidence interval with three runs.

Additional metrics: $\|\widehat\mu_q-\widehat\mu_p\|_2$, $\|\widehat\Sigma_q-\widehat\Sigma_p\|_F$, probability mass estimate $\Pr_q(z_1<0)$ (mixture mode-coverage proxy, balanced true target has 0.5), and the 95th percentile of $|\ell_F|$ including the Gaussian base. The latter is a volume-change diagnostic, not a condition-number estimate and not a bound on individual scales.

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
