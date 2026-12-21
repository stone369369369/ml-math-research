# Adaptive Variance Reduction for Monte Carlo Gradient Estimators in Variational Autoencoders
## 变分自编码器中蒙特卡洛梯度估计器的自适应方差缩减

**Research type:** mathematical derivation and reproducible empirical study (research portfolio; not a peer-reviewed publication).

### Abstract

This study evaluates independent-pilot adaptive control variates for continuous Gaussian variational autoencoders (VAEs). The proposed experimental method regresses the per-example reconstruction gradient onto two zero-mean Hermite features of the latent noise, then applies the fitted coefficients to an independent set of samples. Conditional expectation proves unbiasedness, and a covariance projection gives an oracle variance bound. In a quadratic Gaussian benchmark (5,000 independent gradient estimates), adaptive 8+8 draws reduce the empirical trace of the gradient covariance by 90.94% relative to the independent 16-draw pathwise estimator. In a nonlinear VAE trained on binarized handwritten digits, the corresponding reduction is only 2.63% averaged across three seeds at fixed checkpoints; antithetic sampling performs better. At 10 epochs, held-out negative ELBO values are similar across methods. Double-precision PyTorch autograd verifies the hand-derived NumPy gradients for each estimator. These findings demonstrate both the promise and the budget-dependent limitations of adaptive variance reduction.

**中文摘要：** 本研究将独立预采样与零均值 Hermite 控制变量相结合，推导并证明自适应梯度估计器的条件无偏性、最优系数及固定采样预算下的方差缩减条件。在高斯二次目标中，相比16次独立路径梯度采样，有效降低90.94%的梯度协方差迹；在二值化手写数字VAE中，相同预算下平均仅降低2.63%，且对偶采样表现更好。结论支持进一步研究预采样成本、系数复用与高维控制变量，而非宣称普遍优于其他方法。

**Keywords:** Monte Carlo integration, stochastic gradients, variational autoencoders, control variates, reparameterization, antithetic sampling, gradient covariance.

**Research question.** Under an equal number of latent decoder evaluations, can a fitted control variate reduce variance of an encoder gradient without changing its expectation? This work is an extension of the pathwise-versus-score-function comparison in [the preceding study](../monte-carlo-gradient-vae/). The variance-reduction principle is established literature, not claimed as a novel invention.

## 1. Mathematical Definition — 数学定义

Let $\mathbf x$ be a fixed observation. The generative model has a standard Gaussian prior and a decoder likelihood:

```math
p(\mathbf z)=\mathcal N(\mathbf 0,\mathbf I_d),
\qquad
p_\theta(\mathbf x,\mathbf z)=p_\theta(\mathbf x\mid\mathbf z)p(\mathbf z).
```

The Gaussian encoder defines a diagonal approximate posterior:

```math
q_\phi(\mathbf z\mid\mathbf x)
=\mathcal N\left(\boldsymbol{\mu}_\phi(\mathbf x),
\operatorname{diag}(\boldsymbol{\sigma}_\phi(\mathbf x)^2)\right),
\qquad \sigma_j=e^{\rho_j}.
```

The evidence lower bound (ELBO) is

```math
\mathcal L(\theta,\phi;\mathbf x)
=\mathbb E_{q_\phi}[\log p_\theta(\mathbf x\mid\mathbf z)]
-D_{\mathrm{KL}}(q_\phi\Vert p).
```

Reparameterize the posterior and minimize the negative ELBO:

```math
\boxed{
\begin{aligned}
J(\theta,\phi;\mathbf x)
&=\mathbb E_{\boldsymbol{\epsilon}\sim\mathcal N(\mathbf 0,\mathbf I_d)}
[f_\theta(\boldsymbol{\mu}+\boldsymbol{\sigma}\odot\boldsymbol{\epsilon},\mathbf x)]\\
&\quad+\frac12\sum_{j=1}^{d}
(\mu_j^2+e^{2\rho_j}-1-2\rho_j).
\end{aligned}
}
```

Here $f_\theta=-\log p_\theta(\mathbf x\mid\mathbf z)$ is the reconstruction negative log likelihood; the second term is the analytic KL divergence. All gradients in this report are gradients of the loss, not of the positive ELBO.

For a random gradient vector $\mathbf G$ with mean $\mathbf g$, the total variance is

```math
V(\mathbf G)=\operatorname{tr}(\operatorname{Cov}(\mathbf G))
=\mathbb E[\Vert\mathbf G-\mathbf g\Vert_2^2].
```

A control variate is a random variable with known expectation. For each latent coordinate $j$, the two standard-normal Hermite controls have zero means and identity covariance:

```math
\mathbf h_j=
\begin{bmatrix}
\epsilon_j\\
(\epsilon_j^2-1)/\sqrt2
\end{bmatrix},
\qquad
\mathbb E[\mathbf h_j]=\mathbf 0,\qquad
\mathbb E[\mathbf h_j\mathbf h_j^T]=\mathbf I_2.
```

## 2. Symbol Explanation — 符号解释

### 2.1 Model variables and parameters

Let $\mathbf{x}\in\mathbb{R}^{n}$ be one observed image, and let $d$ be the latent dimension. The encoder represents an approximate posterior distribution and the decoder represents a conditional likelihood. Let $n_\phi$ and $n_\theta$ denote the numbers of encoder and decoder parameters, respectively.

| Mathematical symbol | English interpretation | Chinese interpretation | Dimension |
|---|---|---|---|
| $\mathbf{x}$ | Observed input | 观测输入 | $n\times1$ |
| $\mathbf{z}$ | Latent random vector | 潜在随机向量 | $d\times1$ |
| $\boldsymbol{\theta}$ | Decoder parameter vector | 解码器参数 | $n_\theta\times1$ |
| $\boldsymbol{\phi}$ | Encoder parameter vector | 编码器参数 | $n_\phi\times1$ |
| $\boldsymbol{\mu}_\phi(\mathbf{x})$ | Posterior mean | 后验均值 | $d\times1$ |
| $\boldsymbol{\rho}_\phi(\mathbf{x})$ | Log standard deviation | 对数标准差 | $d\times1$ |
| $\boldsymbol{\sigma}_\phi(\mathbf{x})$ | Standard deviation | 标准差 | $d\times1$ |
| $\boldsymbol{\epsilon}$ | Standard normal noise | 标准正态噪声 | $d\times1$ |
| $q_\phi$ | Approximate Gaussian posterior density | 近似后验概率密度 | scalar |
| $p_\theta$ | Generative model density | 生成模型概率密度 | scalar |
| $f_\theta$ | Reconstruction negative log likelihood | 重构负对数似然 | scalar |
| $\mathcal{L}$ | Evidence lower bound (ELBO) | 证据下界 | scalar |
| $J$ | Negative ELBO, minimized during training | 负证据下界 | scalar |

The variance and log-variance of the j-th latent coordinate are

```math
\sigma_j=e^{\rho_j},\qquad
\sigma_j^2=e^{2\rho_j},\qquad
\log \sigma_j^2=2\rho_j.
```

**Important:** $\rho_j$ is the logarithm of the standard deviation, not the logarithm of the variance.

### 2.2 Gradient and control-variate notation

For a single observation and fixed parameters, define the encoder output pair and its Jacobian:

```math
\boldsymbol{\eta}_j=
\begin{bmatrix}
\mu_j\\
\rho_j
\end{bmatrix},
\qquad
\mathbf{A}_j
=\frac{\partial\boldsymbol{\eta}_j}
{\partial\boldsymbol{\phi}^{T}}
=
\begin{bmatrix}
\frac{\partial\mu_j}{\partial\phi_1}&\cdots&
\frac{\partial\mu_j}{\partial\phi_{n_\phi}}\\
\frac{\partial\rho_j}{\partial\phi_1}&\cdots&
\frac{\partial\rho_j}{\partial\phi_{n_\phi}}
\end{bmatrix}
\in\mathbb{R}^{2\times n_\phi}.
```

| Symbol | Mathematical or statistical meaning | Dimension |
|---|---|---|
| $j$ | Latent-coordinate index | $1,\ldots,d$ |
| $m$ | Production-sample index | $1,\ldots,M$ |
| $i$ | Pilot-sample index | $1,\ldots,P$ |
| $\mathbf{G}_j$ | Random two-component reconstruction gradient | $2\times1$ |
| $\mathbf{g}_j$ | Expected reconstruction gradient | $2\times1$ |
| $\mathbf{u}_j$ | Centered gradient, with mean zero | $2\times1$ |
| $\mathbf{h}_j$ | Two Hermite control features of latent noise | $2\times1$ |
| $\mathbf{B}_j$ | Matrix of control coefficients | $2\times2$ |
| $\widehat{\mathbf B}_j$ | Coefficients estimated using pilot samples | $2\times2$ |
| $\mathbf{B}_*$ | Population-optimal coefficient matrix (oracle) | $2\times2$ |
| $\mathbf{C}_{hh}$ | Population control covariance | $2\times2$ |
| $\mathbf{C}_{hG}$ | Population control-gradient cross-covariance | $2\times2$ |
| $\boldsymbol{\Sigma}_G$ | Gradient covariance matrix | $2\times2$ |
| $\mathbf{g}_{\mathrm{KL},j}$ | Exact KL gradient with respect to encoder outputs | $2\times1$ |
| $\mathcal{P}$ | Information from independent pilot samples | sigma-algebra |
| $P,M,K$ | Pilot, production, and total sample counts | $K=P+M$ |
| $\lambda$ | Ridge penalty used to stabilize the pilot fit | positive scalar |
| $V(\mathbf G)$ | Total variance, measured by covariance trace | nonnegative scalar |

A random vector, its mean, centered version and covariance are related by

```math
\begin{aligned}
\mathbf{g}_j&=\mathbb{E}[\mathbf{G}_j],\\
\mathbf{u}_j&=\mathbf{G}_j-\mathbf{g}_j,\\
\boldsymbol{\Sigma}_{G_j}
&=\mathbb{E}[\mathbf{u}_j\mathbf{u}_j^T],\\
V(\mathbf G_j)&=\operatorname{tr}(\boldsymbol{\Sigma}_{G_j})
=\mathbb{E}[\Vert\mathbf{u}_j\Vert_2^2].
\end{aligned}
```

In words, total gradient variance is the expected squared Euclidean distance between a sampled gradient and its population mean.

The two-dimensional control vector and coefficient matrix are

```math
\mathbf{h}_j=
\begin{bmatrix}
\epsilon_j\\
(\epsilon_j^2-1)/\sqrt{2}
\end{bmatrix},
\qquad
\mathbf B_j=
\begin{bmatrix}
b_{11}&b_{12}\\
b_{21}&b_{22}
\end{bmatrix}.
```

Therefore the control correction has two components:

```math
\mathbf{B}_j^T\mathbf{h}_j=
\begin{bmatrix}
b_{11}\epsilon_j+b_{21}(\epsilon_j^2-1)/\sqrt{2}\\
b_{12}\epsilon_j+b_{22}(\epsilon_j^2-1)/\sqrt{2}
\end{bmatrix}.
```

The first column of the coefficient matrix corrects the posterior-mean gradient; the second column corrects the log-standard-deviation gradient.

## 3. Step-by-Step Derivation — 逐步数学推导

### 3.1 Deriving the variational objective

**Step 1. Marginalize the latent variable.**

```math
p_\theta(\mathbf{x})
=\int_{\mathbb R^d}p_\theta(\mathbf{x},\mathbf{z})\,d\mathbf{z}.
```

**Step 2. Introduce the approximate posterior.** Assuming the required support and integrability conditions,

```math
\begin{aligned}
p_\theta(\mathbf{x})
&=\int_{\mathbb R^d}
q_\phi(\mathbf{z}\mid\mathbf{x})
\frac{p_\theta(\mathbf{x},\mathbf{z})}
{q_\phi(\mathbf{z}\mid\mathbf{x})}\,d\mathbf{z}\\
&=\mathbb E_{q_\phi}
\left[
\frac{p_\theta(\mathbf{x},\mathbf{z})}
{q_\phi(\mathbf{z}\mid\mathbf{x})}
\right].
\end{aligned}
```

**Step 3. Apply Jensen's inequality to the concave logarithm.**

```math
\begin{aligned}
\log p_\theta(\mathbf{x})
&\geq
\mathbb E_{q_\phi}\left[
\log\frac{p_\theta(\mathbf{x},\mathbf{z})}
{q_\phi(\mathbf{z}\mid\mathbf{x})}
\right]\\
&=\mathbb E_{q_\phi}[\log p_\theta(\mathbf{x}\mid\mathbf{z})]
-D_{\mathrm{KL}}(q_\phi\Vert p).
\end{aligned}
```

**Step 4. Change the maximization problem to minimization.** Define the reconstruction loss and negative ELBO:

```math
f_\theta(\mathbf{z},\mathbf{x})
=-\log p_\theta(\mathbf{x}\mid\mathbf{z}).
```

```math
\boxed{
J(\theta,\phi;\mathbf{x})
=-\mathcal L(\theta,\phi;\mathbf{x})
=\mathbb E_{q_\phi}[f_\theta(\mathbf z,\mathbf x)]
+D_{\mathrm{KL}}(q_\phi\Vert p).
}
```

The reconstruction term measures how well the decoder explains the observation; the KL term regularizes the approximate Gaussian posterior toward the prior.

### 3.2 Pathwise (reparameterization) gradient

**Step 1. Replace parameter-dependent sampling with parameter-free Gaussian noise.**

```math
\boldsymbol{\epsilon}\sim\mathcal N(\mathbf 0,\mathbf I_d),\qquad
\mathbf{z}=\boldsymbol{\mu}
+e^{\boldsymbol{\rho}}\odot\boldsymbol{\epsilon}.
```

Componentwise,

```math
z_j=\mu_j+e^{\rho_j}\epsilon_j.
```

Since the distribution of the noise no longer depends on encoder parameters, the reconstruction expectation can be written as the integral

```math
J_{\mathrm{rec}}
=\int_{\mathbb R^d}
f_\theta(\boldsymbol{\mu}+e^{\boldsymbol{\rho}}\odot\boldsymbol{\epsilon},
\mathbf{x})\,\varphi_d(\boldsymbol{\epsilon})
\,d\boldsymbol{\epsilon},
```

where $\varphi_d$ is the standard multivariate Gaussian density.

**Step 2. Differentiate the reparameterization while keeping the noise fixed.**

```math
\begin{aligned}
\frac{\partial z_j}{\partial\mu_j}
&=\frac{\partial}{\partial\mu_j}(\mu_j+e^{\rho_j}\epsilon_j)=1,\\
\frac{\partial z_j}{\partial\rho_j}
&=\frac{\partial}{\partial\rho_j}(\mu_j+e^{\rho_j}\epsilon_j)
=e^{\rho_j}\epsilon_j=\sigma_j\epsilon_j.
\end{aligned}
```

For a different latent coordinate $\ell\ne j$, the corresponding cross-derivatives of these encoder outputs are zero.

**Step 3. Apply the multivariate chain rule.**

```math
\begin{aligned}
G_{\mu,j}
&=\sum_{\ell=1}^{d}
\frac{\partial f_\theta}{\partial z_\ell}
\frac{\partial z_\ell}{\partial\mu_j}
=\frac{\partial f_\theta}{\partial z_j},\\
G_{\rho,j}
&=\sum_{\ell=1}^{d}
\frac{\partial f_\theta}{\partial z_\ell}
\frac{\partial z_\ell}{\partial\rho_j}
=\frac{\partial f_\theta}{\partial z_j}\,\sigma_j\epsilon_j.
\end{aligned}
```

**Step 4. Differentiate under the integral sign.** Assume differentiability and a locally integrable dominating derivative so that differentiation and integration can be interchanged:

```math
\begin{aligned}
\nabla_{\boldsymbol{\eta}_j}J_{\mathrm{rec}}
&=\int_{\mathbb R^d}
\nabla_{\boldsymbol{\eta}_j}f_\theta
\,\varphi_d(\boldsymbol{\epsilon})\,d\boldsymbol{\epsilon}\\
&=\mathbb E_{\boldsymbol{\epsilon}}
\left[
\begin{bmatrix}
\frac{\partial f_\theta}{\partial z_j}\\
\frac{\partial f_\theta}{\partial z_j}\sigma_j\epsilon_j
\end{bmatrix}
\right].
\end{aligned}
```

Thus,

```math
\boxed{
\mathbf{G}_j=
\begin{bmatrix}
G_{\mu,j}\\
G_{\rho,j}
\end{bmatrix}
=
\begin{bmatrix}
\frac{\partial f_\theta}{\partial z_j}\\
\frac{\partial f_\theta}{\partial z_j}\sigma_j\epsilon_j
\end{bmatrix},
\qquad
\mathbf{g}_j=\mathbb E[\mathbf{G}_j].
}
```

### 3.3 Exact Gaussian KL gradient

For independent Gaussian posterior coordinates and a standard normal prior, the KL divergence is the sum of univariate terms:

```math
\begin{aligned}
D_{\mathrm{KL}}(q_\phi\Vert p)
&=\sum_{j=1}^{d}\mathbb E_{q_\phi}
[\log q_j(z_j)-\log p_j(z_j)]\\
&=\sum_{j=1}^{d}\mathbb E_{q_\phi}
\left[-\rho_j-\frac{(z_j-\mu_j)^2}{2\sigma_j^2}
+\frac{z_j^2}{2}\right].
\end{aligned}
```

Use the Gaussian second moments:

```math
\mathbb E[(z_j-\mu_j)^2]=\sigma_j^2,\qquad
\mathbb E[z_j^2]=\mu_j^2+\sigma_j^2.
```

Substitute them, and express the result in terms of $\rho_j$:

```math
\begin{aligned}
D_{\mathrm{KL}}(q_\phi\Vert p)
&=\sum_{j=1}^{d}\left[-\rho_j-\frac12+
\frac12(\mu_j^2+\sigma_j^2)\right]\\
&=\frac12\sum_{j=1}^{d}
(\mu_j^2+e^{2\rho_j}-1-2\rho_j).
\end{aligned}
```

Differentiate each term separately:

```math
\begin{aligned}
\frac{\partial D_{\mathrm{KL}}}{\partial\mu_j}
&=\frac12(2\mu_j)=\mu_j,\\
\frac{\partial D_{\mathrm{KL}}}{\partial\rho_j}
&=\frac12(2e^{2\rho_j}-2)=e^{2\rho_j}-1.
\end{aligned}
```

Therefore the baseline pathwise estimate using K independent samples is

```math
\boxed{
\widehat{\mathbf g}_{\mathrm{PW},j}
=\frac{1}{K}\sum_{m=1}^{K}\mathbf G_j^{(m)}
+\underbrace{
\begin{bmatrix}
\mu_j\\
e^{2\rho_j}-1
\end{bmatrix}}_{\mathbf g_{\mathrm{KL},j}}.
}
```

No random approximation is required for the analytic KL term.

### 3.4 Score-function gradient

The score-function method differentiates the distribution instead of differentiating the sampled latent variable.

**Step 1. Start from the original expectation, holding the decoder fixed.**

```math
J_{\mathrm{rec}}=\int f_\theta(\mathbf z,\mathbf x)
q_\phi(\mathbf z\mid\mathbf x)\,d\mathbf z.
```

Under appropriate differentiation-under-the-integral conditions,

```math
\begin{aligned}
\nabla_\phi J_{\mathrm{rec}}
&=\int f_\theta(\mathbf z,\mathbf x)
\nabla_\phi q_\phi(\mathbf z\mid\mathbf x)\,d\mathbf z\\
&=\int f_\theta(\mathbf z,\mathbf x)
q_\phi(\mathbf z\mid\mathbf x)
\nabla_\phi\log q_\phi(\mathbf z\mid\mathbf x)\,d\mathbf z\\
&=\mathbb E_{q_\phi}
[f_\theta(\mathbf z,\mathbf x)
\nabla_\phi\log q_\phi(\mathbf z\mid\mathbf x)].
\end{aligned}
```

The second equality uses $\nabla q=q\nabla\log q$ where the density is positive.

**Step 2. Compute the Gaussian score explicitly in one latent dimension.**

```math
q(z)=\frac{1}{\sqrt{2\pi}e^\rho}
\exp\left[-\frac{(z-\mu)^2}{2e^{2\rho}}\right].
```

Taking logarithms:

```math
\log q(z)=-\frac12\log(2\pi)-\rho
-\frac12(z-\mu)^2e^{-2\rho}.
```

**Step 3. Differentiate at fixed z, not fixed noise.**

```math
\begin{aligned}
\frac{\partial\log q(z)}{\partial\mu}
&=-\frac12 e^{-2\rho}\,2(z-\mu)(-1)\\
&=(z-\mu)e^{-2\rho}\\
&=\frac{z-\mu}{\sigma^2}=\frac{\epsilon}{\sigma}.
\end{aligned}
```

```math
\begin{aligned}
\frac{\partial\log q(z)}{\partial\rho}
&=-1-\frac12(z-\mu)^2(-2e^{-2\rho})\\
&=-1+\frac{(z-\mu)^2}{\sigma^2}\\
&=\epsilon^2-1.
\end{aligned}
```

**Step 4. Substitute the score into the Monte Carlo estimator.**

```math
\boxed{
\widehat{\mathbf g}_{\mathrm{SF},j}
=\frac1K\sum_{m=1}^{K}
f_\theta(\mathbf z^{(m)},\mathbf x)
\begin{bmatrix}
\epsilon_j^{(m)}/\sigma_j\\
(\epsilon_j^{(m)})^2-1
\end{bmatrix}
+\mathbf g_{\mathrm{KL},j}.
}
```

The scalar experiment compares reconstruction gradients without the KL term; the latter is deterministic and would simply shift both estimators. The score-function baseline is unadjusted, not a learned-baseline score estimator.

### 3.5 Adaptive Hermite control variates

**Step 1. Select known-zero-mean features.**

```math
\mathbf h_j^{(m)}=
\begin{bmatrix}
\epsilon_j^{(m)}\\
((\epsilon_j^{(m)})^2-1)/\sqrt 2
\end{bmatrix}.
```

Section 4 verifies their zero means and identity covariance.

**Step 2. Use one independent pilot sample set to estimate the coefficients.**

```math
\overline{\mathbf h}_{P,j}
=\frac1P\sum_{i=1}^{P}\mathbf h_j^{(i)},
\qquad
\overline{\mathbf G}_{P,j}
=\frac1P\sum_{i=1}^{P}\mathbf G_j^{(i)}.
```

For each coordinate, define the sample control covariance and control-gradient cross-covariance, using normalization by P (matching the implementation):

```math
\widehat{\mathbf C}_{hh,j}
=\frac1P\sum_{i=1}^{P}
(\mathbf h_j^{(i)}-\overline{\mathbf h}_{P,j})
(\mathbf h_j^{(i)}-\overline{\mathbf h}_{P,j})^T.
```

```math
\widehat{\mathbf C}_{hG,j}
=\frac1P\sum_{i=1}^{P}
(\mathbf h_j^{(i)}-\overline{\mathbf h}_{P,j})
(\mathbf G_j^{(i)}-\overline{\mathbf G}_{P,j})^T.
```

**Step 3. Fit the ridge-regression coefficient.**

The objective minimizes the centered sample residual plus a regularization penalty:

```math
\begin{aligned}
R_P(\mathbf B)
&=\frac1P\sum_{i=1}^{P}
\left\Vert
(\mathbf G_j^{(i)}-\overline{\mathbf G}_{P,j})
-\mathbf B^T(\mathbf h_j^{(i)}-\overline{\mathbf h}_{P,j})
\right\Vert_2^2\\
&\quad+\lambda\Vert\mathbf B\Vert_F^2.
\end{aligned}
```

Using trace identities, its matrix derivative is

```math
\nabla_{\mathbf B}R_P
=-2\widehat{\mathbf C}_{hG,j}
+2\widehat{\mathbf C}_{hh,j}\mathbf B
+2\lambda\mathbf B.
```

Set the derivative equal to the zero matrix and rearrange:

```math
\begin{aligned}
-2\widehat{\mathbf C}_{hG,j}
+2(\widehat{\mathbf C}_{hh,j}+\lambda\mathbf I_2)\widehat{\mathbf B}_j&=\mathbf 0,\\
(\widehat{\mathbf C}_{hh,j}+\lambda\mathbf I_2)\widehat{\mathbf B}_j
&=\widehat{\mathbf C}_{hG,j},\\
\boxed{\widehat{\mathbf B}_j
=(\widehat{\mathbf C}_{hh,j}+\lambda\mathbf I_2)^{-1}
\widehat{\mathbf C}_{hG,j}.}
\end{aligned}
```

Here $\lambda=0.05$ in the experiments. The positive penalty guarantees invertibility, even when the pilot design is rank-deficient. The numerical implementation solves this linear system rather than constructing an inverse.

**Step 4. Correct the reconstruction gradient using fresh production samples.**

```math
\begin{aligned}
\widetilde{\mathbf G}_j^{(m)}
&=\mathbf G_j^{(m)}-\widehat{\mathbf B}_j^{T}\mathbf h_j^{(m)},\\
\widehat{\mathbf g}_{\mathrm{CV},j}
&=\frac1M\sum_{m=1}^{M}\widetilde{\mathbf G}_j^{(m)}
+\mathbf g_{\mathrm{KL},j}.
\end{aligned}
```

Combining the equations produces the core estimator:

```math
\boxed{
\widehat{\mathbf g}_{\mathrm{CV},j}
=\frac1M\sum_{m=1}^{M}
\left(\mathbf G_j^{(m)}-\widehat{\mathbf B}_j^{T}\mathbf h_j^{(m)}\right)
+\begin{bmatrix}\mu_j\\e^{2\rho_j}-1\end{bmatrix}.
}
```

The pilot and production sets are independent at fixed model parameters. The coefficient is held constant for the encoder-gradient calculation. The implementation uses all $K=P+M$ samples for the uncorrected decoder gradient, and only the M production samples for the corrected encoder gradient.

### 3.6 From the latent-output gradient to neural-network weights

For each encoder parameter $\phi_r$, the multivariate chain rule gives

```math
\frac{\partial J}{\partial\phi_r}
=\sum_{j=1}^{d}
\left[
\frac{\partial J}{\partial\mu_j}
\frac{\partial\mu_j}{\partial\phi_r}
+
\frac{\partial J}{\partial\rho_j}
\frac{\partial\rho_j}{\partial\phi_r}
\right].
```

Stacking the individual parameter derivatives into a column vector yields

```math
\boxed{
\widehat{\nabla_\phi J}
=\sum_{j=1}^{d}\mathbf A_j^{T}
\widehat{\mathbf g}_{\mathrm{CV},j}
\in\mathbb R^{n_\phi}.
}
```

For a minibatch of N observations, average over the examples:

```math
\widehat{\nabla_\phi J_{\mathrm{batch}}}
=\frac1N\sum_{b=1}^{N}\sum_{j=1}^{d}
\mathbf A_{b,j}^{T}\widehat{\mathbf g}_{\mathrm{CV},b,j}.
```

The corrected gradient, not the latent sample or the control matrix itself, is passed to the optimizer.

### 3.7 Bernoulli decoder: explicit deep-learning chain rule

For the nonlinear digits VAE, write the decoder using column-vector notation:

```math
\mathbf t=\tanh(\mathbf W_1\mathbf z+\mathbf b_1),\qquad
\mathbf s=\mathbf W_2\mathbf t+\mathbf b_2,\qquad
\widehat{\mathbf x}=\operatorname{sigmoid}(\mathbf s).
```

Here $\mathbf W_1\in\mathbb R^{24\times4}$ and $\mathbf W_2\in\mathbb R^{64\times24}$ for the experimental architecture. The implementation stores the corresponding transposes because it uses row batches.

For binary pixel observations,

```math
f_\theta(\mathbf z,\mathbf x)
=-\sum_{r=1}^{n}
\left[x_r\log\widehat x_r+(1-x_r)\log(1-\widehat x_r)\right].
```

The equivalent logit-space form and derivative are

```math
\begin{aligned}
f_\theta(\mathbf z,\mathbf x)
&=\sum_{r=1}^{n}\left[\log(1+e^{s_r})-x_rs_r\right],\\
\frac{\partial f_\theta}{\partial s_r}
&=\frac{e^{s_r}}{1+e^{s_r}}-x_r=\widehat x_r-x_r.
\end{aligned}
```

Since the derivative of the hyperbolic tangent is one minus its square,

```math
\begin{aligned}
\boldsymbol{\delta}_s&=\widehat{\mathbf x}-\mathbf x,\\
\boldsymbol{\delta}_t&=
(\mathbf W_2^T\boldsymbol{\delta}_s)
\odot(\mathbf 1-\mathbf t\odot\mathbf t),\\
\boxed{\nabla_\mathbf z f_\theta
=\mathbf W_1^T\boldsymbol{\delta}_t.}
\end{aligned}
```

Substituting the j-th component of this last vector into Section 3.2 supplies the pathwise gradient used in the adaptive estimator. This is the direct mathematical link between the Monte Carlo method and the actual NumPy VAE.

## 4. Intermediate Calculations — 中间计算

### 4.1 Gaussian moments and the Hermite control covariance

Let $\epsilon\sim\mathcal N(0,1)$ have density

```math
\varphi(t)=\frac{1}{\sqrt{2\pi}}\exp(-t^2/2).
```

A standard normal density is symmetric about zero, so its odd moments vanish:

```math
\mathbb E[\epsilon]=\int_{-\infty}^{\infty}t\varphi(t)\,dt=0,
\qquad
\mathbb E[\epsilon^3]=0.
```

To evaluate even moments, observe that $\varphi'(t)=-t\varphi(t)$. Integration by parts gives, for integers $r\geq2$,

```math
\begin{aligned}
\mathbb E[\epsilon^r]
&=\int_{-\infty}^{\infty}t^r\varphi(t)\,dt\\
&=-\int_{-\infty}^{\infty}t^{r-1}\varphi'(t)\,dt\\
&=-\left[t^{r-1}\varphi(t)\right]_{-\infty}^{\infty}
+(r-1)\int_{-\infty}^{\infty}t^{r-2}\varphi(t)\,dt\\
&=(r-1)\mathbb E[\epsilon^{r-2}].
\end{aligned}
```

The boundary term vanishes because Gaussian decay is faster than polynomial growth. Since $\mathbb E[\epsilon^0]=1$,

```math
\mathbb E[\epsilon^2]=1,\qquad
\mathbb E[\epsilon^4]=3,\qquad
\mathbb E[\epsilon^6]=15.
```

Now define $h_1=\epsilon$ and $h_2=(\epsilon^2-1)/\sqrt{2}$. Their means are

```math
\begin{aligned}
\mathbb E[h_1]&=\mathbb E[\epsilon]=0,\\
\mathbb E[h_2]&=\frac{\mathbb E[\epsilon^2]-1}{\sqrt 2}
=\frac{1-1}{\sqrt2}=0.
\end{aligned}
```

Compute every entry of the control covariance:

```math
\begin{aligned}
\mathbb E[h_1^2]&=\mathbb E[\epsilon^2]=1,\\
\mathbb E[h_1h_2]
&=\frac{\mathbb E[\epsilon^3]-\mathbb E[\epsilon]}{\sqrt2}=0,\\
\mathbb E[h_2^2]
&=\frac12\mathbb E[(\epsilon^2-1)^2]\\
&=\frac12(\mathbb E[\epsilon^4]-2\mathbb E[\epsilon^2]+1)\\
&=\frac12(3-2+1)=1.
\end{aligned}
```

Hence,

```math
\boxed{
\mathbb E[\mathbf h]=
\begin{bmatrix}0\\0\end{bmatrix},
\qquad
\mathbf C_{hh}=\mathbb E[\mathbf h\mathbf h^T]
=\begin{bmatrix}1&0\\0&1\end{bmatrix}.
}
```

This verifies that the two features have zero expectation, unit variance and no linear correlation. Independence between the two features is neither true nor required.

### 4.2 Expected reconstruction gradient in the quadratic Gaussian model

Consider the Gaussian regression-style reconstruction objective

```math
f(z)=\frac12(z-a)^2,
\qquad z=\mu+\sigma\epsilon,\qquad \sigma=e^\rho.
```

Define $\delta=\mu-a$. Substitute the reparameterized random variable and expand the square:

```math
\begin{aligned}
J_{\mathrm{rec}}
&=\frac12\mathbb E[(\mu+\sigma\epsilon-a)^2]\\
&=\frac12\mathbb E[(\delta+\sigma\epsilon)^2]\\
&=\frac12\mathbb E[\delta^2+2\delta\sigma\epsilon+\sigma^2\epsilon^2]\\
&=\frac12\left(\delta^2+2\delta\sigma\underbrace{\mathbb E[\epsilon]}_{0}
+\sigma^2\underbrace{\mathbb E[\epsilon^2]}_{1}\right)\\
&=\frac12\left((\mu-a)^2+e^{2\rho}\right).
\end{aligned}
```

Take both exact partial derivatives:

```math
\begin{aligned}
g_\mu
&=\frac{\partial J_{\mathrm{rec}}}{\partial\mu}
=\frac12\cdot2(\mu-a)=\delta,\\
g_\rho
&=\frac{\partial J_{\mathrm{rec}}}{\partial\rho}
=\frac12\cdot2e^{2\rho}=\sigma^2.
\end{aligned}
```

Now derive the random pathwise gradients by the chain rule instead:

```math
\begin{aligned}
G_\mu&=\frac{\partial f}{\partial z}\frac{\partial z}{\partial\mu}
=(z-a)\cdot1=\delta+\sigma\epsilon,\\
G_\rho&=\frac{\partial f}{\partial z}\frac{\partial z}{\partial\rho}
=(z-a)\sigma\epsilon\\
&=\delta\sigma\epsilon+\sigma^2\epsilon^2.
\end{aligned}
```

Their expected values reproduce the exact gradient:

```math
\begin{aligned}
\mathbb E[G_\mu]&=\delta+\sigma\mathbb E[\epsilon]=\delta,\\
\mathbb E[G_\rho]
&=\delta\sigma\mathbb E[\epsilon]+\sigma^2\mathbb E[\epsilon^2]
=\sigma^2.
\end{aligned}
```

Therefore,

```math
\boxed{
\mathbf g=
\begin{bmatrix}\delta\\\sigma^2\end{bmatrix},
\quad
\mathbf G-\mathbf g=
\begin{bmatrix}
\sigma\epsilon\\
\delta\sigma\epsilon+\sigma^2(\epsilon^2-1)
\end{bmatrix}.
}
```

### 4.3 All four entries of the gradient covariance matrix

The variance of the mean gradient is

```math
\begin{aligned}
\operatorname{Var}(G_\mu)
&=\mathbb E[(G_\mu-g_\mu)^2]\\
&=\mathbb E[(\sigma\epsilon)^2]\\
&=\sigma^2\mathbb E[\epsilon^2]=\sigma^2.
\end{aligned}
```

The variance of the log-standard-deviation gradient is

```math
\begin{aligned}
\operatorname{Var}(G_\rho)
&=\mathbb E[(G_\rho-g_\rho)^2]\\
&=\mathbb E[(\delta\sigma\epsilon+\sigma^2(\epsilon^2-1))^2]\\
&=\delta^2\sigma^2\mathbb E[\epsilon^2]\\
&\quad+2\delta\sigma^3\mathbb E[\epsilon^3-\epsilon]\\
&\quad+\sigma^4\mathbb E[\epsilon^4-2\epsilon^2+1]\\
&=\delta^2\sigma^2+0+\sigma^4(3-2+1)\\
&=\delta^2\sigma^2+2\sigma^4.
\end{aligned}
```

The off-diagonal covariance is

```math
\begin{aligned}
\operatorname{Cov}(G_\mu,G_\rho)
&=\mathbb E[(G_\mu-g_\mu)(G_\rho-g_\rho)]\\
&=\mathbb E[\sigma\epsilon\{\delta\sigma\epsilon+
\sigma^2(\epsilon^2-1)\}]\\
&=\delta\sigma^2\mathbb E[\epsilon^2]
+\sigma^3\mathbb E[\epsilon^3-\epsilon]\\
&=\delta\sigma^2.
\end{aligned}
```

Covariance is symmetric, so the other off-diagonal element is identical. Assemble the full matrix:

```math
\boxed{
\boldsymbol\Sigma_G=
\begin{bmatrix}
\sigma^2&\delta\sigma^2\\
\delta\sigma^2&\delta^2\sigma^2+2\sigma^4
\end{bmatrix}.
}
```

For K independent samples, covariance of their mean is

```math
\begin{aligned}
\operatorname{Cov}\left(\frac1K\sum_{m=1}^{K}\mathbf G^{(m)}\right)
&=\frac1{K^2}\sum_{m=1}^{K}
\sum_{\ell=1}^{K}\operatorname{Cov}(\mathbf G^{(m)},\mathbf G^{(\ell)})\\
&=\frac{1}{K^2}\sum_{m=1}^{K}\boldsymbol\Sigma_G
=\frac{\boldsymbol\Sigma_G}{K}.
\end{aligned}
```

The cross-sample covariance terms vanish by independence. It follows that

```math
\boxed{
V(\widehat{\mathbf g}_{\mathrm{PW}})
=\frac{\sigma^2+\delta^2\sigma^2+2\sigma^4}{K}.
}
```

**Numerical substitution from Experiment A.**

With $\mu=1.2$, $a=-0.4$, $\delta=1.6$, $\sigma=0.7$:

```math
\begin{aligned}
\sigma^2&=0.49,\\
\delta\sigma^2&=1.6(0.49)=0.784,\\
\delta^2\sigma^2+2\sigma^4
&=2.56(0.49)+2(0.2401)\\
&=1.2544+0.4802=1.7346.
\end{aligned}
```

```math
\boldsymbol\Sigma_G=
\begin{bmatrix}
0.49&0.784\\
0.784&1.7346
\end{bmatrix},
\qquad
\operatorname{tr}(\boldsymbol\Sigma_G)=2.2246.
```

For 16 independent draws, the theoretical covariance trace is

```math
\boxed{V(\widehat{\mathbf g}_{\mathrm{PW},16})
=\frac{2.2246}{16}=0.1390375.}
```

This is a theoretical calculation, not the measured Monte Carlo estimate (0.137728).

### 4.4 Calculate the population-optimal coefficient entry by entry

Let $\mathbf u=\mathbf G-\mathbf g$ and $\mathbf D=\mathbb E[\mathbf h\mathbf u^T]$. For the quadratic example, the four entries of the cross-covariance are

```math
\begin{aligned}
D_{11}&=\mathbb E[\epsilon(\sigma\epsilon)]=\sigma,\\
D_{12}&=\mathbb E[\epsilon\{\delta\sigma\epsilon+
\sigma^2(\epsilon^2-1)\}]=\delta\sigma,\\
D_{21}&=\frac{\sigma}{\sqrt 2}\mathbb E[\epsilon^3-\epsilon]=0,\\
D_{22}&=\frac{1}{\sqrt2}\left[
\delta\sigma\mathbb E[\epsilon^3-\epsilon]
+\sigma^2\mathbb E[(\epsilon^2-1)^2]\right]\\
&=\frac{2\sigma^2}{\sqrt2}=\sqrt2\sigma^2.
\end{aligned}
```

Since the population control covariance is the identity,

```math
\boxed{
\mathbf B_*=\mathbf C_{hh}^{-1}\mathbf D
=\begin{bmatrix}
\sigma&\delta\sigma\\
0&\sqrt2\sigma^2
\end{bmatrix}.
}
```

Inserting the coefficient into the control correction gives

```math
\begin{aligned}
\mathbf B_*^T\mathbf h
&=\begin{bmatrix}\sigma&0\\\delta\sigma&\sqrt2\sigma^2\end{bmatrix}
\begin{bmatrix}\epsilon\\(\epsilon^2-1)/\sqrt2\end{bmatrix}\\
&=\begin{bmatrix}
\sigma\epsilon\\
\delta\sigma\epsilon+\sigma^2(\epsilon^2-1)
\end{bmatrix}
=\mathbf G-\mathbf g.
\end{aligned}
```

Consequently, the oracle-corrected reconstruction gradient equals the population gradient for every noise realization:

```math
\boxed{\mathbf G-\mathbf B_*^T\mathbf h=\mathbf g.}
```

### 4.5 Worked pilot covariance and ridge fit

The following three chosen pilot noise values illustrate the algebra of the coefficient fit; they are not a new experimental dataset or a Monte Carlo result. Keep $\delta=1.6$ and $\sigma=0.7$.

| Pilot i | Noise | First control | Second control | Mean gradient | Log-scale gradient |
|---:|---:|---:|---:|---:|---:|
| 1 | -1 | -1 | 0 | 0.90 | -0.63 |
| 2 | 0 | 0 | -0.707107 | 1.60 | 0 |
| 3 | 1 | 1 | 0 | 2.30 | 1.61 |

The control and gradient sample means are

```math
\overline{\mathbf h}_P=
\begin{bmatrix}0\\-1/(3\sqrt2)\end{bmatrix},
\qquad
\overline{\mathbf G}_P=
\begin{bmatrix}1.6\\0.98/3\end{bmatrix}.
```

The centered control vectors are

```math
\mathbf c_1=\begin{bmatrix}-1\\1/(3\sqrt2)\end{bmatrix},
\quad
\mathbf c_2=\begin{bmatrix}0\\-2/(3\sqrt2)\end{bmatrix},
\quad
\mathbf c_3=\begin{bmatrix}1\\1/(3\sqrt2)\end{bmatrix}.
```

Take the sum of their outer products:

```math
\begin{aligned}
\widehat{\mathbf C}_{hh}
&=\frac13(\mathbf c_1\mathbf c_1^T+
\mathbf c_2\mathbf c_2^T+\mathbf c_3\mathbf c_3^T)\\
&=\frac13
\begin{bmatrix}
2&0\\
0&1/18+4/18+1/18
\end{bmatrix}
=\begin{bmatrix}2/3&0\\0&1/9\end{bmatrix}.
\end{aligned}
```

Because the quadratic gradient satisfies $\mathbf G-\mathbf g=\mathbf B_*^T\mathbf h$ exactly, the centered pilot gradient obeys the same linear relation. Thus,

```math
\begin{aligned}
\widehat{\mathbf C}_{hG}
&=\frac13\sum_{i=1}^{3}
\mathbf c_i(\mathbf G^{(i)}-\overline{\mathbf G}_P)^T\\
&=\widehat{\mathbf C}_{hh}\mathbf B_*\\
&=\begin{bmatrix}2/3&0\\0&1/9\end{bmatrix}
\begin{bmatrix}0.7&1.12\\0&0.49\sqrt2\end{bmatrix}\\
&=\begin{bmatrix}
0.466667&0.746667\\
0&0.49\sqrt2/9
\end{bmatrix}\quad\text{(rounded where shown)}.
\end{aligned}
```

For $\lambda=0.05=1/20$, the pilot coefficient is

```math
\begin{aligned}
\widehat{\mathbf B}
&=(\widehat{\mathbf C}_{hh}+0.05\mathbf I_2)^{-1}
\widehat{\mathbf C}_{hG}\\
&=\begin{bmatrix}40/43&0\\0&20/29\end{bmatrix}
\begin{bmatrix}0.7&1.12\\0&0.49\sqrt2\end{bmatrix}\\
&=\begin{bmatrix}
28/43&44.8/43\\
0&9.8\sqrt2/29
\end{bmatrix}
\approx
\begin{bmatrix}
0.651163&1.041860\\
0&0.477907
\end{bmatrix}.
\end{aligned}
```

The ridge penalty shrinks the pilot-fitted coefficient relative to the oracle. This illustrates why a practical adaptive estimator generally retains some residual variance even when the oracle can eliminate it.

## 5. Mathematical Proof — 数学证明

### 5.1 Theorem 1: Conditional and unconditional unbiasedness

**Assumptions.** Fix the observation and current encoder and decoder parameters. Let the P pilot draws be independent of the M IID production draws. Assume the interchange of differentiation and expectation is valid, the control has known zero expectation, and the corrected gradient is integrable. The estimated matrix is a function only of the pilot information $\mathcal P$.

For notation, suppress the latent index.

```math
\widehat{\mathbf g}_{\mathrm{CV}}
=\frac1M\sum_{m=1}^{M}
(\mathbf G^{(m)}-\widehat{\mathbf B}^{T}\mathbf h^{(m)})
+\mathbf g_{\mathrm{KL}}.
```

**Proof, Step 1: Condition on all pilot information.** Given the pilot samples, the coefficient is fixed. By pilot-production independence,

```math
\begin{aligned}
\mathbb E[\mathbf G^{(m)}\mid\mathcal P]
&=\mathbb E[\mathbf G]=\mathbf g,\\
\mathbb E[\mathbf h^{(m)}\mid\mathcal P]
&=\mathbb E[\mathbf h]=\mathbf 0.
\end{aligned}
```

**Step 2: Apply linearity of conditional expectation.**

```math
\begin{aligned}
\mathbb E[\widehat{\mathbf g}_{\mathrm{CV}}\mid\mathcal P]
&=\frac1M\sum_{m=1}^{M}
\mathbb E[\mathbf G^{(m)}-\widehat{\mathbf B}^{T}\mathbf h^{(m)}
\mid\mathcal P]+\mathbf g_{\mathrm{KL}}\\
&=\frac1M\sum_{m=1}^{M}
(\mathbf g-\widehat{\mathbf B}^{T}\mathbf 0)+\mathbf g_{\mathrm{KL}}\\
&=\mathbf g+\mathbf g_{\mathrm{KL}}\\
&=\nabla_{\boldsymbol{\eta}}J.
\end{aligned}
```

**Step 3: Apply the law of total expectation.**

```math
\begin{aligned}
\mathbb E[\widehat{\mathbf g}_{\mathrm{CV}}]
&=\mathbb E_{\mathcal P}
[\mathbb E[\widehat{\mathbf g}_{\mathrm{CV}}\mid\mathcal P]]\\
&=\mathbb E_{\mathcal P}[\nabla_{\boldsymbol{\eta}}J]\\
&=\nabla_{\boldsymbol{\eta}}J.
\end{aligned}
```

Thus,

```math
\boxed{\mathbb E[\widehat{\mathbf g}_{\mathrm{CV}}]
=\nabla_{\boldsymbol{\eta}}J.}
```

**Step 4: Extend the result to the full encoder network.**

At fixed parameters, $\mathbf A_j$ is deterministic given the observation:

```math
\begin{aligned}
\mathbb E[\widehat{\nabla_\phi J}]
&=\mathbb E\left[\sum_{j=1}^{d}\mathbf A_j^T
\widehat{\mathbf g}_{\mathrm{CV},j}\right]\\
&=\sum_{j=1}^{d}\mathbf A_j^T
\mathbb E[\widehat{\mathbf g}_{\mathrm{CV},j}]\\
&=\sum_{j=1}^{d}\mathbf A_j^T\nabla_{\boldsymbol{\eta}_j}J
=\nabla_\phi J.
\end{aligned}
```

```math
\boxed{\mathbb E[\widehat{\nabla_\phi J}]=\nabla_\phi J.}
```

This proves conditional unbiasedness at a training step. It does not imply that using the same draws for fitting and production will remain unbiased, nor that Adam's nonlinear parameter updates are themselves unbiased. QED.

### 5.2 Theorem 2: Population-optimal control matrix

Let $\mathbf G\in\mathbb R^s$ and $\mathbf h\in\mathbb R^r$ have finite second moments, with $\mathbb E[\mathbf h]=\mathbf 0$. Define

```math
\mathbf u=\mathbf G-\mathbb E[\mathbf G],\quad
\mathbf C=\mathbb E[\mathbf h\mathbf h^T]\in\mathbb R^{r\times r},
\quad
\mathbf D=\mathbb E[\mathbf h\mathbf u^T]\in\mathbb R^{r\times s}.
```

Assume $\mathbf C$ is positive definite. For any deterministic $\mathbf B\in\mathbb R^{r\times s}$, the mean of $\mathbf G-\mathbf B^T\mathbf h$ remains $\mathbb E[\mathbf G]$.

**Proof, Step 1: Expand the covariance.**

```math
\begin{aligned}
\operatorname{Cov}(\mathbf G-\mathbf B^T\mathbf h)
&=\mathbb E[(\mathbf u-\mathbf B^T\mathbf h)
(\mathbf u-\mathbf B^T\mathbf h)^T]\\
&=\boldsymbol\Sigma_G-\mathbf D^T\mathbf B-\mathbf B^T\mathbf D
+\mathbf B^T\mathbf C\mathbf B.
\end{aligned}
```

Taking the trace gives the scalar objective:

```math
\begin{aligned}
F(\mathbf B)&=V(\mathbf G-\mathbf B^T\mathbf h)\\
&=V(\mathbf G)-2\operatorname{tr}(\mathbf B^T\mathbf D)
+\operatorname{tr}(\mathbf B^T\mathbf C\mathbf B).
\end{aligned}
```

**Step 2: Differentiate with respect to the coefficient matrix.**

Since $\mathbf C=\mathbf C^T$,

```math
\begin{aligned}
\nabla_{\mathbf B}\operatorname{tr}(\mathbf B^T\mathbf D)&=\mathbf D,\\
\nabla_{\mathbf B}\operatorname{tr}(\mathbf B^T\mathbf C\mathbf B)
&=(\mathbf C+\mathbf C^T)\mathbf B=2\mathbf C\mathbf B,\\
\nabla_{\mathbf B}F&=-2\mathbf D+2\mathbf C\mathbf B.
\end{aligned}
```

Set the derivative to zero:

```math
\begin{aligned}
-2\mathbf D+2\mathbf C\mathbf B_*&=\mathbf0,\\
\mathbf C\mathbf B_*&=\mathbf D,\\
\boxed{\mathbf B_*=\mathbf C^{-1}\mathbf D.}
\end{aligned}
```

The positive definiteness of $\mathbf C$ makes this minimizer unique.

**Step 3: Complete the square to prove global optimality.**

```math
\begin{aligned}
&\operatorname{tr}\left((\mathbf B-\mathbf B_*)^T
\mathbf C(\mathbf B-\mathbf B_*)\right)\\
&=\operatorname{tr}(\mathbf B^T\mathbf C\mathbf B)
-2\operatorname{tr}(\mathbf B^T\mathbf D)
+\operatorname{tr}(\mathbf D^T\mathbf C^{-1}\mathbf D).
\end{aligned}
```

Rearranging,

```math
\boxed{
\begin{aligned}
F(\mathbf B)=V(\mathbf G)
&-\operatorname{tr}(\mathbf D^T\mathbf C^{-1}\mathbf D)\\
&+\operatorname{tr}\left((\mathbf B-\mathbf B_*)^T
\mathbf C(\mathbf B-\mathbf B_*)\right).
\end{aligned}
}
```

**Step 4: Establish nonnegativity and the oracle bound.**

For a positive-definite matrix, the symmetric matrix square root exists. Thus,

```math
\begin{aligned}
A&=\operatorname{tr}(\mathbf D^T\mathbf C^{-1}\mathbf D)
=\Vert\mathbf C^{-1/2}\mathbf D\Vert_F^2\geq0,\\
\operatorname{tr}((\mathbf B-\mathbf B_*)^T\mathbf C(\mathbf B-\mathbf B_*))
&=\Vert\mathbf C^{1/2}(\mathbf B-\mathbf B_*)\Vert_F^2\geq0.
\end{aligned}
```

At the optimum the second nonnegative term vanishes:

```math
\boxed{V(\mathbf G-\mathbf B_*^T\mathbf h)=V(\mathbf G)-A\leq V(\mathbf G).}
```

This establishes a variance bound for the population-optimal single-draw control estimator. For the exact Gaussian quadratic example, $A=V(\mathbf G)$, so the optimal residual variance is zero. QED.

### 5.3 Theorem 3: Finite-budget variance-reduction criterion

Now the coefficient is random because it is estimated using independent pilot samples. Assume the corrected estimator has finite second moments and the same positive-definite population control covariance as in Theorem 2.

Let $K=P+M$ denote the total latent-draw budget, and write $V=V(\mathbf G)$ for the single-draw raw gradient variance.

**Proof, Step 1: Separate coefficient uncertainty from production sampling.**

Condition on the pilot information. The coefficient is fixed and the independent production samples yield

```math
\operatorname{Cov}(\widehat{\mathbf g}_{\mathrm{CV}}\mid\mathcal P)
=\frac1M\operatorname{Cov}(\mathbf G-\widehat{\mathbf B}^T\mathbf h\mid\mathcal P).
```

The exact KL gradient is deterministic and does not affect this covariance.

**Step 2: Apply the law of total covariance.**

```math
\begin{aligned}
\operatorname{Cov}(\widehat{\mathbf g}_{\mathrm{CV}})
&=\mathbb E_{\mathcal P}
[\operatorname{Cov}(\widehat{\mathbf g}_{\mathrm{CV}}\mid\mathcal P)]\\
&\quad+\operatorname{Cov}_{\mathcal P}
(\mathbb E[\widehat{\mathbf g}_{\mathrm{CV}}\mid\mathcal P]).
\end{aligned}
```

The second term is the zero matrix by Theorem 1, because the conditional expectation is the same fixed target for every pilot realization.

**Step 3: Define the coefficient-estimation error penalty.**

Taking the trace, and substituting the completed-square identity from Theorem 2,

```math
\begin{aligned}
V(\widehat{\mathbf g}_{\mathrm{CV}})
&=\frac1M\mathbb E_{\mathcal P}
[V(\mathbf G-\widehat{\mathbf B}^T\mathbf h\mid\mathcal P)]\\
&=\frac1M\left[
V-A+
\mathbb E_{\mathcal P}\operatorname{tr}
((\widehat{\mathbf B}-\mathbf B_*)^T
\mathbf C(\widehat{\mathbf B}-\mathbf B_*))
\right].
\end{aligned}
```

Define

```math
E_B=\mathbb E_{\mathcal P}
[\Vert\mathbf C^{1/2}(\widehat{\mathbf B}-\mathbf B_*)\Vert_F^2]
\geq0.
```

Therefore,

```math
\boxed{V(\widehat{\mathbf g}_{\mathrm{CV}})=\frac{V-A+E_B}{M}.}
```

Here A is the population variance removable by the best linear control, and $E_B$ is the variance penalty due to estimating its coefficient.

**Step 4: Compare with an independent pathwise estimator using all K draws.**

```math
V(\widehat{\mathbf g}_{\mathrm{PW}})=\frac VK.
```

The adaptive estimate has strictly smaller variance precisely when

```math
\begin{aligned}
\frac{V-A+E_B}{M}&<\frac VK\\
K(V-A+E_B)&<MV\\
KV-KA+KE_B&<MV\\
(K-M)V&<K(A-E_B)\\
PV&<K(A-E_B).
\end{aligned}
```

Thus the budget-aware criterion is

```math
\boxed{A-E_B>\frac PK V.}
```

If $V>0$, dividing through by V gives the equivalent fractional criterion

```math
\boxed{\frac{A-E_B}{V}>\frac PK.}
```

For the experiment's 8 pilot and 8 production draws,

```math
\frac{P}{K}=\frac8{16}=\frac12.
```

The effective single-draw reduction must exceed 50% of the original variance for the 8+8 estimator to outperform independent 16-draw averaging.

In the quadratic model, the theoretical threshold is $2.2246/2=1.1123$. The exact oracle removes 2.2246, so a fitted control at this budget wins if its error penalty is below 1.1123. This is a theory-based threshold, not a new experimental measurement.

The formulas apply to the corresponding jointly corrected gradient and control vector. The implementation fits separate local coefficient matrices, and then transforms corrected latent-output gradients by the encoder Jacobians. The unrestricted population oracle above is a theoretical reference; minimizing the local output-gradient variance need not minimize the full parameter-gradient covariance trace. Cross-coordinate covariance and the Jacobian can affect the resulting variance. The actual parameter-level advantage is evaluated empirically in Section 9. QED.

### 5.4 Theoretical conclusions

- **Unbiasedness** depends on a known-zero-mean control, the independence of fitting and evaluation samples, and appropriate regularity conditions.
- **Oracle variance reduction** follows from a positive-semidefinite covariance projection.
- **Adaptive variance reduction at fixed budget** is not guaranteed: the removable variance must outweigh both estimation error and pilot cost.
- **Training efficiency** is not established by a smaller variance alone: actual wall-clock cost and convergence must be measured.

## 6. Worked Numerical Examples — 经典 ML/DL 数值例题

### Example 1: Gaussian latent reconstruction

Let $\mu=1.2$, $a=-0.4$, $\sigma=0.7$, and $\epsilon=0.5$. Then $\delta=1.6$, $z=1.55$, and $z-a=1.95$. The raw sample gradient is $(1.95,0.6825)^T$. The population gradient is $(1.6,0.49)^T$.

Compute $h=(0.5,-0.75/\sqrt2)^T$ and

```math
B_*^T h=\begin{bmatrix}0.7(0.5)\\1.12(0.5)+0.49(-0.75)\end{bmatrix}=\begin{bmatrix}0.35\\0.1925\end{bmatrix}.
```

Subtracting leaves $(1.6,0.49)^T$ exactly. At $K=16$, the theoretical raw trace is

```math
\frac{0.49+1.2544+0.4802}{16}=0.1390375.
```

### Example 2: Antithetic pairs and sample budget

For the same Gaussian model, average gradients from $\epsilon=0.5$ and $-0.5$. The second raw gradient is $(1.25,-0.4375)^T$. Their average is $(1.6,0.1225)^T$. The odd noise cancels but the even noise does not. With eight independent antithetic pairs, theoretical covariance trace is $2\sigma^4/8=0.060025$. The adaptive estimator may improve upon this only if it captures enough remaining even variation.

### Example 3: One Bernoulli decoder neuron

Let $x=1$, $w=2$, $b=-0.2$, $\mu=0.4$, $\sigma=0.5$, $\epsilon=0.6$. Then $z=0.7$, decoder logit $s=wz+b=1.2$, and prediction $\operatorname{sigmoid}(s)=0.768525$. The reconstruction negative log likelihood is $\log(1+e^s)-xs\approx0.263282$.

```math
\partial_z f=w(\operatorname{sigmoid}(s)-x)\approx-0.46295.
```

Hence $G_\mu=-0.46295$ and $G_\rho=-0.138885$. If an independent pilot produces a hypothetical matrix with $B_{1,\mu}=0.15$, $B_{2,\mu}=0.04$, $B_{1,\rho}=-0.08$, and $B_{2,\rho}=0.1$, then

```math
h=(0.6,-0.64/\sqrt2)^T\approx(0.6,-0.45255)^T,
```

```math
B^Th\approx(0.071898,-0.093255)^T.
```

Corrected reconstruction gradient $\approx(-0.534848,-0.045630)^T$. Add exact KL derivatives $(0.4,-0.75)^T$ to get a total sample estimate $\approx(-0.134848,-0.795630)^T$. Individual estimates can move in either direction; variance is a property across repetitions, not one sample.

## 7. NumPy Implementation — 公式与代码对应

The implementation in [experiment.py](experiment.py) is intentionally free of automatic differentiation so every mathematical operation is visible.

| Mathematics | Code |
|---|---|
| $z=\mu+e^\rho\epsilon$ | `forward`: `z=mu+sigma*e` |
| $G=(\partial_z f,\partial_z f\,\sigma\epsilon)$ | `np.stack((dz,dz*sigma*e),-1)` |
| $h=(\epsilon,(\epsilon^2-1)/\sqrt2)$ | `features(e)` |
| $\widehat B=(\widehat C+\lambda I)^{-1}\widehat D$ | `fit_controls(e[:8],g[:8])` using solve |
| $G-\widehat B^Th$ | `correct(e[8:],g[8:],coef)` |
| Exact KL and encoder VJP | `encoder_grad` |
| All-draw decoder gradient | `grads` |
| Trace covariance | `arr.var(0,ddof=1).sum()` |

The NumPy network is a 64→24 tanh encoder with separate four-dimensional mean and log-scale heads; the decoder is 4→24 tanh→64 logits. BCE is computed via stable logaddexp. Adam uses learning rate 0.004.

## 8. PyTorch Verification — 自动微分验证

[verify_torch.py](verify_torch.py) independently differentiates BCE-with-logits and exact KL in double precision. For the adaptive case, it explicitly constructs a detached surrogate correction whose gradients in the mean and log-scale outputs are the desired control subtraction. Decoder gradients are separately differentiated using all draws. It verifies all encoder and decoder parameter tensors for the four methods against the manual NumPy implementation (absolute tolerance $10^{-10}$). The script also checks the scalar Gaussian gradients against the analytic expected objective. The actual maximum absolute parameter-gradient difference across all four methods was $2.78\times10^{-16}$ (float64); the scalar sample-gradient error was $2.22\times10^{-16}$. Actual measured errors are recorded in [results/torch_verification.json](results/torch_verification.json).

## 9. Experimental Analysis — 科研实验和结果

All results below were executed. Configuration and raw results are in [results/](results/). Methods use the same initialization and data order per seed; method-specific noise consumption differs. No hyperparameter grid was selected on test performance.

### Experiment A: scalar Gaussian benchmark

5,000 independently repeated estimates; 16 latent draws except the 8-draw baseline. For adaptive, 8 pilot and 8 production draws. The analytic target is $(1.6,0.49)$. The oracle knows the true coefficient and is not a practical estimator. The score baseline is unadjusted and is not a claim about all score-function estimators.

| Estimator | Mean mu gradient | Mean rho gradient | Trace covariance |
|---|---:|---:|---:|
| Score, 16 | 1.60318 | 0.49001 | 2.481859 |
| Pathwise, 8 | 1.59700 | 0.48819 | 0.281683 |
| Pathwise, 16 | 1.60030 | 0.49121 | 0.137728 |
| Antithetic, 16 | 1.60000 | 0.49299 | 0.059007 |
| Adaptive, 8+8 | 1.60028 | 0.49098 | 0.012477 |
| Oracle, 16 | 1.60000 | 0.49000 | approximately zero |

Adaptive versus independent 16-draw pathwise:

```math
\left(1-\frac{0.0124768}{0.1377277}\right)\times100\%\approx90.94\%.
```
 The unadjusted score estimator has the highest variance here. This scalar case is deliberately favorable: a quadratic objective lies exactly in the chosen Hermite span.

### Experiment B: nonlinear VAE on real handwritten digits

The offline sklearn digits dataset contains 1,797 handwritten 8x8 images; threshold pixel intensity at 0.5 after scaling by 16 to produce Bernoulli observations. Fixed split: 1,347 training and 450 held-out examples. The held-out test data are never used to update model weights. Three seeds, 10 epochs, batch size 64, four-dimensional latent space. The ridge coefficient is 0.05. Negative ELBO uses 64 latent draws per held-out example and analytic KL.

At the final pathwise-16 checkpoint of each seed, fix the parameters and first 32 held-out images. Draw 120 replicate gradient estimates of the complete encoder parameter vector for each method. Compare sample covariance traces; use 8,192 draws as an approximate reference for diagnostic squared error (not exact ground truth). This isolates latent MC variance from minibatch sampling variation.

| Method | Trace covariance, mean ± sample SD across 3 seeds | Epoch 10 held-out negative ELBO, mean ± SD |
|---|---:|---:|
| Pathwise, 8 | 1.14509 ± 0.18438 | 23.14955 ± 0.19071 |
| Pathwise, 16 | 0.57961 ± 0.07170 | 23.14760 ± 0.14934 |
| Antithetic, 16 | 0.34182 ± 0.04313 | 23.10973 ± 0.16410 |
| Adaptive, 8+8 | 0.56438 ± 0.07578 | 23.13606 ± 0.16363 |

The ratio of mean traces gives 2.63% reduction for adaptive versus pathwise-16, but antithetic is better (41.03% reduction versus pathwise-16). The adaptive method's advantage is small at this sample budget; end-of-training negative ELBO differences are small and no significance claim is warranted from three seeds. A stronger method must amortize pilot cost or estimate richer cross-coordinate control structure without losing unbiasedness.

![Executed scalar and VAE diagnostics](results/variance_comparison.svg)

![Held-out objective over epochs](results/training_curves.svg)

The sample budgets match decoder evaluations, **not wall-clock computation**: pilot regression adds overhead. The data show no demonstrated runtime advantage. Fixed-checkpoint covariance results are not a measurement of each method's covariance throughout its own training trajectory.

## 10. Research Limitations — 研究局限性

1. The oracle bound controls conditional variance; learned coefficients can increase it, particularly when pilot samples are scarce.
2. The experiments use a small network and binarized 8x8 digits, not MNIST, CIFAR-10, or large-scale VAEs.
3. Three seeds are exploratory. Report means and sample standard deviations rather than an unsupported statistical significance result.
4. Only per-coordinate first and second Hermite controls are used. Cross-latent interactions and correlated output gradients may leave residual variance.
5. Effective sample budget is distinct from wall-clock budget; future evaluation should report gradient variance per second, memory, and time to a target validation ELBO.
6. The score baseline is intentionally unadjusted; learned score baselines and sticking-the-landing estimators could be included in a more comprehensive study.
7. MSE against the finite 8,192-draw reference is approximate. The mathematical proof, not proximity of Monte Carlo sample means, establishes unbiasedness.
8. No claim of publication-level novelty or demonstrated academic admissions advantage. The natural next study is a preregistered pilot-budget sweep (P=2,4,8,12), lagged independent coefficients, and MNIST evaluation with independent validation/test splits.

## Reproducibility

From this directory, with Python 3.10+:

```bash
pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiment.py
python verify_torch.py
python plot_results.py
```

The digits dataset is bundled with scikit-learn (no external dataset download). Results are deterministic for the recorded seed/configuration up to floating-point and library-version differences. NumPy training and the separate PyTorch verification do not require a GPU. CSV files preserve the individual seed and epoch results; regenerate figures after changing configuration.

## References

- Kingma, D. P., & Welling, M. (2014). *Auto-Encoding Variational Bayes*. ICLR. https://arxiv.org/abs/1312.6114
- Roeder, G., Wu, Y., & Duvenaud, D. (2017). *Sticking the Landing: Simple, Lower-Variance Gradient Estimators for Variational Inference*. NeurIPS. https://arxiv.org/abs/1703.09194
- Mohamed, S., Rosca, M., Figurnov, M., & Mnih, A. (2020). *Monte Carlo Gradient Estimation in Machine Learning*. JMLR, 21(132), 1–62. https://jmlr.org/papers/v21/19-346.html
