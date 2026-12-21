# Adaptive Variance Reduction for Monte Carlo Gradient Estimators in Variational Autoencoders
## 变分自编码器中蒙特卡洛梯度估计器的自适应方差缩减

**Research type:** mathematical derivation and reproducible empirical study (research portfolio; not a peer-reviewed publication).

### Abstract

This study evaluates independent-pilot adaptive control variates for continuous Gaussian variational autoencoders (VAEs). The proposed experimental method regresses the per-example reconstruction gradient onto two zero-mean Hermite features of the latent noise, then applies the fitted coefficients to an independent set of samples. Conditional expectation proves unbiasedness, and a covariance projection gives an oracle variance bound. In a quadratic Gaussian benchmark (5,000 independent gradient estimates), adaptive 8+8 draws reduce the empirical trace of the gradient covariance by 90.94% relative to the independent 16-draw pathwise estimator. In a nonlinear VAE trained on binarized handwritten digits, the corresponding reduction is only 2.63% averaged across three seeds at fixed checkpoints; antithetic sampling performs better. At 10 epochs, held-out negative ELBO values are similar across methods. Double-precision PyTorch autograd verifies the hand-derived NumPy gradients for each estimator. These findings demonstrate both the promise and the budget-dependent limitations of adaptive variance reduction.

**中文摘要：** 本研究将独立预采样与零均值 Hermite 控制变量相结合，推导并证明自适应梯度估计器的条件无偏性、最优系数及固定采样预算下的方差缩减条件。在高斯二次目标中，相比16次独立路径梯度采样，有效降低90.94%的梯度协方差迹；在二值化手写数字VAE中，相同预算下平均仅降低2.63%，且对偶采样表现更好。结论支持进一步研究预采样成本、系数复用与高维控制变量，而非宣称普遍优于其他方法。

**Keywords:** Monte Carlo integration, stochastic gradients, variational autoencoders, control variates, reparameterization, antithetic sampling, gradient covariance.

**Research question.** Under an equal number of latent decoder evaluations, can a fitted control variate reduce variance of an encoder gradient without changing its expectation? This work is an extension of the pathwise-versus-score-function comparison in [the preceding study](../monte-carlo-gradient-vae/). The variance-reduction principle is established literature, not claimed as a novel invention.

## 1. Mathematical Definition — 数学定义

Let x be a fixed observation, and let the generative model have prior $p(z)=\mathcal N(0,I)$ and likelihood $p_\theta(x\mid z)$. The Gaussian encoder is

$$q_\phi(z\mid x)=\mathcal N(\mu_\phi(x),\operatorname{diag}(\sigma_\phi(x)^2)),\qquad \sigma=\exp(\rho).$$

The evidence lower bound (ELBO) is

$$\mathcal L(\theta,\phi;x)=\mathbb E_{z\sim q_\phi}[\log p_\theta(x\mid z)]-D_{\mathrm{KL}}(q_\phi\|p).$$

Minimize negative ELBO:

$$J=\mathbb E_{\epsilon\sim\mathcal N(0,I)}[f_\theta(\mu+\sigma\odot\epsilon,x)]+\tfrac12\sum_j(\mu_j^2+e^{2\rho_j}-1-2\rho_j),$$

where $f_\theta=-\log p_\theta(x\mid z)$. The exact KL term avoids injecting needless Monte Carlo noise. Throughout, gradients are of the *loss*, not the positive ELBO.

For a random gradient vector G with mean g, define its total variance

$$V(G)=\operatorname{tr}(\operatorname{Cov}(G))=\mathbb E\|G-g\|_2^2.$$

A control variate is any random variable with known expectation. The two controls used here, for each latent coordinate j, are

$$h(\epsilon_j)=\begin{bmatrix}\epsilon_j\\(\epsilon_j^2-1)/\sqrt2\end{bmatrix},\qquad \mathbb E[h]=0,\quad \mathbb E[hh^T]=I_2.$$

## 2. Symbol Explanation — 符号解释

| Symbol | Meaning | Shape (single example) |
|---|---|---|
| $x$ | input, binarized image | 64-vector in digit experiment |
| $z$ | Gaussian latent sample | d-vector |
| $\theta,\phi$ | decoder and encoder parameters | parameter vectors |
| $\mu,\rho,\sigma$ | posterior mean, log standard deviation, standard deviation | each d-vector |
| $\epsilon$ | independent standard normal latent noise | d-vector |
| $f_\theta$ | reconstruction negative log likelihood | scalar |
| $G_j$ | sampled reconstruction derivatives with respect to $(\mu_j,\rho_j)$ | 2-vector |
| $h_j$ | Hermite control features for coordinate j | 2-vector |
| $B_j$ | control coefficient matrix, controls by gradients | 2 x 2 |
| $P,M,K$ | pilot, production and total draws | $K=P+M$ |
| $\lambda$ | ridge regularization for pilot fit | scalar |
| $\operatorname{Cov}$ | covariance over latent draws conditional on fixed x and parameters | matrix |

## 3. Step-by-Step Derivation — 逐步数学推导

### 3.1 Reparameterization

Write $z_j=\mu_j+e^{\rho_j}\epsilon_j$. Then

$$\frac{\partial z_j}{\partial\mu_j}=1,\qquad\frac{\partial z_j}{\partial\rho_j}=\sigma_j\epsilon_j.$$

Under differentiability and integrable dominating derivatives, differentiate under the expectation:

$$\nabla_{(\mu_j,\rho_j)}\mathbb E[f_\theta]=\mathbb E\left[\begin{bmatrix}\partial_{z_j} f_\theta\\\partial_{z_j} f_\theta\,\sigma_j\epsilon_j\end{bmatrix}\right]=\mathbb E[G_j].$$

KL gradients follow immediately:

$$\partial_{\mu_j}\mathrm{KL}=\mu_j,\qquad \partial_{\rho_j}\mathrm{KL}=e^{2\rho_j}-1.$$

The independent pathwise estimator averages K copies of G, then adds the deterministic KL gradient.

### 3.2 Score-function comparator

For reconstruction f independent of the encoder parameters except through z, use $\partial q=q\,\partial\log q$:

$$\nabla_\phi\mathbb E_q[f]=\int f(z)\nabla_\phi q(z)\,dz=\mathbb E_q[f(z)\nabla_\phi\log q(z)].$$

For a one-dimensional location/log-scale Gaussian, differentiate log q holding z fixed:

$$\log q=-\rho-\tfrac12(z-\mu)^2e^{-2\rho}-\tfrac12\log(2\pi),$$

$$\partial_\mu\log q=(z-\mu)e^{-2\rho}=\epsilon/\sigma,\qquad\partial_\rho\log q=-1+(z-\mu)^2e^{-2\rho}=\epsilon^2-1.$$

The score comparator is used in the scalar benchmark only. The neural experiment focuses on practical continuous reparameterized alternatives.

### 3.3 Adaptive control variate

For each x and latent coordinate, fit a separate matrix on P independent pilot samples:

$$\widehat B=(\widehat C_{hh}+\lambda I)^{-1}\widehat C_{hG},$$

with centered sample cross-products normalized by P. Apply it to M new samples:

$$\widehat g_{\mathrm{CV},j}=\frac1M\sum_{m=1}^M\left(G_j^{(m)}-\widehat B_j^T h_j^{(m)}\right)+\begin{bmatrix}\mu_j\\e^{2\rho_j}-1\end{bmatrix}.$$

The coefficient depends on x, current parameters and independent pilot randomness. It is recalculated every minibatch, and held constant when computing the gradient (stop-gradient). Only production samples contribute to the encoder estimate; all K samples contribute to the decoder gradient.

To obtain the model-parameter gradient, apply the encoder Jacobian transpose:

$$\widehat{\nabla_\phi J}=\sum_{j=1}^d J_{(\mu_j,\rho_j),\phi}^{T}\widehat g_{\mathrm{CV},j}.$$

Average this over training examples.

## 4. Intermediate Calculations — 中间计算

Consider a Gaussian regression-style reconstruction loss $f(z)=\tfrac12(z-a)^2$, with $\delta=\mu-a$. Then

$$J_{rec}=\tfrac12\mathbb E[(\delta+\sigma\epsilon)^2]=\tfrac12(\delta^2+\sigma^2).$$

Because $\mathbb E[\epsilon]=0$ and $\mathbb E[\epsilon^2]=1$,

$$g_\mu=\delta,\qquad g_\rho=\sigma^2.$$

Expand the sample gradients:

$$G_\mu=\delta+\sigma\epsilon,$$

$$G_\rho=(\delta+\sigma\epsilon)\sigma\epsilon=\delta\sigma\epsilon+\sigma^2\epsilon^2.$$

Subtract the exact expectation:

$$G-\mathbb E[G]=\begin{bmatrix}\sigma\epsilon\\\delta\sigma\epsilon+\sigma^2(\epsilon^2-1)\end{bmatrix}.$$

Thus the exact coefficient is

$$B_* = \begin{bmatrix}\sigma&\delta\sigma\\0&\sqrt2\sigma^2\end{bmatrix}.$$

As $\mathbb E[\epsilon^3]=0$ and $\mathbb E[\epsilon^4]=3$,

$$\operatorname{Var}(G_\mu)=\sigma^2,$$

$$\operatorname{Var}(G_\rho)=\delta^2\sigma^2+2\sigma^4,$$

$$\operatorname{Cov}(G_\mu,G_\rho)=\delta\sigma^2.$$

For K IID draws, each covariance divides by K.

## 5. Mathematical Proof — 数学证明

**Theorem 1 (conditional unbiasedness).** Assume finite first moments, fixed x and model parameters, and independent pilot and production noises. Let $\widehat B$ be any pilot-measurable finite coefficient with integrable corrected gradient. Then

$$\mathbb E[\widehat g_{CV}\mid\widehat B]=\mathbb E[G]-\widehat B^T\underbrace{\mathbb E[h]}_{0}+g_{KL}=\nabla J.$$

Taking expectation over the pilot proves unbiasedness. The chain rule preserves unbiasedness of parameter gradients because the encoder Jacobian is fixed conditional on x and current parameters. The result does not justify reusing production noise to fit the coefficient.

**Theorem 2 (population oracle).** With centered gradient $u=G-\mathbb E[G]$, $C=\mathbb E[hh^T]$ positive definite and $D=\mathbb E[hu^T]$, expand:

$$\mathbb E\|u-B^Th\|^2=\mathbb E\|u\|^2-2\operatorname{tr}(B^TD)+\operatorname{tr}(B^TCB).$$

Set the matrix gradient $-2D+2CB=0$, hence $B_*=C^{-1}D$. Completing the square gives

$$V(G-B^Th)=V(G)-\operatorname{tr}(D^TC^{-1}D)+\operatorname{tr}((B-B_*)^TC(B-B_*)).$$

The oracle subtracts a nonnegative term, so it cannot increase variance relative to one raw sample. In the Gaussian quadratic example it eliminates all noise exactly.

**Theorem 3 (finite-budget criterion).** Conditional on the pilot, production observations are IID, with constant conditional mean. Thus by total covariance,

$$V(\widehat g_{CV})=\frac{V(G)-A+E_B}{M},$$

where $A=\operatorname{tr}(D^TC^{-1}D)$ and $E_B=\mathbb E\operatorname{tr}((\widehat B-B_*)^TC(\widehat B-B_*))$. These formulas apply to any jointly corrected gradient vector with its corresponding control vector; the diagonal/local constraint used in the experiment may project less variance than an unrestricted vector-wide oracle. The criterion versus K independent pathwise draws is

$$\frac{V-A+E_B}{M}<\frac VK\quad\Longleftrightarrow\quad A-E_B>\frac PK V.$$

With half the budget spent on pilot draws, the fitted control must remove more than half the raw single-draw variance. Unbiasedness alone does not imply lower variance or faster convergence.

## 6. Worked Numerical Examples — 经典 ML/DL 数值例题

### Example 1: Gaussian latent reconstruction

Let $\mu=1.2$, $a=-0.4$, $\sigma=0.7$, and $\epsilon=0.5$. Then $\delta=1.6$, $z=1.55$, and $z-a=1.95$. The raw sample gradient is $(1.95,0.6825)^T$. The population gradient is $(1.6,0.49)^T$.

Compute $h=(0.5,-0.75/\sqrt2)^T$ and

$$B_*^T h=\begin{bmatrix}0.7(0.5)\\1.12(0.5)+0.49(-0.75)\end{bmatrix}=\begin{bmatrix}0.35\\0.1925\end{bmatrix}.$$

Subtracting leaves $(1.6,0.49)^T$ exactly. At K=16, the theoretical raw trace is $(0.49+1.2544+0.4802)/16=0.1390375$.

### Example 2: Antithetic pairs and sample budget

For the same Gaussian model, average gradients from $\epsilon=0.5$ and $-0.5$. The second raw gradient is $(1.25,-0.4375)^T$. Their average is $(1.6,0.1225)^T$. The odd noise cancels but the even noise does not. With eight independent antithetic pairs, theoretical covariance trace is $2\sigma^4/8=0.060025$. The adaptive estimator may improve upon this only if it captures enough remaining even variation.

### Example 3: One Bernoulli decoder neuron

Let $x=1$, $w=2$, $b=-0.2$, $\mu=0.4$, $\sigma=0.5$, $\epsilon=0.6$. Then $z=0.7$, decoder logit $s=wz+b=1.2$, and prediction $\operatorname{sigmoid}(s)=0.768525$. The reconstruction negative log likelihood is $\log(1+e^s)-xs\approx0.263282$.

$$\partial_z f=w(\operatorname{sigmoid}(s)-x)\approx-0.46295.$$

Hence $G_\mu=-0.46295$ and $G_\rho=-0.138885$. If an independent pilot produces a hypothetical matrix with $B_{1,\mu}=0.15$, $B_{2,\mu}=0.04$, $B_{1,\rho}=-0.08$, and $B_{2,\rho}=0.1$, then

$$h=(0.6,-0.64/\sqrt2)^T\approx(0.6,-0.45255)^T,$$

$$B^Th\approx(0.071898,-0.093255)^T.$$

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

[verify_torch.py](verify_torch.py) independently differentiates BCE-with-logits and exact KL in double precision. For the adaptive case, it explicitly constructs a detached surrogate correction whose gradients in the mean and log-scale outputs are the desired control subtraction. Decoder gradients are separately differentiated using all draws. It verifies all encoder and decoder parameter tensors for the four methods against the manual NumPy implementation (absolute tolerance 1e-10). The script also checks the scalar Gaussian gradients against the analytic expected objective. The actual maximum absolute parameter-gradient difference across all four methods was 2.78e-16 (float64); the scalar sample-gradient error was 2.22e-16. Actual measured errors are recorded in [results/torch_verification.json](results/torch_verification.json).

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

Adaptive vs independent 16-draw pathwise: $1-0.0124768/0.1377277\approx90.94\%$ reduction. The unadjusted score estimator has the highest variance here. This scalar case is deliberately favorable: a quadratic objective lies exactly in the chosen Hermite span.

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
