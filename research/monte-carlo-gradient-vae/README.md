# Comparative Variance Analysis of Monte Carlo Gradient Estimators with Applications to Variational Autoencoders

Research preparation project · Lecture 9 · December 2026

**Evidence status:** the Gaussian experiment and scalar ablation study have been executed; the MNIST experiment and PyTorch automatic-differentiation checks are pending runtime execution. No MNIST metrics are reported.

## Abstract

This study compares pathwise and score-function gradient estimators using a Gaussian random variable and a quadratic objective. Both estimators target the same population gradient. Exact Gaussian moments yield variances of 16 and 74.25 at the reference parameters, respectively, implying a theoretical reduction of 78.45% for the pathwise estimator relative to the unadjusted score estimator. A one-million-draw NumPy simulation estimates variances of 16.0155 and 75.0972. A constant score baseline reduces variance to 32 theoretically (32.4996 empirically), illustrating how control variates change the comparison. Parameter and sample-budget ablations supplement the main result. A second protocol specifies a variational autoencoder (VAE) on MNIST, including reconstruction and variational-inference metrics, latent-space visualization, and conditional gradient covariance diagnostics. The MNIST evaluation awaits execution.

**Keywords:** Monte Carlo, pathwise derivative, likelihood-ratio gradient, control variate, variational inference, gradient covariance, VAE.

## 1. Introduction

Optimization in probabilistic machine learning often requires differentiating an expectation whose distribution depends on trainable parameters. In variational inference, encoder parameters determine the distribution from which latent variables are sampled. Although an exact integral may be unavailable, unbiased stochastic gradients allow gradient-based optimization. Their sampling variance can differ substantially, which helps determine the number of Monte Carlo draws needed to reach a given precision.

**Research questions.** (RQ1) Can two unbiased estimators have substantially different variance on a controlled Gaussian objective? (RQ2) How does a deterministic control variate alter the score estimator? (RQ3) Does increasing the number of independent draws produce the predicted inverse-sample-size variance scaling? (RQ4, pending) At a common trained VAE checkpoint, what is the difference in encoder-output gradient covariance induced by latent sampling?

The contribution is a mathematical and computational reproducibility study, not a claim of a novel gradient estimator or a universal variance ordering.

## 2. Related Work

Kingma and Welling [1] use a differentiable transformation of continuous latent noise to optimize a variational lower bound. Mohamed et al. [2] provide a systematic treatment of Monte Carlo gradients, including score-function and pathwise estimators and their assumptions. Mnih and Gregor [3] investigate variance-reduction techniques for learning inference networks with score-based gradients. These works motivate the controlled comparison and the distinct VAE protocol below.

## 3. Mathematical Foundation

### 3.1 Objective and notation

Let $Z\sim\mathcal N(\mu,\sigma^2)$, with $\sigma>0$, $f(z)=z^2$, and $\epsilon\sim\mathcal N(0,1)$.

$$
J(\mu,\sigma)=\mathbb E[Z^2]=\int_{\mathbb R} z^2p(z;\mu,\sigma)\,dz.
$$

| Symbol | Definition |
|---|---|
| $Z,z$ | Gaussian random variable and its realized value |
| $\mu,\sigma$ | Gaussian mean and positive standard deviation |
| $\epsilon$ | Standard-normal base noise |
| $J$ | Population objective |
| $g$ | Single-draw gradient estimator with respect to $\mu$ |
| $s$ | Score $\partial_\mu\log p(Z;\mu,\sigma)$ |
| $b$ | Constant baseline independent of the evaluated draw |
| $K,N,R$ | Samples per estimate, main draw count, independent replicates |

The target derivative is exact:

$$
\begin{aligned}
Z&=\mu+\sigma\epsilon,\\
J&=\mathbb E[\mu^2+2\mu\sigma\epsilon+\sigma^2\epsilon^2]\\
 &=\mu^2+\sigma^2,\\
\partial_\mu J&=2\mu.
\end{aligned}
$$

### 3.2 Pathwise estimator

When the distribution can be expressed as a differentiable transformation of parameter-independent noise, differentiation through the expectation gives

$$
\begin{aligned}
\partial_\mu J
&=\partial_\mu\mathbb E_{\epsilon}[(\mu+\sigma\epsilon)^2]\\
&=\mathbb E_\epsilon[2(\mu+\sigma\epsilon)\,\partial_\mu(\mu+\sigma\epsilon)]\\
&=\mathbb E_\epsilon[2Z].
\end{aligned}
$$

Thus $g_P=2Z=2\mu+2\sigma\epsilon$. The mean is $2\mu$ and the variance is

$$
\begin{aligned}
\operatorname{Var}(g_P)&=\mathbb E[(g_P-2\mu)^2]\\
&=4\sigma^2\mathbb E[\epsilon^2]=4\sigma^2.
\end{aligned}
$$

### 3.3 Score-function estimator

For fixed support and justified differentiation under the integral,

$$
\begin{aligned}
\partial_\mu J
&=\int f(z)\partial_\mu p(z;\mu,\sigma)\,dz\\
&=\int f(z)p(z;\mu,\sigma)\partial_\mu\log p(z;\mu,\sigma)\,dz\\
&=\mathbb E_p[f(Z)s(Z)].
\end{aligned}
$$

Here the integrand $f$ has no explicit mean parameter. With a parameter-dependent integrand an additional direct derivative term would be necessary.

$$
\begin{aligned}
\log p(z;\mu,\sigma)&=-\log(\sqrt{2\pi}\sigma)-\frac{(z-\mu)^2}{2\sigma^2},\\
s(z)&=\frac{z-\mu}{\sigma^2}=\frac{\epsilon}{\sigma},\\
g_S&=Z^2s(Z)=\frac{\mu^2}{\sigma}\epsilon+2\mu\epsilon^2+\sigma\epsilon^3.
\end{aligned}
$$

This makes unbiasedness explicit: $\mathbb E[g_S]=0+2\mu+0=2\mu$.

### 3.4 Exact score variance

Odd standard-normal moments vanish by symmetry. Integration by parts with the standard normal density gives $\mathbb E[\epsilon^{2k}]=(2k-1)\mathbb E[\epsilon^{2k-2}]$, so the second, fourth and sixth moments are 1, 3 and 15.

$$
\begin{aligned}
g_S^2&=\frac{\mu^4}{\sigma^2}\epsilon^2
+\frac{4\mu^3}{\sigma}\epsilon^3+6\mu^2\epsilon^4
+4\mu\sigma\epsilon^5+\sigma^2\epsilon^6,\\
\mathbb E[g_S^2]&=\frac{\mu^4}{\sigma^2}+18\mu^2+15\sigma^2,\\
\operatorname{Var}(g_S)&=\mathbb E[g_S^2]-(2\mu)^2\\
&=\boxed{\frac{\mu^4}{\sigma^2}+14\mu^2+15\sigma^2}.
\end{aligned}
$$

The variance difference is $\mu^4/\sigma^2+14\mu^2+11\sigma^2>0$ for every $\sigma>0$ **for this quadratic objective**, not for all gradient-estimation problems.

### 3.5 Control variate and optimal constant baseline

Because $\mathbb E[s]=0$, $g_B=(Z^2-b)s$ remains unbiased when $b$ is constant relative to the draw. Its mean does not depend on $b$, so minimizing its variance is equivalent to minimizing its second moment.

$$
\begin{aligned}
V(b)&=\mathbb E[(Z^2-b)^2s^2]-(2\mu)^2,\\
V'(b)&=-2\mathbb E[Z^2s^2]+2b\mathbb E[s^2],\\
V''(b)&=2\mathbb E[s^2]=2/\sigma^2>0,\\
b^*&=\frac{\mathbb E[Z^2s^2]}{\mathbb E[s^2]}=\mu^2+3\sigma^2.
\end{aligned}
$$

Substitution yields

$$
\operatorname{Var}(g_B)=\operatorname{Var}(g_S)-\frac{(b^*)^2}{\sigma^2}=8\mu^2+6\sigma^2.
$$

This is the optimum only within the class of scalar constant score baselines. Even this adjusted variance exceeds $4\sigma^2$ in the quadratic case.

### 3.6 Worked numerical example and sample averaging

At $\mu=1,\sigma=2$, choose the single noise realization $\epsilon=0.5$. Then $z=2$, $s=0.25$, and $b^*=13$.

- Pathwise: $g_P=2(2)=4$.
- Raw score: $g_S=2^2(0.25)=1$.
- Baseline-adjusted score: $g_B=(4-13)(0.25)=-2.25$.

Individual values differ, but all three estimators have population mean 2. Exact variances are $16$, $1/4+14+60=74.25$, and $8+24=32$. Hence

$$
100\left(1-\frac{16}{74.25}\right)=78.45118\ldots\%.
$$

For $K$ independent draws, $\hat g_K=K^{-1}\sum_{i=1}^K g_i$. Independence makes all cross-covariances zero, giving $\operatorname{Var}(\hat g_K)=\operatorname{Var}(g)/K$. For unbiased estimates the mean-squared error equals that variance.

### 3.7 VAE objective and gradients

For data $x\in\{0,1\}^{784}$, approximate posterior $q_\phi(z|x)=\mathcal N(\mu_\phi(x),\operatorname{diag}(e^\ell))$, log-variance $\ell$, prior $p(z)=\mathcal N(0,I)$ and Bernoulli decoder $p_\theta(x|z)$, Jensen's inequality applied to the marginal likelihood yields

$$
\begin{aligned}
\log p_\theta(x)&=\log\mathbb E_{q_\phi}\left[\frac{p_\theta(x,z)}{q_\phi(z|x)}\right]\\
&\ge \mathbb E_{q_\phi}[\log p_\theta(x|z)]-D_{KL}(q_\phi\|p)=\mathrm{ELBO}.
\end{aligned}
$$

With reconstruction negative log-likelihood $r(z,x)=-\log p_\theta(x|z)$ and $d$ latent dimensions, minimize negative ELBO:

$$
L=\mathbb E_q[r]+\frac12\sum_{j=1}^d(\mu_j^2+e^{\ell_j}-1-\ell_j).
$$

The analytic KL gradients are $\partial_{\mu_j}KL=\mu_j$ and $\partial_{\ell_j}KL=(e^{\ell_j}-1)/2$. With $z_j=\mu_j+e^{\ell_j/2}\epsilon_j$, the chain rule gives the one-draw pathwise estimates

$$
\begin{aligned}
g_{P,\mu_j}&=\partial_{z_j}r+\mu_j,\\
g_{P,\ell_j}&=\partial_{z_j}r\;(e^{\ell_j/2}\epsilon_j/2)+(e^{\ell_j}-1)/2.
\end{aligned}
$$

Holding the sampled latent point fixed in the log density gives score estimates

$$
\begin{aligned}
g_{S,\mu_j}&=r\,\epsilon_j e^{-\ell_j/2}+\mu_j,\\
g_{S,\ell_j}&=\frac{r}{2}(\epsilon_j^2-1)+\frac12(e^{\ell_j}-1).
\end{aligned}
$$

The KL terms are deterministic at fixed encoder output; only the reconstruction gradients vary with latent noise. In PyTorch the score surrogate is $r_{\mathrm{detach}}\log q_\phi(z_{\mathrm{detach}}|x)+KL$. It is **not** an estimate of negative ELBO itself.

### 3.8 Gradient covariance

Fix network weights and a batch of $B$ examples. Flatten the gradients of the batch-mean loss with respect to the $B\times d$ mean and log-variance tensors into $g^{(r)}\in\mathbb R^{2Bd}$ for each independently sampled latent batch. Estimate

$$
\widehat C=\frac{1}{R-1}\sum_{r=1}^R(g^{(r)}-\bar g)(g^{(r)}-\bar g)^T,
\qquad
\operatorname{tr}(\widehat C)=\sum_j\widehat{\operatorname{Var}}(g_j).
$$

Use the trace instead of allocating the full covariance matrix. It measures total conditional gradient noise in this chosen coordinate system; it is not a parameter posterior covariance.

## 4. Methodology

**Experiment 1 (executed).** Draw shared Gaussian noise, evaluate the three estimators independently on each draw, and compare sample means and unbiased variances ($N-1$ denominator) to the analytic results. The same draws reduce nuisance variation when comparing methods; the estimates across methods are paired, not independent.

**Experiment 2 (pending).** Train a two-dimensional VAE with the pathwise estimator and analytic KL; freeze its weights; compare pathwise and raw score gradients at the same held-out batch with paired noise. This design isolates estimator noise at a shared checkpoint, not differences between separately trained models. Compute held-out reconstruction NLL, KL, negative ELBO, covariance trace and score/pathwise trace ratio; visualize reconstructions and posterior means by digit label.

### Formula-to-code mapping

| Mathematics | NumPy/PyTorch |
|---|---|
| $z=\mu+\sigma\epsilon$ | `z = mu + sigma * eps` |
| $g_P=2z$ | `2*z` |
| $g_S=z^2\epsilon/\sigma$ | `z**2 * s` |
| $g_B=(z^2-b^*)s$ | `(z**2-baseline)*s` |
| Sample variance | `np.var(g, ddof=1)` |
| Gaussian KL | `0.5*(mu.square()+logvar.exp()-1-logvar).sum(-1)` |
| Covariance trace | `grads.var(dim=0, unbiased=True).sum()` |

Optional automatic-differentiation verification checks both scalar estimators on the same PyTorch draws against their analytic sample expressions. It requires PyTorch and has not been executed in this environment.

## 5. Experimental Setup

| Setting | Gaussian experiment | VAE protocol (pending) |
|---|---|---|
| Data | Standard normal PRNG draws | MNIST train 60,000; test 10,000; deterministic threshold 0.5 |
| Configuration | $\mu=1,\sigma=2$ | Encoder 784→256→mean/logvar; decoder 2→256→784, ReLU |
| Main sample/steps | 1,000,000 draws | 10 epochs, batch 128, one latent sample per training item |
| Optimizer | None | Adam, learning rate 0.001 |
| Seed | 42 | 42, 43, 44 recommended independent runs |
| Evaluation | Sample mean, variance, SEM | 10 latent samples per test item; fixed 32 test examples × 200 independent gradient draws |
| Units | Gradient units; variance in squared gradient units | Loss in nats/image; covariance trace in squared gradient units |

Executed environment: Python 3.12.16, NumPy 2.3.5, Matplotlib 3.10.8. PyTorch and torchvision were unavailable. The VAE CLI downloads MNIST only when run (or accepts a cached dataset). No test-set hyperparameter selection is intended. Exact reproducibility across hardware and library versions is not guaranteed.

## 6. Results

### 6.1 Executed Gaussian simulation

| Estimator | Sample mean | Theoretical variance | Empirical variance | SEM |
|---|---:|---:|---:|---:|
| Pathwise | 2.000390 | 16.0000 | 16.015464 | 0.004002 |
| Raw score | 2.000423 | 74.2500 | 75.097165 | 0.008666 |
| Score + optimal constant baseline | 1.999789 | 32.0000 | 32.499649 | 0.005701 |

![Analytic and empirical single-draw variance](results/variance_comparison.png)

All three Monte Carlo means are close to the exact value 2. The analytic reduction is 78.45%; the empirical reduction relative to raw score is approximately 78.67%. The raw score variance is more sensitive to extreme draws because it contains a cubic noise term. The three numerical unit tests passed (formula identities, seeded simulation, and invalid input checks).

Raw files: [JSON](results/gaussian.json), [CSV](results/gaussian.csv).

### 6.2 MNIST evaluation — not executed

| Metric | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| Test negative ELBO | Pending | Pending | Pending |
| Reconstruction NLL | Pending | Pending | Pending |
| KL divergence | Pending | Pending | Pending |
| Pathwise covariance trace | Pending | Pending | Pending |
| Raw score covariance trace | Pending | Pending | Pending |
| Score/pathwise covariance ratio | Pending | Pending | Pending |
| Reconstruction / latent visualization | Pending | Pending | Pending |

The VAE script passed Python syntax compilation only. No training curve, image or MNIST metric is presently evidence.

## 7. Ablation Study

### 7.1 Remove the baseline (executed)

Holding the distribution, target derivative, noise and budget fixed isolates the effect of the score baseline: the theoretical score variance falls from 74.25 to 32 (56.90% reduction); the empirical variance falls from 75.0972 to 32.4996. The pathwise estimator retains a lower variance, even compared with the optimally baseline-adjusted score.

### 7.2 Monte Carlo budget (executed)

Use 5,000 independent replicates per budget with seed 43; each replicate averages $K$ independent draws. Markers are measured replicate variances, lines are the exact $V/K$ prediction.

![Variance versus number of independent draws](results/sampling_budget.png)

| K | Pathwise empirical | Raw score empirical | Baseline score empirical |
|---:|---:|---:|---:|
| 1 | 15.7326 | 67.8263 | 28.6969 |
| 4 | 4.0000 | 18.6488 | 7.8774 |
| 16 | 0.9997 | 4.6772 | 2.0036 |
| 64 | 0.2523 | 1.2224 | 0.5148 |
| 256 | 0.0614 | 0.3006 | 0.1283 |

The expected inverse-budget relationship is visible. Equal sample count is not necessarily equal wall-clock compute; runtime benchmarking is a separate question. Data: [sampling_budget.csv](results/sampling_budget.csv).

### 7.3 Gaussian parameter sensitivity (executed)

Sweep $\mu\in\{0,0.5,1,2,4\}$ and $\sigma\in\{0.5,1,2\}$, with 200,000 draws per setting and seed 42. Raw score variance grows with the signal-to-scale ratio: $V_S/V_P=((\mu/\sigma)^4+14(\mu/\sigma)^2+15)/4$. The fifteen configurations and analytic/empirical values for all three methods are recorded in [parameter_sweep.csv](results/parameter_sweep.csv). The grid is illustrative and reuses a common seed, not independent experimental splits.

### 7.4 VAE ablations (planned, not run)

Repeat the fixed-checkpoint diagnostic across latent dimensions (2, 8, 16), checkpoints and held-out batches. Compare raw score to a baseline fitted on separate latent draws; do not estimate the baseline on the same draw without a bias correction. An additional future experiment should separately train using each estimator while matching initialization, optimizer budget and evaluation protocol. Report the across-seed mean and sample standard deviation. None of these VAE results are available yet.

## 8. Discussion

The analytical proof explains the observed variance ordering: pathwise gradients are affine in standard Gaussian noise; the likelihood-ratio expression has cubic terms and correspondingly higher moments. A deterministic score baseline is unbiased and improves the competitor substantially. For continuous differentiable models, this can help reduce the sample count needed for a gradient estimate, but estimator choice also depends on differentiability, sampling, and computational cost.

Limitations:

- Scalar Gaussian polynomial objectives are tractable and not representative of every neural-network loss or discrete distribution.
- A score baseline can use more sophisticated control variates; the scalar optimum here is not universal.
- Seeded Monte Carlo estimates are subject to finite-sample error, and SEM describes uncertainty in the estimated mean, not in the variance estimate.
- VAE covariance is measured in local encoder-output coordinates rather than all encoder weights. It is conditional on a fixed network, set of examples, estimator and coordinate system; cross-example and minibatch noise are not captured by this protocol.
- A 2D latent plot cannot establish posterior calibration; the diagonal Gaussian posterior, deterministic binarization and factorized decoder constrain the generative model.
- The pending VAE experiment does not establish superior training, uncertainty calibration or generalization.

**Research extension.** For Transformer uncertainty research, use a continuous variational distribution over a small adapter or latent representation and compare gradient covariance, runtime, and calibration (Brier score, ECE) under matched conditions. Keep optimization-gradient noise separate from epistemic posterior uncertainty and predictive uncertainty. That would be a follow-up study rather than a result of this project.

## 9. Conclusion

For the specified Gaussian quadratic objective, both estimators are unbiased. The pathwise estimator has 78.45% lower theoretical variance than raw score and approximately 78.67% lower empirical variance in the executed simulation. An optimal constant score baseline and sample averaging materially reduce variance. The VAE protocol establishes an experiment design for testing these ideas at a common MNIST checkpoint, but its outcomes remain pending.

## 10. References

1. Kingma, D. P., & Welling, M. (2014). Auto-Encoding Variational Bayes. *ICLR*. [arXiv:1312.6114](https://arxiv.org/abs/1312.6114).
2. Mohamed, S., Rosca, M., Figurnov, M., & Mnih, A. (2020). Monte Carlo Gradient Estimation in Machine Learning. *Journal of Machine Learning Research*, 21(132), 1–62. [Article](https://jmlr.org/papers/v21/19-346.html).
3. Mnih, A., & Gregor, K. (2014). Neural Variational Inference and Learning in Belief Networks. *ICML*, PMLR 32. [arXiv:1402.0030](https://arxiv.org/abs/1402.0030).

---

## Reproduction

From this directory, create a virtual environment and run:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_experiment.py
python -m unittest -v test_gradient_variance
```

For PyTorch and MNIST, install compatible packages appropriate to your CPU/GPU (see [PyTorch installation](https://pytorch.org/get-started/locally/)):

```bash
python -m pip install torch torchvision
python gradient_variance.py --verify-torch
python mnist_vae.py --epochs 10 --seed 42 --output vae_seed42
python mnist_vae.py --epochs 10 --seed 43 --output vae_seed43
python mnist_vae.py --epochs 10 --seed 44 --output vae_seed44
```

Use `--data PATH --no-download` if the dataset is already installed. Each successful VAE run writes `results.json`, a model state dictionary, reconstruction plots, latent-space plot (for dimension 2) and training plot. These are ignored locally and should be reviewed before publishing selected results.

[中文研究说明](README_zh.md)
