# Research 2 — Uncertainty-Aware Neural ODEs with Bayesian Parameter Inference

## 基于贝叶斯参数推断的不确定性感知 Neural ODE

**Research training manuscript | Reproducible numerical study | 23 December 2026**

**Scope:** A six-parameter, physics-structured Neural ODE with a fixed tanh feature layer and Bayesian output weights. This is a controlled synthetic study, not a peer-reviewed publication, and does not claim the first application of Laplace approximation to Neural ODEs.

### Reproduce the study

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

[Experiment implementation](experiment.py) · [Unit tests](test_experiment.py) · [Raw metrics](results/metrics.csv) · [Summary](results/summary.csv) · [Numerical diagnostics](results/diagnostics.csv) · [Environment and configuration](results/environment.json) · [Executed test log](results/tests.txt)

## 1. Abstract / 研究摘要

Continuous-time models learned from noisy, short trajectories can have poorly identified parameters even when their in-window prediction error is small. This study investigates whether local posterior covariance, propagated through Neural ODE sensitivities, improves uncertainty estimates on new initial conditions and longer horizons. We derive maximum a posteriori (MAP) estimation, state-sensitivity equations, exact and generalized Gauss–Newton (GGN) Hessians, Gaussian Laplace posterior approximations, and linearized and Monte Carlo predictive distributions. A matched-model nonlinear oscillator provides a controlled benchmark over 20 independent noise realizations. Five methods are compared across four held-out regions, totaling 400 seed–method–region evaluations. On distant initial states at future times, MAP with measurement noise achieved 57.1% observed marginal coverage (nominal 95%), while full GGN linearized inference achieved 99.2% and reduced mean marginal negative log-likelihood from 1.399 to −0.277. The diagonal-precision approximation achieved 65.5% coverage. Full covariance was useful but conservative in this setting; Monte Carlo propagation increased future RMSE and interval width relative to linearized inference. These are exploratory, matched-model results rather than evidence of universal calibration.

**中文摘要：** 本研究将 MAP、Laplace 后验参数协方差、Neural ODE 灵敏度方程及 Monte Carlo 预测结合，分析有限时间观测下的参数不确定性如何传播到连续时间状态。20 个随机种子和四个测试区域的实验表明，完整协方差显著改善远初始状态、长时间预测的覆盖率，但部分区间偏宽。对角精度近似无法充分保留参数相关性。研究不把合成数据的结果推广为真实系统的普遍结论。

**Keywords:** Neural ODE; Bayesian inverse problem; Laplace approximation; posterior covariance; sensitivity equation; calibration; GGN.

## 2. Introduction / 研究背景与问题

A Neural ODE represents a continuous transformation by solving an initial-value problem. The learned parameters determine an entire trajectory, not just a single output. When trajectories are observed only on a short horizon, several different vector fields can explain nearly identical training observations. A deterministic predictor cannot communicate that ambiguity merely by reporting measurement noise.

Three questions motivate this study:

1. **RQ1:** Does full covariance improve pointwise predictive calibration on held-out initial states and future time windows compared with MAP and diagonal precision?
2. **RQ2:** How different are exact-Hessian and GGN covariance estimates, and how does parameter correlation affect sensitivity-projected state uncertainty?
3. **RQ3:** Does nonlinear posterior sampling improve predictive scores enough to justify its additional trajectory evaluations relative to first-order propagation?

Pre-experiment hypotheses: full covariance will improve extrapolation calibration when the direction of prediction sensitivity differs from the directions constrained by training; GGN will be adequate where residual curvature is small; nonlinear propagation may differ on long horizons. These hypotheses are evaluated descriptively, not declared statistically confirmed.

**中文：** 重点研究训练时间区间以外的预测不确定性、参数相关性、二阶曲率近似，以及 Monte Carlo 与一阶传播的准确性和计算成本。将预测均值误差与不确定性质量分别评估。

## 3. Related Work / 相关论文与研究方法

| Work | Relevant contribution | Relationship to this study |
|---|---|---|
| Chen et al. (2018) [1] | Continuous-depth neural networks and differentiable ODE solving | Provides the Neural ODE formulation. Here we use a fixed-step RK4 solver and forward sensitivities rather than a continuous adjoint. |
| Daxberger et al. (2021) [2] | Practical Laplace approximations for deep neural models | Motivates Gaussian curvature-based inference and alternative precision structures. |
| Ott, Tiemann and Hennig (2023) [3] | Laplace uncertainty quantification for structured Neural ODEs | Direct precedent. The present work isolates full/diagonal precision, exact/GGN curvature and nonlinear/linear propagation on a small reproducible oscillator. |
| Matsuda and Miyatake (2021 preprint version) [4] | Numerical discretization uncertainty in ODE parameter estimation | Motivates a solver-step audit. We do not fit a probabilistic solver-error model. |

This project is an independent research-training benchmark of existing principles. It makes no priority claim. The benchmark is deliberately smaller than the related literature so every derivative and covariance can be inspected directly.

**中文：** Neural ODE 与 Laplace 的结合已经有文献基础，本研究价值在于可解释、可复现的受控对照实验，而非声称提出全新的贝叶斯方法。

## 4. Mathematical Foundation / 完整数学推导

### 4.1 Model, dimensions and symbols

Let a continuous hidden state be a position–velocity pair:

$$
z(t)=\begin{bmatrix}x(t)\\v(t)\end{bmatrix}\in\mathbb R^2,
\qquad
\frac{dz(t)}{dt}=f_\theta(z(t)),\qquad z(0)=z_0.
$$

The structured Neural ODE has a fixed nonlinear feature layer and trainable output weights:

$$
\phi(z)=\begin{bmatrix}x&v&\tanh(x)&\tanh(v)&\tanh(2x+v)&\tanh(x-2v)\end{bmatrix}^{T},
\qquad
f_\theta(z)=\begin{bmatrix}v\\\theta^T\phi(z)\end{bmatrix}.
$$

| Symbol | Dimension | Meaning / 含义 |
|---|---:|---|
| $z(t)$ | $2\times1$ | Continuous hidden state / 连续状态 |
| $\theta$ | $6\times1$ | Bayesian trainable parameters / 参数 |
| $\phi(z)$ | $6\times1$ | Fixed neural features / 神经特征 |
| $y_{ij}$ | $2\times1$ | Independent noisy observation for trajectory $i$ at time $t_j$ |
| $\sigma^2$ | scalar | Known measurement variance / 观测噪声方差 |
| $\lambda$ | scalar | Prior precision / 先验精度 |
| $S(t)$ | $2\times6$ | State sensitivity to parameters / 状态灵敏度矩阵 |
| $J$ | $m\times6$ | Stacked sensitivity Jacobian / 堆叠 Jacobian |
| $H,G,\Sigma$ | $6\times6$ | Hessian, GGN precision, posterior covariance |
| $\hat\theta$ | $6\times1$ | MAP parameter estimate |
| $m$ | scalar | Number of scalar observations, 240 in this benchmark |

The vector field is globally Lipschitz in the state for any fixed finite parameter vector: linear functions have constant derivatives and the derivative of tanh has magnitude at most one. Thus a unique solution exists on every finite time interval. The exact data-generating model has the same feature architecture, avoiding structural model mismatch in the pilot.

### 4.2 Gaussian likelihood and prior → MAP

For exact initial states and independent Gaussian measurement errors,

$$
y_{ij}=z_\theta(t_j;z_{0,i})+\varepsilon_{ij},
\qquad \varepsilon_{ij}\sim\mathcal N(0,\sigma^2 I_2).
$$

Stack all scalar observations into $y\in\mathbb R^m$ and model outputs into $g(\theta)\in\mathbb R^m$. Let $r(\theta)=g(\theta)-y$. The likelihood and isotropic prior are

$$
p(y\mid\theta)=(2\pi\sigma^2)^{-m/2}
\exp\left(-\frac{r(\theta)^Tr(\theta)}{2\sigma^2}\right),
$$

$$
p(\theta)=\left(\frac{\lambda}{2\pi}\right)^{p/2}
\exp\left(-\frac{\lambda}{2}\theta^T\theta\right),\quad p=6.
$$

Bayes' theorem gives

$$
p(\theta\mid y)=\frac{p(y\mid\theta)p(\theta)}{p(y)}.
$$

Taking minus the natural logarithm and retaining only parameter-dependent terms,

$$
\begin{aligned}
-\log p(\theta\mid y)
&=-\log p(y\mid\theta)-\log p(\theta)+\log p(y)\\
&=\frac{1}{2\sigma^2}\sum_{k=1}^{m}r_k(\theta)^2+
\frac{\lambda}{2}\sum_{a=1}^{p}\theta_a^2+C.
\end{aligned}
$$

Thus the objective and MAP estimate are

$$
\mathcal L(\theta)=\frac{1}{2\sigma^2}\|g(\theta)-y\|_2^2+
\frac{\lambda}{2}\|\theta\|_2^2,
\qquad
\hat\theta=\arg\min_\theta\mathcal L(\theta).
$$

At an interior stationary point, $\nabla\mathcal L(\hat\theta)=0$. Least squares uses the augmented residual vector $(r/\sigma,\sqrt\lambda\,\theta)$, whose squared Euclidean norm divided by two equals this objective exactly.

### 4.3 State sensitivity: chain rule in continuous time

Define $S_{ab}(t)=\partial z_a(t)/\partial\theta_b$. Differentiating the ODE with respect to the parameters and assuming smooth solutions so the derivatives commute,

$$
\begin{aligned}
\frac{dS_{ab}}{dt}
&=\frac{\partial}{\partial\theta_b}\frac{dz_a}{dt}\\
&=\frac{\partial f_{\theta,a}(z(t))}{\partial\theta_b}\\
&=\sum_{c=1}^{2}\frac{\partial f_{\theta,a}}{\partial z_c}
\frac{\partial z_c}{\partial\theta_b}
+\left.\frac{\partial f_{\theta,a}}{\partial\theta_b}\right|_{z\ \mathrm{fixed}}.
\end{aligned}
$$

In matrix form,

$$
\boxed{\frac{dS}{dt}=A(t)S(t)+B(t)},\quad
A(t)=\frac{\partial f_\theta}{\partial z},\quad
B(t)=\frac{\partial f_\theta}{\partial\theta},\quad S(0)=0.
$$

The initial sensitivity is zero because all initial states are supplied and independent of the unknown parameters.

For this specific network, write $u=\tanh(2x+v)$, $w=\tanh(x-2v)$ and use $d\tanh(a)/da=1-\tanh^2(a)$. The analytic derivatives used in code are

$$
A=\begin{bmatrix}0&1\\a_x&a_v\end{bmatrix},
\qquad B=\begin{bmatrix}0_{1\times6}\\\phi(z)^T\end{bmatrix},
$$

$$
\begin{aligned}
a_x &=\theta_1+\theta_3(1-\tanh^2 x)+2\theta_5(1-u^2)+\theta_6(1-w^2),\\
a_v &=\theta_2+\theta_4(1-\tanh^2 v)+\theta_5(1-u^2)-2\theta_6(1-w^2).
\end{aligned}
$$

For each observation time, stack $S(t_j)$ vertically over all trajectories to construct $J$. Integrating $(z,S)$ together with consistent RK4 stage operations differentiates the discrete RK4 trajectory by the chain rule, rather than mixing different numerical solvers.

### 4.4 Gradient, exact Hessian and GGN

Write $J_{ka}=\partial g_k/\partial\theta_a$. Differentiating the squared residual,

$$
\begin{aligned}
\frac{\partial\mathcal L}{\partial\theta_a}
&=\frac{1}{2\sigma^2}\sum_k 2r_k\frac{\partial r_k}{\partial\theta_a}
+\lambda\theta_a\\
&=\frac{1}{\sigma^2}\sum_k J_{ka}r_k+\lambda\theta_a.
\end{aligned}
$$

Therefore

$$
\boxed{\nabla\mathcal L=\sigma^{-2}J^Tr+\lambda\theta}.
$$

Differentiate again using the product rule:

$$
\begin{aligned}
H_{ab}
&=\frac{\partial}{\partial\theta_b}\frac{\partial\mathcal L}{\partial\theta_a}\\
&=\sigma^{-2}\sum_k\left(
\frac{\partial J_{ka}}{\partial\theta_b}r_k+J_{ka}J_{kb}
\right)+\lambda\delta_{ab}.
\end{aligned}
$$

Here $\delta_{ab}=1$ when $a=b$ and zero otherwise. The exact Hessian is

$$
\boxed{H=\sigma^{-2}J^TJ+\sigma^{-2}\sum_k r_k\nabla^2g_k+\lambda I_p}.
$$

Discarding the residual-dependent second term gives the generalized Gauss–Newton matrix

$$
G=\sigma^{-2}J^TJ+\lambda I_p.
$$

**Positive definiteness proof:** for any nonzero $q\in\mathbb R^p$,

$$
q^TGq=\sigma^{-2}(Jq)^T(Jq)+\lambda q^Tq
=\sigma^{-2}\|Jq\|_2^2+\lambda\|q\|_2^2>0
$$

as $\sigma^2>0$ and $\lambda>0$. Hence $G$ has strictly positive eigenvalues and an inverse. The true Hessian need not be positive definite away from a local minimum; the implemented central-difference Hessian is symmetrized and checked before inversion.

### 4.5 Second-order Taylor approximation → Laplace posterior

Set $d=\theta-\hat\theta$ and expand the total negative log posterior:

$$
\mathcal L(\hat\theta+d)=\mathcal L(\hat\theta)
+\nabla\mathcal L(\hat\theta)^Td
+\frac12d^THd+O(\|d\|_2^3).
$$

For a stationary point and bounded third derivatives locally, the linear term vanishes and the remainder is third order. Exponentiating the negative quadratic gives

$$
p(\theta\mid y)\approx C\exp\left(-\frac12d^THd\right).
$$

To obtain the normalizing constant, use the eigendecomposition $H=Q\Lambda Q^T$ with positive eigenvalues and substitute $u=\Lambda^{1/2}Q^Td$. The Jacobian of $d=Q\Lambda^{-1/2}u$ has absolute determinant $|H|^{-1/2}$. Consequently,

$$
\int_{\mathbb R^p}\exp(-d^THd/2)\,dd=(2\pi)^{p/2}|H|^{-1/2}.
$$

Matching the normalized multivariate Gaussian,

$$
\boxed{q(\theta)=\mathcal N(\hat\theta,\Sigma_H),\qquad \Sigma_H=H^{-1}}.
$$

For the GGN surrogate, $\Sigma_G=G^{-1}$. Replacing full precision by its diagonal gives

$$
\Sigma_D=\mathrm{diag}(G_{11}^{-1},\ldots,G_{pp}^{-1}).
$$

This is **not** the diagonal of $G^{-1}$: inversion and deletion of off-diagonal entries do not commute.

### 4.6 Hidden-state predictive covariance

For new initial state $z_0^*$, expand the ODE solution at the MAP:

$$
z_\theta(t;z_0^*)\approx z_{\hat\theta}(t;z_0^*)+S(t)(\theta-\hat\theta).
$$

Under the Gaussian parameter posterior, $\mathbb E[d]=0$ and $\mathbb E[dd^T]=\Sigma$. Thus

$$
\begin{aligned}
\mathbb E[z_\theta(t)]&\approx z_{\hat\theta}(t),\\
\mathrm{Cov}[z_\theta(t)]
&\approx \mathbb E[(S(t)d)(S(t)d)^T]\\
&=S(t)\mathbb E[dd^T]S(t)^T\\
&=\boxed{S(t)\Sigma S(t)^T}.
\end{aligned}
$$

For any direction $b$, $b^TS\Sigma S^Tb=(S^Tb)^T\Sigma(S^Tb)\geq0$, proving positive semidefiniteness. A covariance between distinct time points is $S(t)\Sigma S(s)^T$; trajectories are not independent pixel-wise or time-point-wise.

When predicting noisy measurements, the law of total covariance yields

$$
\boxed{V_y(t)=S(t)\Sigma S(t)^T+\sigma^2 I_2}.
$$

The first term is local parameter epistemic uncertainty; the second is aleatoric measurement uncertainty. For each scalar component $j$, a Gaussian 95% *pointwise* interval is

$$
\mu_j(t)\ \pm\ 1.95996\sqrt{[V_y(t)]_{jj}}.
$$

Replacing $V_y$ by $S\Sigma S^T$ gives the latent-state interval. Neither is a simultaneous trajectory confidence band.

### 4.7 Nonlinear Monte Carlo posterior prediction

For $\Sigma_G=LL^T$ (Cholesky factorization), draw $\xi^{(b)}\sim\mathcal N(0,I_p)$ and set

$$
\theta^{(b)}=\hat\theta+L\xi^{(b)},\quad
z^{(b)}(t)=z_{\theta^{(b)}}(t;z_0^*).
$$

The predictive moments are approximated by

$$
\bar z(t)=\frac1M\sum_{b=1}^M z^{(b)}(t),
\qquad
\widehat V_z(t)=\frac1{M-1}\sum_{b=1}^M
(z^{(b)}(t)-\bar z(t))(z^{(b)}(t)-\bar z(t))^T.
$$

The sample mean is unbiased for the mean under the *approximating* posterior; the sample covariance is unbiased for that posterior's covariance given finite second moments and independent draws. With $\eta_b=z^{(b)}-\mathbb E[z]$ and $\bar\eta=M^{-1}\sum_b\eta_b$,

$$
\begin{aligned}
\sum_b(z^{(b)}-\bar z)(z^{(b)}-\bar z)^T
&=\sum_b\eta_b\eta_b^T-M\bar\eta\bar\eta^T,\\
\mathbb E[\cdot]&=M V-M(V/M)=(M-1)V.
\end{aligned}
$$

The implemented evaluation uses marginal sample variances and Gaussian moment matching, not empirical quantiles or exact mixture NLL. Independence applies to parameter draws, not times within each draw.

### 4.8 Three worked numerical examples / 三个手算例题

**Example 1 — exact scalar ODE sensitivity.** Let $\dot z=\theta z$, $z(0)=2$, $\theta=-0.5$. At $t=1$,

$$
z(1)=2e^{-0.5}=1.21306,\qquad
S(1)=\frac{\partial}{\partial\theta}(2e^\theta)=1.21306.
$$

If posterior variance is $0.04$, the delta-method state variance is $1.21306^2\times0.04=0.05886$. With observation variance $0.01$, total predictive variance is $0.06886$. This illustrates how the ODE sensitivity scales parameter uncertainty.

**Example 2 — complete GGN inversion.** With $\sigma=1$, $\lambda=1$, and $J=\begin{bmatrix}1&2\\0&1\end{bmatrix}$,

$$
G=J^TJ+I=\begin{bmatrix}2&2\\2&6\end{bmatrix},\quad
|G|=12-4=8,
$$

$$
G^{-1}=\frac{1}{8}\begin{bmatrix}6&-2\\-2&2\end{bmatrix}
=\begin{bmatrix}0.75&-0.25\\-0.25&0.25\end{bmatrix}.
$$

Diagonal precision gives $\mathrm{diag}(0.5,1/6)$ instead. At $S=[1,-1]$, full variance is $0.75+0.25+0.50=1.50$, while diagonal precision gives $0.5+1/6=0.667$. At $S=[1,1]$, full variance is $0.50$ and diagonal gives $0.667$. Ignoring correlations can underestimate or overestimate uncertainty depending on prediction direction.

**Example 3 — epistemic versus total uncertainty.** Let $S=[2,1]$, $\Sigma=\begin{bmatrix}0.2&-0.1\\-0.1&0.3\end{bmatrix}$ and $\sigma=0.08$.

$$
\begin{aligned}
S\Sigma S^T
&=2^2(0.2)+2(2)(1)(-0.1)+(1)^2(0.3)\\
&=0.8-0.4+0.3=0.7,\\
V_y&=0.7+0.0064=0.7064.
\end{aligned}
$$

If $\mu=1.5$, the noisy 95% interval is approximately $1.5\pm1.647$, i.e. $[-0.147,3.147]$. Ignoring the covariance while retaining the same marginal variances yields latent variance $1.1$ instead. This last calculation isolates correlation only; the experimental diagonal-precision ablation also changes marginal parameter variances.

## 5. Methodology / 算法设计

### Numerical integration

For the augmented dynamics $u=(z,S)$ and its right-hand side $F$:

$$
\begin{aligned}
k_1&=F(u_n), &k_2&=F(u_n+h k_1/2),\\
k_3&=F(u_n+h k_2/2), &k_4&=F(u_n+h k_3),\\
u_{n+1}&=u_n+\frac{h}{6}(k_1+2k_2+2k_3+k_4).
\end{aligned}
$$

Train on trajectories integrated at $h=0.05$. Use SciPy trust-region least squares with analytic Jacobians of the augmented residual. Construct GGN and exact-curvature estimates at the same MAP; estimate Hessian columns by central differences of the analytic gradient with parameter perturbation $10^{-4}$, then symmetrize.

### Inference algorithm

1. Integrate the hidden state and its parameter sensitivities over training times.
2. Optimize the regularized likelihood to obtain $\hat\theta$.
3. Construct $G$, the finite-difference estimate of $H$, and their inverse precision matrices. Check positive eigenvalues and convergence.
4. Integrate the held-out initial states to the full test horizon.
5. Compare five predictive methods with the same MAP, noise model, data and held-out observations.
6. For nonlinear sampling, draw one weight vector per entire trajectory, preserving temporal dependence, and propagate 1,024 draws through RK4.
7. Aggregate pointwise coverage and score within each seed and region; summarize seed means and sample standard deviations.

### Methods and costs

| Method | Parameter posterior | State propagation |
|---|---|---|
| MAP | Point mass | One deterministic trajectory; observation noise only |
| Diagonal GGN linear | Inverse diagonal precision | First-order sensitivity |
| Full GGN linear | Inverse full GGN | First-order sensitivity |
| Full GGN MC | Same full GGN covariance | Nonlinear RK4 for each posterior draw |
| Full Hessian linear | Inverse numerical exact Hessian | First-order sensitivity |

For $m$ scalar observations and $p$ trainable parameters, assembling dense $G$ takes $O(mp^2)$ arithmetic, dense factorization $O(p^3)$ and storage $O(p^2)$. With $d_z$ state dimensions, storing $S$ per time point costs $O(d_zp)$. MC requires $M$ vector-field trajectory solves per initial state; batching improves parallelism but does not remove the arithmetic dependence on $M$. No wall-clock speed claim is made here.

## 6. Experimental Setup / 数据、超参数、随机种子

| Setting | Value |
|---|---|
| Data-generating model | Same structured nonlinear Neural ODE, truth weights $(-1.2,-0.45,-0.65,0.15,0.45,-0.3)^T$ |
| Train initial states | $(0.35,0),(0.75,0),(-0.55,0.2)$ |
| Held-out near initial states | $(0.55,-0.15),(-0.7,0.1)$ |
| Held-out far initial states | $(1.4,0),(-1.5,0.35)$ |
| Training observation times | 0.05 to 2.00, every 0.05 (40 per trajectory × 3 × 2 scalar components = 240 observations) |
| Evaluation times | 0.05 to 4.00, every 0.05; split into $(0,2]$ and $(2,4]$ |
| True trajectory numerical mesh | RK4, 0.01; subsampled at observation times |
| Training/inference mesh | RK4, 0.05 |
| Noise | Independent zero-mean Gaussian, standard deviation 0.08, known to model |
| Prior | $\mathcal N(0,I_6)$; precision $\lambda=1$ |
| Initialization | Zero weight vector |
| Optimizer | SciPy least_squares; ftol, xtol, gtol = $10^{-11}$; max 150 function evaluations |
| Posterior draws | 1,024 per seed, shared across test trajectories within method |
| Independent noise seeds | 0–19, NumPy default_rng |
| Unit tests | Six tests, run separately with deterministic data or seed 901 |
| Environment | CPU float64; exact package versions in environment.json |

Initial states are known exactly and not included as noisy observations. Near/far denotes relative initial-state magnitude; near is not a claim that every tested state lies inside the training support. Training and test noise are generated separately; all methods share test data. Each of four regions has 160 scalar held-out observations per seed. No hyperparameter selection on held-out data was performed.

For scalar mean $\mu_k$, latent variance $v_k$, true clean output $z_k^*$ and noisy measurement $y_k^*$, define

$$
\mathrm{RMSE}=\sqrt{n^{-1}\sum_k(\mu_k-z_k^*)^2},
$$

$$
\mathrm{NLL}=\frac1{2n}\sum_k\left[\log(2\pi(v_k+\sigma^2))+
\frac{(y_k^*-\mu_k)^2}{v_k+\sigma^2}\right].
$$

Observed coverage is the fraction satisfying $|y_k^*-\mu_k|\leq1.95996\sqrt{v_k+\sigma^2}$; latent coverage substitutes $z_k^*$ and $v_k$. Mean interval width averages twice the corresponding half-width. NLL is a marginal density score in natural log units; negative values are possible. RMSE and interval widths use the synthetic state's native units, pooled over position and velocity.

## 7. Results / 实际运行产生的实验结果

All 20 fits converged; all five methods ran in each seed and test region. The table reports the mean ± sample standard deviation of per-seed scores, not confidence intervals or independent point-level uncertainty.

| Method | Held-out region | RMSE | NLL | Observed coverage (%) | Latent coverage (%) | Observed width | Latent width |
|---|---|---:|---:|---:|---:|---:|---:|
| MAP | near in window | 0.009 ± 0.003 | -1.105 ± 0.057 | 95.3 ± 1.7 | 0.0 ± 0.0 | 0.314 ± 0.000 | 0.000 ± 0.000 |
| MAP | near future | 0.040 ± 0.022 | -0.937 ± 0.229 | 90.9 ± 5.3 | 0.0 ± 0.0 | 0.314 ± 0.000 | 0.000 ± 0.000 |
| MAP | far in window | 0.060 ± 0.025 | -0.778 ± 0.295 | 86.8 ± 7.0 | 0.0 ± 0.0 | 0.314 ± 0.000 | 0.000 ± 0.000 |
| MAP | far future | 0.163 ± 0.075 | 1.399 ± 2.359 | 57.1 ± 19.1 | 0.0 ± 0.0 | 0.314 ± 0.000 | 0.000 ± 0.000 |
| diagonal GGN linear | near in window | 0.009 ± 0.003 | -1.105 ± 0.056 | 95.7 ± 1.6 | 99.4 ± 1.9 | 0.318 ± 0.000 | 0.046 ± 0.000 |
| diagonal GGN linear | near future | 0.040 ± 0.022 | -0.966 ± 0.175 | 94.0 ± 4.4 | 90.6 ± 17.3 | 0.347 ± 0.003 | 0.144 ± 0.006 |
| diagonal GGN linear | far in window | 0.060 ± 0.025 | -0.808 ± 0.266 | 88.3 ± 6.0 | 35.0 ± 26.3 | 0.324 ± 0.001 | 0.073 ± 0.004 |
| diagonal GGN linear | far future | 0.163 ± 0.075 | 0.555 ± 1.458 | 65.5 ± 19.6 | 36.1 ± 25.8 | 0.371 ± 0.007 | 0.192 ± 0.012 |
| full GGN linear | near in window | 0.009 ± 0.003 | -1.105 ± 0.056 | 95.6 ± 1.6 | 98.8 ± 3.0 | 0.316 ± 0.000 | 0.036 ± 0.000 |
| full GGN linear | near future | 0.040 ± 0.022 | -0.973 ± 0.130 | 96.0 ± 2.9 | 99.5 ± 1.2 | 0.376 ± 0.012 | 0.196 ± 0.020 |
| full GGN linear | far in window | 0.060 ± 0.025 | -0.876 ± 0.142 | 96.7 ± 2.2 | 99.5 ± 2.1 | 0.427 ± 0.015 | 0.269 ± 0.020 |
| full GGN linear | far future | 0.163 ± 0.075 | -0.277 ± 0.235 | 99.2 ± 1.6 | 99.7 ± 1.4 | 0.872 ± 0.084 | 0.807 ± 0.090 |
| full GGN MC | near in window | 0.009 ± 0.003 | -1.105 ± 0.056 | 95.6 ± 1.6 | 98.9 ± 2.5 | 0.316 ± 0.000 | 0.036 ± 0.000 |
| full GGN MC | near future | 0.042 ± 0.024 | -0.962 ± 0.140 | 96.0 ± 3.0 | 99.5 ± 1.3 | 0.381 ± 0.014 | 0.204 ± 0.023 |
| full GGN MC | far in window | 0.063 ± 0.026 | -0.865 ± 0.149 | 96.7 ± 2.3 | 99.2 ± 3.6 | 0.432 ± 0.016 | 0.275 ± 0.021 |
| full GGN MC | far future | 0.175 ± 0.089 | -0.221 ± 0.259 | 99.2 ± 1.9 | 99.6 ± 1.7 | 0.933 ± 0.101 | 0.871 ± 0.108 |
| full Hessian linear | near in window | 0.009 ± 0.003 | -1.105 ± 0.056 | 95.6 ± 1.6 | 98.8 ± 3.0 | 0.316 ± 0.000 | 0.036 ± 0.000 |
| full Hessian linear | near future | 0.040 ± 0.022 | -0.973 ± 0.131 | 96.0 ± 2.9 | 99.5 ± 1.3 | 0.376 ± 0.012 | 0.195 ± 0.020 |
| full Hessian linear | far in window | 0.060 ± 0.025 | -0.876 ± 0.143 | 96.7 ± 2.2 | 99.4 ± 2.5 | 0.427 ± 0.015 | 0.268 ± 0.020 |
| full Hessian linear | far future | 0.163 ± 0.075 | -0.278 ± 0.236 | 99.2 ± 1.6 | 99.7 ± 1.4 | 0.870 ± 0.082 | 0.805 ± 0.089 |

![Held-out position and velocity trajectories, seed 0](results/trajectories.svg)

*Figure 1. Full-GGN linearized latent-state uncertainty. The vertical line at time 2 marks the end of the training observation window. Both depicted trajectories are held-out initial conditions.*

![Observed coverage and Gaussian marginal NLL by method and region](results/calibration.svg)

*Figure 2. Coverage and NLL averaged across 20 seeds. The dashed line is nominal 95% pointwise observed coverage.*

### Numerical audit

| Quantity | Executed finding |
|---|---:|
| Completed evaluations | 400 / 400 |
| Unit tests passed | 6 / 6 |
| Maximum MAP gradient norm | $7.76\times10^{-5}$ |
| Minimum exact-Hessian eigenvalue across seeds | 1.8364 |
| Mean GGN condition number | 12,234 |
| Relative Frobenius difference between numerical exact Hessian and GGN (mean; max) | 0.249%; 0.605% |
| Maximum trajectory discrepancy after halving step size | $1.17\times10^{-6}$ |
| Relative sample-variance difference: 512 versus 1,024 nested draws (mean; max) | 4.94%; 12.86% |
| Mean Euclidean MAP parameter error against truth | 0.7354 |

The solver discrepancy is small relative to observation noise in this benchmark; this is an empirical step-halving check, not a rigorous error bound. The small gradient norm provides evidence of a numerically stationary fit, not a proof of global optimality. The large condition number and nontrivial parameter error despite low near-window RMSE illustrate weak identifiability. The nested-draw variance check is descriptive and does not establish Monte Carlo convergence at every point.

**中文结果：** 远初始状态与长时间预测最具挑战性，MAP 观测覆盖率 57.1%，完整 GGN 提高到 99.2%，NLL 从 1.399 改善至 −0.277；然而 99.2% 超过名义 95%，说明本实验中的后验区间偏保守，而非完美校准。

## 8. Ablation Study / 消融实验

The paired design holds the training data, MAP estimate and test cases fixed within seed. Only posterior precision or propagation changes. The following contrasts focus on the difficult far-future region.

| Contrast | Observed coverage | NLL | Observed interval width | Interpretation |
|---|---:|---:|---:|---|
| MAP → diagonal GGN linear | 57.1% → 65.5% | 1.399 → 0.555 | 0.314 → 0.371 | Adding independent parameter uncertainty helps but undercovers. |
| Diagonal → full GGN linear | 65.5% → 99.2% | 0.555 → −0.277 | 0.371 → 0.872 | Retaining full precision changes covariance structure and marginal variances. |
| Full GGN linear → full Hessian linear | 99.2% → 99.2% | −0.277 → −0.278 | 0.872 → 0.870 | Residual-dependent curvature has little practical effect here. |
| Full GGN linear → full GGN MC | 99.2% → 99.2% | −0.277 → −0.221 | 0.872 → 0.933 | Nonlinear propagation widens intervals and worsens Gaussian moment-matched NLL. |

The MAP, diagonal and full linearized methods have equal clean RMSE by construction because they share the same predictive mean. In the far-future region the nonlinear Monte Carlo mean has RMSE 0.175 versus 0.163 for the MAP mean; therefore the observed uncertainty gain should not be described as improved point prediction. Near-window methods are much closer: full GGN NLL −1.105 versus MAP −1.105 to three decimals.

**中文：** 消融研究表明完整精度矩阵对远初始状态及未来时间区间有明显影响；对角精度不具备同等校准能力。精确 Hessian 与 GGN 差异较小；本实验中非线性采样没有优于一阶传播的预测分数。由于使用 20 个种子且未进行推断性检验，不把这些描述性差异称为统计显著。

## 9. Discussion / 实验解释与局限性

### Interpretation

The training states occupy a limited range. Tanh features are approximately linear around zero, making some combinations of weights difficult to distinguish. The sensitivity directions at distant initial states differ; the full inverse precision retains directions poorly constrained by training. This explains why full covariance improves extrapolation coverage in this matched-model case. However, the full covariance also adds large posterior variance and exceeds 95% coverage. Coverage should be assessed jointly with sharpness and proper scores.

The exact-curvature estimate and GGN behave similarly because the residual term is small in the Frobenius audit. This does not establish that GGN can replace the Hessian in large, nonconvex Neural ODEs. MC integrates trajectories using the nonlinear vector field, but a Gaussian local posterior can assign mass to implausible parameter combinations, and moment matching loses asymmetry. More draws reduce sampling variance, not model or posterior approximation bias.

### Research limitations

1. **Matched-model synthetic data:** the true dynamics are in the same feature family; no external real-world or structurally misspecified benchmark has been executed.
2. **Small Bayesian parameter space:** only six output weights are learned; the hidden feature basis is fixed and known. No fully trained multilayer neural vector field, latent encoder, or Transformer experiment is claimed.
3. **Known measurement noise and initial conditions:** uncertainty in noise scale, initial state, latent observation model, and ODE solver is not inferred.
4. **Local Gaussian posterior:** multimodality, skewness and global posterior geometry are not assessed against HMC or another high-fidelity posterior reference. The finite-difference Hessian is an approximation, not an exact symbolic evaluation.
5. **Calibration interpretation:** intervals are marginal; temporal dependence forbids treating pointwise coverage as independent Bernoulli trials or a simultaneous trajectory band. The truth weights are fixed across seeds, not sampled from the prior; empirical coverage is conditional on that truth, not proof of Bayesian calibration.
6. **No hypothesis tests:** standard deviations quantify between-seed variation, not confidence intervals for causal claims or significance tests. Twenty seeds and one truth model limit external validity.
7. **Compute:** dense inverse precision is tractable here but scales poorly with parameter count; no GPU or wall-clock benchmarking, adaptive solver comparison, or PyTorch execution was performed.
8. **One prior/noise regime:** prior strength and noise are fixed. The next stage should pre-register a sensitivity sweep, more initial states, and misspecified/real data before claiming robustness.

**Future research:** Derive matrix-free state-sensitivity covariance products $S G^{-1}S^T$, compare Lanczos/low-rank posterior approximations against full covariance, and explore budget-aware nonlinear posterior prediction. Evaluate prior/noise sensitivity and coverage across independently generated systems, benchmark a fully trainable vector field and an irregularly sampled external dataset, then compare against HMC for a small model and variational inference for a larger one.

**中文：** 下一阶段适合将 Hessian–vector products、Krylov 低秩方法和预算感知 Monte Carlo 结合，在更大的 Neural ODE 中验证精度—计算成本的权衡；目前结果只支持小规模合成系统中的经验性论断。

## 10. Conclusion / 研究结论

This benchmark connects Bayesian parameter inference and continuous hidden-state dynamics through an explicit sensitivity equation. It demonstrates that full posterior covariance can improve marginal uncertainty quality where deterministic predictions are unreliable, while the same study exposes overcoverage and the limited benefit of nonlinear sampling under the selected model and prior. All reported numerical findings were computed by the accompanying code; results are not evidence of universal calibration or a new state-of-the-art method.

**中文结论：** 完整贝叶斯参数协方差与状态灵敏度构成了 Neural ODE 不确定性传播的数学基础；在本实验中，全协方差明显优于只含观测噪声的 MAP 与对角精度近似。但进一步提高科研可信度仍需要真实数据、先验敏感性、模型错设、精确后验对照和可扩展计算方法。

## 11. References / 学术参考文献

1. Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. (2018). *Neural Ordinary Differential Equations*. NeurIPS 2018. [arXiv:1806.07366](https://arxiv.org/abs/1806.07366).
2. Daxberger, E., Kristiadi, A., Immer, A., Eschenhagen, R., Bauer, M., & Hennig, P. (2021). *Laplace Redux — Effortless Bayesian Deep Learning*. NeurIPS 2021. [arXiv:2106.14806](https://arxiv.org/abs/2106.14806).
3. Ott, K., Tiemann, M., & Hennig, P. (2023). *Uncertainty and Structure in Neural Ordinary Differential Equations*. [arXiv:2305.13290](https://arxiv.org/abs/2305.13290).
4. Matsuda, T., & Miyatake, Y. (2021 preprint version). *Estimation of Ordinary Differential Equation Models with Discretization Error Quantification*. [arXiv:1907.10565](https://arxiv.org/abs/1907.10565).

---

Research training record: experimental data are synthetic; the manuscript and code are reproducible and suitable for critical review, not a substitute for independent authorship, further validation or peer review.
