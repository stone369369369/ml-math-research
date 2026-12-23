# Budget-Aware Adaptive Probability-Flow ODE Sampling for Diffusion Models

## 面向扩散模型的计算预算感知自适应概率流 ODE 采样

**Research 3 | Lecture 10: continuous-time models, numerical ODEs and diffusion | Reproducible research-training study**

**Status:** Executed synthetic benchmark and ablations; not a peer-reviewed publication. No image-generation or trained neural-score results are claimed.

## 1. Abstract

Probability-flow ordinary differential equations (ODEs) provide deterministic transport from a diffusion's terminal law to its data distribution. Their accuracy and efficiency depend on the score function, numerical time parameterization, integration algorithm and number of score evaluations (NFE). This study investigates a strictly budget-matched, uncertainty-informed Euler–Heun controller, comparing it with fixed Euler, Heun and fourth-order Runge–Kutta (RK4) methods. To isolate integration error, a two-dimensional eight-component Gaussian mixture is diffused by Gaussian noise, allowing the score to be computed exactly. To examine parameter-induced uncertainty, a five-member ensemble of Gaussian mixture means is drawn from a conjugate posterior based on scarce labeled observations. All low-budget solutions are paired with high-resolution RK4 reference trajectories initialized at the same terminal states.

Across five seeds, three budgets and seven methods, the experiment shows that logarithmic variance parameterization substantially reduces numerical errors relative to uniform steps in added variance. The proposed adaptive controller completes within its exact evaluation budget, but its endpoint and uncertainty errors exceed fixed log-time Heun and RK4 on this benchmark. Fixed log-time RK4 is the strongest tested numerical baseline; independent-sample distribution metrics are less sensitive to small integration errors than paired trajectory metrics. Exploratory ablations identify budget-forced terminal steps and sensitivity to the disagreement weight as potential weaknesses. The results motivate better horizon-aware error allocation, not a claim of superiority.

**中文摘要：** 本研究在可解析八模态高斯混合扩散模型上，比较 Euler、Heun、RK4 与严格受 NFE 预算约束的误差/不确定性感知自适应采样。通过五组随机种子、三种计算预算、精确分数函数与高分辨率参考轨迹，将离散化误差、采样分布质量和模型参数不确定性误差分开评估。实验表明，对数方差时间坐标对精度至关重要；所提出的自适应方法满足预算约束，但未超过固定步长 RK4，因而应把改进全局步长分配和不确定性信号作为后续科研方向。

**Keywords:** probability-flow ODE, score-based diffusion, embedded error estimate, numerical integration, Bayesian predictive uncertainty, function-evaluation budget.

## 2. Introduction

### Research questions

- RQ1: Can reparameterizing diffusion time reduce integration error at fixed score-evaluation cost?
- RQ2: Does a hard-budget local-error controller improve numerical accuracy over fixed-step integration?
- RQ3: Does ensemble drift disagreement help preserve conditional prediction uncertainty?
- RQ4: Do differences in trajectory error translate into differences in empirical sample quality?

The independent-sample distribution metric and pathwise reference error measure different quantities. Likewise, score-parameter uncertainty is not a numerical-error interval. The objective is a controlled comparison of these quantities, not the development of a new generally optimal diffusion solver.

### Hypotheses and evaluation criteria

H1: log-variance scheduling improves fixed-step Heun relative to uniform added-variance steps. H2: adaptation may reduce error at the same budget. H3: drift disagreement may identify regions where numerical error contaminates endpoint uncertainty. These are empirical hypotheses, not theoretical guarantees. Report all seed-method-budget combinations regardless of outcome.

**Research contribution:** (1) a derivation from the diffusion SDE to a reparameterized ODE; (2) a strict-NFE controller with an explicit termination rule; (3) a reproducible oracle/ensemble benchmark with independent distribution and paired trajectory measures; (4) negative-result and sensitivity analysis.

## 3. Related Work

Song et al. [1] present the SDE formulation of score-based generative modeling and derive a deterministic ODE with matching time marginals. DPM-Solver [2] uses the structure of diffusion ODEs to construct specialized high-order integration methods, rather than treating the dynamics as an arbitrary black-box ODE. Karras et al. [3] separate scheduling, numerical solvers and other diffusion design choices, demonstrating the importance of the sampling design. Dormand and Prince [4] develop embedded Runge–Kutta pairs that share stage evaluations for local error estimation. This study uses a simpler embedded Euler–Heun discrepancy for teaching and budget accounting; it does not implement or benchmark DPM-Solver or Dormand–Prince. The study's conditional uncertainty setting is a small conjugate Bayesian model, not a Bayesian neural network or a calibrated uncertainty estimator for real images.

## 4. Mathematical Foundation

### 4.1. Mathematical definitions and symbols

| Symbol | Meaning | 含义 |
|---|---|---|
| $X_t\in\mathbb R^d$ | Diffusion state | 扩散状态 |
| $p_t(x)$ | Time-marginal density | 时刻边缘概率密度 |
| $f(x,t)$, $g(t)$ | Forward drift, scalar diffusion amplitude | 漂移、扩散系数 |
| $W_t$ | Standard Brownian motion | 布朗运动 |
| $s_t(x)=\nabla_x\log p_t(x)$ | Score, gradient of log density | 分数函数 |
| $v$ | Added noise variance (VE time) | 增加的噪声方差 |
| $a(v)=\sigma_0^2+v$ | Component covariance scalar | 分量方差 |
| $u=\log a(v)$ | Log marginal component variance coordinate | 对数方差时间 |
| $M$, $K$, $N$ | Mixture modes, ensemble members, initial particles | 模态、模型、样本数 |
| $\mu_j$, $r_j$ | Component mean and responsibility | 均值、后验责任概率 |
| $h<0$ | Signed reverse integration step | 反向积分步长 |
| $B$, $m$, $R$ | Evaluation budget, steps remaining, interval remaining | 预算、剩余步数与距离 |
| $\delta$, $q$ | Euler–Heun discrepancy, drift disagreement | 数值误差指标、漂移分歧 |
| $\widehat U_i$ | Sample trace of covariance of endpoint $i$ across ensemble | 端点预测方差 |

### 4.2. Step-by-step derivation: forward SDE to probability-flow ODE

Consider the Itô SDE with state-independent scalar diffusion:

$$
dX_t=f(X_t,t)dt+g(t)dW_t.
$$

Assume the densities are positive, sufficiently differentiable, normalized, and decay appropriately at infinity. Its Fokker–Planck equation is

$$
\frac{\partial p_t}{\partial t}=-\nabla_x\cdot(f p_t)+\frac{g(t)^2}{2}\Delta_x p_t.
$$

Expand the Laplacian as a divergence:

$$
\Delta p_t=\nabla\cdot(\nabla p_t).
$$

By the chain rule,

$$
\nabla\log p_t=\frac{\nabla p_t}{p_t},\qquad \nabla p_t=p_t\nabla\log p_t.
$$

Substitute into the Fokker–Planck equation and collect both divergences:

$$
\begin{aligned}
\partial_t p_t
&=-\nabla\cdot(f p_t)+\nabla\cdot\left(\frac{g^2}{2}p_t\nabla\log p_t\right)\\
&=-\nabla\cdot\left[p_t\left(f-\frac{g^2}{2}\nabla\log p_t\right)\right].
\end{aligned}
$$

The deterministic continuity equation for a velocity field $b$ is $\partial_t p_t=-\nabla\cdot(b p_t)$. Comparing the two yields

$$
\boxed{\frac{dX_t}{dt}=b(X_t,t)=f(X_t,t)-\frac{g(t)^2}{2}s_t(X_t).}
$$

Under uniqueness of the continuity-equation solution and matching initial laws, the SDE and ODE have the same marginal densities. This is a marginal-law statement, not equality of stochastic sample paths. Sampling solves this ODE backward from the terminal distribution with the same signed-time vector field. For the variance-exploding (VE) process $dX_v=dW_v$, $v$ is noise variance, $f=0$, $g=1$, and hence $dX_v/dv=-s_v(X_v)/2$.

### 4.3. Deriving the exact Gaussian-mixture score

Define the target density with $M=8$, equal weights and isotropic covariance:

$$
p_0(x)=\frac{1}{M}\sum_{j=1}^M \mathcal N(x;\mu_j,\sigma_0^2 I_d).
$$

Under independent additive Gaussian noise $\sqrt v Z$, where $Z\sim\mathcal N(0,I_d)$,

$$
p_v(x)=\frac1M\sum_{j=1}^M \phi_j(x,v),\qquad
\phi_j(x,v)=\frac{\exp(-\|x-\mu_j\|^2/(2a))}{(2\pi a)^{d/2}}.
$$

For component $j$,

$$
\nabla_x\phi_j=\phi_j\nabla_x\log\phi_j=-\frac{x-\mu_j}{a}\phi_j.
$$

Thus

$$
\begin{aligned}
s_v(x)&=\frac{\nabla_x p_v(x)}{p_v(x)}\\
&=\frac{\sum_j-\phi_j(x-\mu_j)/a}{\sum_\ell\phi_\ell}\\
&=-\frac1a\sum_j r_j(x,v)(x-\mu_j)\\
&=\frac{\overline\mu(x,v)-x}{a},
\end{aligned}
$$

where $r_j=\phi_j/\sum_\ell\phi_\ell$ and $\overline\mu=\sum_j r_j\mu_j$. Since $\sum_j r_j=1$, the last equality follows. Code computes the responsibilities using max-subtracted logits to avoid exponential overflow/underflow.

### 4.4. Time transformation and intermediate calculations

Let $u=\log(\sigma_0^2+v)$, giving $v=e^u-\sigma_0^2$ and $dv/du=e^u=a$. By the chain rule,

$$
\begin{aligned}
\frac{dX}{du}
&=\frac{dX}{dv}\frac{dv}{du}\\
&=-\frac{a}{2}s_v(X)\\
&=\frac12\left(X-\overline\mu(X,v)\right).
\end{aligned}
$$

The explicit inverse-$a$ multiplier cancels; the responsibilities still depend on $a$ and may change sharply. This is not a proof of non-stiffness. In this experiment $\sigma_0=0.30$, $v_T=9$, so $u_T=\log(9.09)\approx2.207$, $u_0=\log(0.09)\approx-2.408$ and interval length is $\log(101)\approx4.615$. This compresses the high-variance region and resolves the low-variance region more densely in physical noise coordinates.

### 4.5. Embedded Euler–Heun estimator and proof

Let $F(x,u)=dx/du$ and $h$ be negative. Taylor expansion of the exact solution of a sufficiently smooth ODE along a trajectory gives

$$
x(u+h)=x+hF+\frac{h^2}{2}(F_u+J_FF)+O(|h|^3).
$$

The chain rule gives $dF/du=F_u+J_F(dx/du)=F_u+J_FF$. Euler predicts $x_E=x+hF$. Heun evaluates

$$
k_1=F(x,u),\quad k_2=F(x+hk_1,u+h),\quad x_H=x+\frac{h}{2}(k_1+k_2).
$$

Expand the second stage:

$$
k_2=F+hF_u+h J_F F+O(h^2).
$$

Substitute and collect terms:

$$
\begin{aligned}
x_H&=x+\frac h2[2F+h(F_u+J_FF)+O(h^2)]\\
&=x+hF+\frac{h^2}{2}(F_u+J_FF)+O(|h|^3).
\end{aligned}
$$

Consequently, Euler's one-step local truncation error is $O(h^2)$ and Heun's is $O(|h|^3)$. The embedded difference is

$$
x_H-x_E=\frac h2(k_2-k_1)=\frac{h^2}{2}(F_u+J_FF)+O(|h|^3).
$$

It estimates leading Euler error, **not** a calibrated estimate or an upper bound on Heun's global error. If locally $\delta(h)\approx C|h|^2$, the step proposal solving $\delta(h_{new})\approx\tau$ is

$$
|h_{new}|=|h|\sqrt{\tau/\delta(h)}.
$$

The implementation multiplies this by a safety coefficient 0.9, clips the growth ratio between 0.4 and 2, and applies hard-budget constraints. In the usual Lipschitz smooth setting, Heun has global error order two as the maximum step length tends to zero; a fixed finite budget does not enforce a target tolerance.

**Global error argument.** Suppose a one-step map is Lipschitz with factor $1+C|h_i|$ and local defect bounded by $D|h_i|^3$. If $e_i$ is endpoint error at step $i$, then $\|e_{i+1}\|\le(1+C|h_i|)\|e_i\|+D|h_i|^3$. With common initialization $e_0=0$, repeated substitution and $1+z\le e^z$ give

$$
\|e_n\|\le D e^{CL}\sum_i|h_i|^3\le DL e^{CL}h_{max}^2,
$$

where $L=\sum_i|h_i|$ is fixed. This is a conditional convergence bound, not a guarantee for the controller's particular grid or arbitrary learned scores.

### 4.6. Posterior model uncertainty

For each labeled Gaussian component with known covariance $\sigma_0^2 I$, put the independent prior $\mu_j\sim\mathcal N(0,\lambda^2 I)$, with $\lambda^2=25$. Given $n=3$ labeled observations $y_{j\ell}$,

$$
\log p(\mu_j\mid y) = C-\frac{\|\mu_j\|^2}{2\lambda^2}-\frac{1}{2\sigma_0^2}\sum_{\ell=1}^n\|y_{j\ell}-\mu_j\|^2.
$$

Expand the squares and collect quadratic and linear terms:

$$
\log p(\mu_j\mid y)=C'-\frac12(\lambda^{-2}+n\sigma_0^{-2})\|\mu_j\|^2+\sigma_0^{-2}\mu_j^T\sum_\ell y_{j\ell}.
$$

Completing the square gives posterior covariance $cI$ and mean $m_j$,

$$
c=(\lambda^{-2}+n\sigma_0^{-2})^{-1},\qquad m_j=c\sigma_0^{-2}\sum_\ell y_{j\ell}.
$$

For $n=3$, $\sigma_0^2=.09$, $\lambda^2=25$, $c=1/(.04+33.3333)\approx.029964$, posterior coordinate SD $\sqrt c\approx.1731$. Draw $K$ independent sets of means. Each set defines its own analytic score. Solve all models with a **common** initial particle $x_{T,i}$ (fixed), not independent diffusion noise. The finite-ensemble predictive mean and covariance trace are

$$
\widehat m_i=\frac1K\sum_{k=1}^K x_{0,i}^{(k)},\qquad
\widehat U_i=\frac1{K-1}\sum_{k=1}^K\|x_{0,i}^{(k)}-\widehat m_i\|_2^2.
$$

This is conditional model-induced endpoint uncertainty under the chosen coupling, holding terminal noise fixed; it is not total generative variance, and five members do not accurately characterize the full posterior. The common terminal law is the oracle's exact terminal law, not each sampled model's own law. The ensemble comparison therefore evaluates paired numerical uncertainty propagation, not generative calibration for each model.

### 4.7. Mathematical proof: variance perturbation

For fixed particle $i$, let $X\in\mathbb R^{K\times d}$ stack reference endpoint rows and $E$ the numerical endpoint errors. Define $P=I_K-\mathbf1\mathbf1^T/K$; it subtracts the ensemble mean, is symmetric, and is idempotent. Then $\widehat U(X)=\|PX\|_F^2/(K-1)$. Expand:

$$
\begin{aligned}
(K-1)[\widehat U(X+E)-\widehat U(X)]
&=\|PX+PE\|_F^2-\|PX\|_F^2\\
&=2\langle PX,PE\rangle_F+\|PE\|_F^2.
\end{aligned}
$$

By Cauchy–Schwarz and $\|PE\|_F\le\|E\|_F$,

$$
\boxed{|\widehat U(X+E)-\widehat U(X)|\le\frac{2\|PX\|_F\|E\|_F+\|E\|_F^2}{K-1}.}
$$

Thus small pathwise numerical errors help control finite-ensemble variance error. This upper bound does not say that large drift disagreement locates the most important integration errors, motivating an experimental ablation.

### 4.8. Worked numerical examples

**Example A: one-dimensional Gaussian probability-flow sampling.** Let $\mu=0$ and $F(x,u)=x/2$. At $x=2$, $h=-0.2$, the exact endpoint is $2e^{-0.1}\approx1.809675$. Euler: $k_1=1$, $x_E=2-0.2=1.8$. Heun: $k_2=1.8/2=.9$, $x_H=2-.1(1+.9)=1.81$. Euler error is $0.009675$; Heun error is $0.000325$; embedded discrepancy is $0.01$. Observe that the discrepancy is not the Heun error.

**Example B: mixture score for generative modeling.** Two equal 1-D modes at $-1,+1$, $a=1$, evaluated at $x=0.5$. Distances squared are $2.25$ and $0.25$. Responsibilities are $r_-=e^{-1.125}/(e^{-1.125}+e^{-0.125})\approx.26894$, $r_+\approx.73106$. The weighted mean is $-.26894+.73106=.46212$. Hence $s=(.46212-.5)/1=-.03788$, $F=(.5-.46212)/2=.01894$. A reverse step moves slightly toward the lower coordinate in this example.

**Example C: predictive uncertainty.** Three scalar endpoint predictions $[0.9,1.0,1.1]$ have mean $1$ and sample variance $(.01+0+.01)/2=.01$. If numerical errors change endpoints to $[0.95,1.0,1.05]$, variance is $(.0025+0+.0025)/2=.0025$. The error in variance is $-.0075$ despite each endpoint changing by at most $.05$. Accurate uncertainty requires preserving more than the ensemble mean.

## 5. Methodology

### 5.1. Budget-aware error and uncertainty controller

All methods use the same starting particles, score functions, and per-member score-evaluation budgets. A two-stage Heun step consumes exactly two score calls per member. Denote the remaining steps by $m=B/2-i$, distance to the terminal endpoint by $R=u-u_0$, and mean available step length $a_R=R/m$. For each current first-stage velocity $k_1^{(k,i)}$, aggregate ensemble disagreement

$$
q=\sqrt{\frac{1}{KNd}\sum_{k,i,j}(k_{1,j}^{(k,i)}-\bar k_{1,j}^{(i)})^2}.
$$

The proposal uses the previous accepted step and defect; the very first proposal is $a_R$. For the full method divide this proposal by $1+\gamma q$. In detail,

$$
\widetilde h=\begin{cases}a_R,&i=0,\\ |h_{i-1}|\,\mathrm{clip}(0.9\sqrt{\tau/\max(\delta_{i-1},10^{-14})},0.4,2),&i>0.\end{cases}
$$

$$
H=\frac{\widetilde h}{1+\gamma q},\quad
|h|=\mathrm{clip}\left(H,\frac{a_R}{2},\min\left(2a_R,R-\frac{(m-1)a_R}{2}\right)\right)
$$

when $m>1$; use $|h|=R$ when $m=1$. The signed step is $h=-|h|$. The uncertainty-only ablation sets $\widetilde h=a_R$ on every iteration; the error-only ablation sets $\gamma=0$. The embedded discrepancy is coordinate RMS of $x_H-x_E$ over the batch and ensemble. The rule is heuristic and uses absolute, scale-dependent quantities; it does not impose a strict error tolerance. All steps are accepted and the last step must close the interval.

**Budget feasibility proof.** For $R>0$ and $m>1$, the lower bound $R/(2m)>0$ and the upper bound is at least that lower bound and strictly less than $R$ because $(m-1)R/(2m)>0$. Hence every nonfinal step strictly reduces positive distance and leaves positive remaining distance. After $m-1$ such steps, the final step consumes all remaining distance. Exactly $B/2$ Heun steps cost exactly $B$ calls per model (or $KB$ across members); no rejection, extra pilot evaluations or hidden score calls are used. The proof does not bound final step size or local error.

**Pseudocode**

```text
x <- terminal particles repeated across members
u <- log(sigma0^2 + vT)
for i = 0, ..., B/2-1:
    k1 <- F(x,u)                        # one score call/member
    compute batch ensemble disagreement from k1
    choose h using previous defect and remaining budget
    x_e <- x + h*k1
    k2 <- F(x_e,u+h)                    # one score call/member
    x <- x + (h/2)*(k1+k2)
    defect <- RMS(x-x_e)
    u <- u+h
return x, endpoint uncertainty, actual NFE
```

### 5.2. Comparators and ablations

| Method | Time coordinate | Rule | NFE / step |
|---|---|---|---:|
| Euler-log | $u$ | Fixed Euler | 1 |
| Heun-var | $v$ | Fixed Heun | 2 |
| Heun-log | $u$ | Fixed Heun | 2 |
| RK4-log | $u$ | Fixed classical RK4 | 4 |
| Adaptive-error | $u$ | Previous discrepancy + budget | 2 |
| Adaptive-error+uncertainty | $u$ | Previous discrepancy + disagreement + budget | 2 |
| Adaptive-uncertainty | $u$ | Disagreement + budget | 2 |

Classical RK4 uses $k_1=F(x,u)$, $k_2=F(x+hk_1/2,u+h/2)$, $k_3=F(x+hk_2/2,u+h/2)$, $k_4=F(x+hk_3,u+h)$, and weighted increment $h(k_1+2k_2+2k_3+k_4)/6$. It has fourth-order global accuracy under standard smoothness assumptions.

### 5.3. NumPy implementation and independent verification

The implementation is in [experiment.py](experiment.py). Mapping math to arrays: `delta` is $x-\mu$, `logits` gives unnormalized log responsibilities, `p` gives $r_j$, `drift` is $F$, and `endpoint_trace_variance` evaluates $\widehat U_i$. Posterior draws are generated once per seed; all methods reuse them.

Six executed [unit tests](test_experiment.py) check:
1. Gaussian closed-form trajectory against RK4.
2. Analytic score against centered finite differences of log-density.
3. Log-time chain rule.
4. Budget, finite output and endpoint completion for every method and budget.
5. Invalid budget rejection.
6. Zero conditional uncertainty of identical members.

An optional [PyTorch verification](torch_verify.py) checks the score using automatic differentiation and a Hessian-vector product using centered differences. PyTorch was unavailable in the execution environment, so this optional verification is **not executed**. The NumPy/SciPy experiment and six tests were executed.

## 6. Experimental Setup

| Configuration | Value |
|---|---|
| Data distribution | 2-D ring of 8 equal-weight Gaussians, radius 2 |
| Component SD | 0.30 |
| Terminal added variance | 9 |
| Terminal initialization | Exact oracle mixture convolved with terminal noise |
| Particles per seed | 256, common across methods |
| Independent target samples | 256 per seed |
| Monte Carlo directions | 32 unit projections for sliced W2 |
| Random seeds | 11, 22, 33, 44, 55 |
| Budget per model | 16, 32, 64 score evaluations |
| Ensemble | 5 posterior draws, 3 labeled observations per component |
| Reference | 256 RK4 log-time steps (1,024 calls per member) |
| Controller defaults | $\tau=0.004$, $\gamma=3$, safety 0.9 |
| Runtime | CPU NumPy/SciPy, float64; single-thread BLAS request |

Reference trajectories are kept separate from candidate budgets. Reference refinement to 512 steps was performed on the first seed, yielding paired coordinate RMSE $2.316\times10^{-10}$ (oracle) and $1.204\times10^{-9}$ (ensemble). The reference is numerical, not exact for the mixture. The oracle starts from the exact terminal distribution; this eliminates terminal prior approximation error deliberately.

### Evaluation metrics

- Paired coordinate RMSE $=\sqrt{\sum_{k,i,j}(\hat x_{kij}-x^{ref}_{kij})^2/(KNd)}$.
- Sliced $W_2$: for each unit direction, sort the equal-sized generated and independent target samples after projection; take RMS differences over samples and projection directions. It is an empirical estimate with a finite-sample floor.
- Oracle covariance Frobenius error relative to $(2+.09)I_2$; nearest-mean mode total variation versus uniform weights.
- Conditional ensemble variance relative RMSE $=\sqrt{\sum_i(\widehat U_i-\widehat U_i^{ref})^2/N}/\sqrt{\sum_i(\widehat U_i^{ref})^2/N}$; also record absolute variance RMSE, mean endpoint RMSE and Spearman rank correlation of uncertainty.
- Costs: NFE per member, summed across members $KB$, and measured solver wall time. A batched call processes all $N$ particles for one model; a scalar-sample-equivalent cost is $KNB$. Timing is machine-dependent, includes controller work, excludes data/reference preparation, and is not an accelerator benchmark.

The experiment executes $5\times3\times7\times2=210$ primary method-setting-budget-seed evaluations and an additional 60 exploratory sensitivity evaluations. All per-seed results are retained rather than only best runs.

## 7. Results

**Actual executed results; mean ± sample standard deviation over five independent seeds.** Lower is better for all reported errors. All 210 rows are in [runs.csv](results/runs.csv), and all metrics including runtime and moment/mode errors are in [summary.csv](results/summary.csv).

### 7.1. Oracle paired trajectory error (coordinate RMSE)

| Method | 16 NFE | 32 NFE | 64 NFE |
|---|---:|---:|---:|
| Euler-log | 0.0491 ± 0.00077 | 0.0243 ± 0.00035 | 0.01209 ± 0.00016 |
| Heun-var | 1.144 ± 0.039 | 0.38 ± 0.014 | 0.1127 ± 0.0042 |
| Heun-log | 0.008465 ± 0.00019 | 0.001917 ± 4.1e-05 | 0.0004635 ± 9.8e-06 |
| RK4-log | 0.001834 ± 0.00014 | 0.0001673 ± 2.9e-05 | 1.263e-05 ± 2.4e-06 |
| Adaptive-error | 0.04343 ± 0.0012 | 0.01704 ± 0.00055 | 0.0007761 ± 2.3e-05 |
| Adaptive-error+uncertainty | 0.04343 ± 0.0012 | 0.01704 ± 0.00055 | 0.0007761 ± 2.3e-05 |
| Adaptive-uncertainty | 0.008465 ± 0.00019 | 0.001917 ± 4.1e-05 | 0.0004635 ± 9.8e-06 |

### 7.2. Ensemble conditional variance relative RMSE (dimensionless)

| Method | 16 NFE | 32 NFE | 64 NFE |
|---|---:|---:|---:|
| Euler-log | 0.1704 ± 0.035 | 0.09372 ± 0.023 | 0.04526 ± 0.005 |
| Heun-var | 15.83 ± 1.1 | 3.477 ± 0.23 | 0.7464 ± 0.089 |
| Heun-log | 0.03467 ± 0.0078 | 0.01178 ± 0.0039 | 0.003554 ± 0.0015 |
| RK4-log | 0.01725 ± 0.006 | 0.002715 ± 0.0014 | 0.0002432 ± 0.00015 |
| Adaptive-error | 0.1602 ± 0.02 | 0.09857 ± 0.013 | 0.007585 ± 0.0021 |
| Adaptive-error+uncertainty | 0.1637 ± 0.02 | 0.09978 ± 0.013 | 0.02309 ± 0.002 |
| Adaptive-uncertainty | 0.04569 ± 0.0098 | 0.01524 ± 0.0035 | 0.004549 ± 0.0011 |

### 7.3. Sampling quality and computation at 32 NFE per member

| Method | Oracle sliced W2 | Ensemble endpoint RMSE | Ensemble variance rank correlation | Oracle time (ms) | Ensemble time (ms) |
|---|---:|---:|---:|---:|---:|
| Euler-log | 0.16756 | 0.02912 | 0.988518 | 7.45 | 34.09 |
| Heun-var | 0.20256 | 0.38471 | 0.701002 | 7.41 | 31.28 |
| Heun-log | 0.16824 | 0.00230 | 0.999932 | 7.73 | 31.96 |
| RK4-log | 0.16817 | 0.00037 | 0.999990 | 7.15 | 31.63 |
| Adaptive-error | 0.16832 | 0.01922 | 0.994640 | 8.32 | 30.46 |
| Adaptive-error+uncertainty | 0.16832 | 0.01955 | 0.994575 | 7.74 | 31.19 |
| Adaptive-uncertainty | 0.16824 | 0.00273 | 0.999813 | 7.81 | 30.54 |

The fine-reference oracle sliced W2 against the same independent target clouds is **0.16816 ± 0.02874**. Each candidate costs 32 member calls (160 calls summed over five ensemble members); the reference cost is 1,024 per member and not included.

![Measured trade-offs across budgets](results/tradeoffs.png)

![Oracle sample clouds](results/samples.png)

Black crosses mark the known data component means. Sample scatter plots are illustrative (seed 11), not a separate statistical test.

### 7.4. Interpretation

At 32 NFE, oracle Heun-log RMSE is approximately 0.001917 versus 0.380039 for Heun-var (about 198 times lower). RK4-log obtains approximately 0.000167, considerably lower than both Heun-log and the adaptive controller (0.017044). In the oracle setting the full and error-only controllers coincide because there is only one score member and $q=0$. No "speedup" is inferred from matched NFE; the realized runtime also depends on implementation.

For the ensemble at 32 NFE, the relative variance RMSE of RK4-log is roughly 0.002715 (0.272%), compared with 0.011778 (1.178%) for Heun-log and 0.099779 (9.978%) for the full controller. These are relative RMSE values, **not** empirical confidence interval coverage. All methods' NFE rise with budget as intended. For most log-time methods, distribution-level sliced W2 remains close to the high-resolution reference's independent-sample value even when trajectory errors differ by orders of magnitude. This does not imply equally accurate trajectories or calibrated uncertainties. The covariance and mode diagnostics in the CSV supplement rather than replace paired errors.

## 8. Ablation Study

### 8.1. Time coordinate, numerical order, and controller components

- **Time reparameterization:** Heun-var versus Heun-log at equal NFE isolates the integration coordinate; the latter is substantially more accurate on this problem.
- **Numerical order:** Euler-log, Heun-log and RK4-log compare different stage/step allocations at equal NFE. Halving the log-time step length for a fixed method approximately exhibits the expected order in the oracle errors; finite-step convergence ratios do not constitute an asymptotic proof.
- **Remove uncertainty:** Adaptive-error versus Adaptive-error+uncertainty at 32 NFE gives relative variance RMSE 0.098572 versus 0.099779. At 64 NFE the error-only result is 0.007585 versus 0.023090; the disagreement multiplier worsens the measured metric in this benchmark.
- **Remove embedded error:** Adaptive-uncertainty gives 0.015235 at 32 NFE, better than the full controller, but worse than fixed Heun-log (0.011778).
- **Remove both:** fixed Heun-log is the no-controller comparison. In the oracle condition, uncertainty-only reduces to this baseline up to rounding.

![Actual adaptive step lengths and discrepancies, seed 11](results/controller.png)

Since a fixed absolute tolerance may demand an infeasible mesh under a small budget, the controller can choose the clipping floor repeatedly and eventually be forced to traverse a large residual interval. The trace provides a direct diagnostic rather than an inference based only on the endpoint metric.

### 8.2. Exploratory sensitivity (32 NFE per model, ensemble)

This experiment was designed after examining the primary run, reuses the same five seeds, and is exploratory rather than independent confirmatory evidence. Each cell below reports mean conditional variance relative RMSE; the corresponding endpoint RMSEs and individual rows are in [sensitivity.csv](results/sensitivity.csv).

| Tolerance | Weight 0 | Weight 1 | Weight 3 | Weight 10 |
|---:|---:|---:|---:|---:|
| 0.001 | 0.098572 | 0.099003 | 0.099779 | 0.101828 |
| 0.004 | 0.098572 | 0.099003 | 0.099779 | 0.101828 |
| 0.016 | 0.021344 | 0.025047 | 0.059640 | 0.101828 |

Lowering tolerance from .004 to .001 does not improve these results: the budget floor saturates the controller. Increasing tolerance to .016 improves some cells substantially, but even the best explored cell (.021344, weight 0) does not outperform fixed Heun-log (.011778) at B=32. Larger uncertainty weights are counterproductive on these evaluated seeds. This suggests that reducing early steps based on disagreement without an explicit model of remaining error can shift the burden to later, larger steps. It does not establish that uncertainty-aware control is generally unhelpful.

## 9. Discussion and Research Limitations

**Supported conclusions:** The log-variance change of coordinates is effective for this finite Gaussian-mixture benchmark, where it analytically removes the explicit inverse-variance factor. Numerical integration error can contaminate finite-ensemble predictive variance. A strict score budget ensures resource accounting but does not by itself ensure an error-optimal schedule. H1 is supported; H2 and H3 are not supported for the tested controller; RQ4 shows that empirical sample quality can be relatively insensitive to small trajectory errors.

**Limitations and threats to validity:**

1. Low dimension, known isotropic covariance, labeled components, exact analytic scores and oracle initialization. Neural-network score error, high-dimensional stiffness, classifier-free guidance and approximate terminal priors are absent.
2. Only five independently seeded runs and one target geometry; SD describes seed variability, not confidence in a universal conclusion. No formal significance test or external benchmark was performed.
3. The finite posterior ensemble has only five members and uses a shared oracle terminal law. Its variance metric is conditional and model-specific, not total uncertainty, calibrated epistemic uncertainty or coverage.
4. The proposed controller uses batch-averaged absolute discrepancy, not an individual error tolerance. Its schedule depends on batch composition; no adaptive rejection or optimal allocation is claimed.
5. The stopping rule can create large final steps, and the disagreement signal need not correlate with local truncation error. The sensitivity study reuses seeds, with no unbiased hyperparameter-selection claim.
6. Time is reported for NumPy CPU vectorization of an analytic score, not neural evaluation latency; equal NFE does not imply equal wall time, memory use or energy cost.
7. Reference refinement was checked on one seed; the reference itself is finite resolution. Distribution quality is measured using finite-sample sliced W2, not FID, image quality or human judgment.
8. PyTorch verification code is provided but was not executed because PyTorch was not installed. The main experiment and six NumPy tests are executed.

### Proposed research extensions

- Derive an offline/online budget controller that minimizes a surrogate for global error, $\sum_i w_i C_i |h_i|^3$, under a fixed step count and endpoint constraints. For local cost coefficients and continuous density $\rho(u)$, study $\min\int w(u)C(u)\rho(u)^{-2}\,du$ subject to $\int\rho=B/2$; the Lagrangian derivative gives $\rho(u)\propto[w(u)C(u)]^{1/3}$ when weights and coefficients are positive. This is a continuum surrogate assuming local Heun defects behave cubically, not a demonstrated optimal algorithm.
- Distinguish drift disagreement from sensitivity-amplified numerical error by estimating $J_F$ or a Hessian-vector product of the score, then compare with the learned control rule.
- Use a held-out set of seeds and geometries (anisotropic mixtures, ring/spiral data, higher dimensions); preregister metric and parameter selection.
- Train and evaluate a small score network; compare with a diffusion-specific solver [2], fixed RK4, embedded RK methods and log-SNR scheduling. Extend to image datasets only after measuring actual training/sampling cost and quality. Evaluate uncertainty calibration against a defined ground truth.
- Study score-vs-integration error by perturbing the score approximation at known magnitudes while matching evaluation counts.

**Research-training acceptance criteria:** independently derive the Fokker–Planck transformation, exact mixture score, Euler–Heun defect, posterior covariance and variance-error bound; reproduce tables and plots; explain why negative results are scientifically informative; propose and test one improved controller on held-out seeds.

## 10. Conclusion

This study provides a reproducible experiment on the trade-off among probability-flow ODE discretization, conditional model uncertainty, generative sample quality, and score-evaluation cost. Across the tested budgets the log-variance coordinate and classical RK4 are strong numerical choices. Although the adaptive controller meets its exact NFE budget, the evidence does not show it improving on fixed log-time Heun or RK4. The contribution is a transparent mathematical derivation, controlled benchmark, quantitative negative result, and an actionable horizon-aware extension. Generalization to learned diffusion models remains future research.

**中文结论：** 在八模态解析扩散模型中，时间变量变换比本研究的局部误差自适应规则带来更明显的精度提升。预算约束证明成立，但不保证最优精度；不确定性分歧也不自动等价于数值误差。该研究应作为博士申请前的科研训练与可复现实验，而不是声称已提出优于现有算法的通用采样器。

## 11. References

1. Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., & Poole, B. (2021). *Score-Based Generative Modeling through Stochastic Differential Equations*. ICLR. [arXiv:2011.13456](https://arxiv.org/abs/2011.13456).
2. Lu, C., Zhou, Y., Bao, F., Chen, J., Li, C., & Zhu, J. (2022). *DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps*. NeurIPS 35. [arXiv:2206.00927](https://arxiv.org/abs/2206.00927).
3. Karras, T., Aittala, M., Aila, T., & Laine, S. (2022). *Elucidating the Design Space of Diffusion-Based Generative Models*. NeurIPS 35. [arXiv:2206.00364](https://arxiv.org/abs/2206.00364).
4. Dormand, J. R., & Prince, P. J. (1980). *A family of embedded Runge-Kutta formulae*. Journal of Computational and Applied Mathematics, 6(1), 19–26. [DOI:10.1016/0771-050X(80)90013-3](https://doi.org/10.1016/0771-050X(80)90013-3).

---

## Reproduce the research

From this research directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python experiment.py
OPENBLAS_NUM_THREADS=1 python sensitivity.py
python -m unittest -v test_experiment.py
# Optional, not executed in the reported study:
pip install torch
python torch_verify.py
```

The three figures and primary CSV/JSON outputs are regenerated by `experiment.py`. `sensitivity.py` creates a separate sensitivity CSV. Numerical metrics should agree within floating-point tolerance; timings differ by machine. See [metadata.json](results/metadata.json) for versions and reference checks, and [test_log.txt](results/test_log.txt) for the recorded test run.

### Ten academic research standards crosswalk

| Standard | Evidence |
|---|---|
| Mathematical Definition | Section 4.1–4.3 |
| Symbol Explanation | Section 4.1 |
| Step-by-Step Derivation | Sections 4.2–4.6 |
| Intermediate Calculations | Sections 4.3–4.6, 4.8 |
| Mathematical Proof | Sections 4.2, 4.5, 4.7 and 5.1 (under stated assumptions) |
| Worked Numerical Examples | Section 4.8 (three ML examples) |
| NumPy Implementation | Section 5.3 and experiment.py |
| PyTorch Verification | Optional torch_verify.py; not executed |
| Experimental Analysis | Sections 6–8; executed CSV and figures |
| Research Limitations | Section 9 |
