# Hessian-Aware Adaptive Integration for Continuous-Time Neural Optimization

## Matrix-Free Krylov Spectral Diagnostics and Cost–Accuracy Analysis

**基于 Hessian 曲率感知的连续时间神经网络自适应优化：矩阵无关 Krylov 谱诊断与成本–精度分析**

This is a third, independent experimental stage of the [original pilot](../README.md) and [expanded study](../extension/README.md). It extends the earlier exact-Hessian controller with matrix-free Hessian–vector products (HVPs), tests spectral underestimation explicitly, and keeps the previous experiments intact. It is a reproducible research-training manuscript, not a peer-reviewed publication or a claim of algorithmic novelty.

## Abstract / 摘要

We investigate whether a truncated symmetric Krylov projection can replace dense Hessian eigendecomposition for adaptive integration of deterministic neural optimization dynamics. We derive analytic HVPs for regularized logistic regression and a nonlinear tanh network, establish conditional frozen-quadratic stability, and show why a small Ritz residual alone cannot certify an upper bound on spectral radius. Across 360 completed CPU runs on two 32-dimensional stiff quadratics, logistic regression and a 49-parameter tanh classifier, we compare error-only Euler step doubling with dense and matrix-free curvature-aware controllers. At condition number 1000 and relative tolerance 0.001, the exact-cap controller averaged 7763.2 HVP-equivalent calls for spectral assembly; an eight-vector Krylov controller used 1940.8 HVPs (75.0% fewer) with nearly identical endpoint error. An inflated, 20-step refresh variant reduced HVPs to 574.4, yet still increased the illustrative total work relative to error-only integration. All neural-network variants followed the same accepted trajectory at the default tolerance, because the curvature cap did not bind. A four-vector projection underestimated the true spectral radius by up to 43.85% across the stiffest benchmark's audited refreshes. The results motivate inexpensive, monitored diagnostics rather than unconditional stability or acceleration claims.

中文：本研究通过 HVP 与 Krylov 子空间方法近似 Hessian 谱半径，从而避免构造完整 Hessian。360 次实验全部完成。在条件数 1000 的二次模型中，八维 Krylov 方法相比逐列构造 Hessian 节省约 75% 的谱诊断 HVP 工作量，终点误差接近；但与仅误差控制方法相比，总计算量仍未显示普遍优势。四维 Krylov 可能严重低估真实曲率。神经网络任务中谱限制在默认容限下没有生效，说明应自适应地判断是否需要曲率诊断。

**Keywords:** gradient flow; Hessian–vector products; Lanczos; Rayleigh–Ritz; numerical stability; neural optimization; adaptive integration.

## 1. Introduction and research question / 研究背景

The earlier experiments show that exact spectral caps may reduce rejection and improve endpoint fidelity in stiff problems, but dense Hessian computation can dominate cost. This extension asks: can a low-dimensional matrix-free spectral diagnostic preserve the same effects while reducing diagnostic work? We separate numerical trajectory fidelity at a common flow time from training speed and generalization.

Hypotheses:

- H1: a small Krylov projection reduces HVP calls versus assembling and diagonalizing the dense Hessian.
- H2: truncated projection can underestimate worst-case curvature, particularly with clustered spectra; residuals diagnose a Ritz pair, not all missing eigenvalues.
- H3: conservative inflation and less frequent refreshes can reduce or trade diagnostic work against the accepted time-step trajectory.
- H4: matched nominal tolerances do not imply matched endpoint accuracy; spectral controllers may add work with no benefit if the local-error controller already limits the step.

## 2. Related work / 相关研究

Classical ODE stability theory [1,2] provides the mathematical basis for explicit integration. Chen et al. [3] connect continuous dynamics and neural architectures; this project instead integrates **trainable parameters** under a fixed loss (not hidden-state Neural ODE dynamics). Pearlmutter [4] established practical exact HVP computation. Cohen et al. [5] connect neural-network training step sizes and largest positive Hessian eigenvalues through the edge-of-stability phenomenon, which does not imply a conservative integrator is always the best optimizer. Ghorbani et al. [6] apply Lanczos-based spectral methods to neural Hessians. Our baseline combines these established tools to study the specific work–accuracy and underestimation trade-offs, without claiming a new eigensolver.

## 3. Mathematical foundation / 数学基础

### Standard 1: Mathematical definition / 数学定义

For a deterministic twice continuously differentiable loss, define the parameter gradient flow

$$
\frac{d\theta(t)}{dt}=-\nabla L(\theta(t)),\qquad \theta(0)=\theta_0.
$$

Let $g=\nabla L$, $H=\nabla^2 L$, and define the Hessian–vector product as the directional derivative of the gradient:

$$
Hv=\left.\frac{d}{d\epsilon}\nabla L(\theta+\epsilon v)\right|_{\epsilon=0}.
$$

Symmetry of the Hessian implies its spectral norm equals its spectral radius:

$$
\rho(H)=\max_i |\lambda_i(H)|=\lVert H\rVert_2.
$$

We construct a Krylov subspace using only applications of $H$ to vectors:

$$
\mathcal K_m(H,q_1)=\mathrm{span}\{q_1,Hq_1,H^2q_1,\ldots,H^{m-1}q_1\}.
$$

### Standard 2: Symbol explanation / 符号解释

| Symbol | English meaning | 中文含义 |
|---|---|---|
| $d,n$ | Number of parameters, samples | 参数数、样本数 |
| $\theta,t,T$ | State, current and terminal flow time | 参数向量、积分时间、终止时间 |
| $L,g,H$ | Scalar loss, column gradient, symmetric Hessian | 损失、梯度、Hessian |
| $v$ | Direction for HVP | Hessian 向量积方向 |
| $\lambda_i,\rho$ | Signed eigenvalue, largest absolute eigenvalue | 特征值、谱半径 |
| $m,B_m$ | Number of Krylov vectors, orthonormal basis | 子空间维数、正交基 |
| $T_m$ | Projected symmetric matrix | 投影矩阵（与终止时间 T 区别） |
| $\mu,y,u$ | Ritz eigenvalue, reduced eigenvector, lifted Ritz vector | Ritz 值、低维特征向量、原空间 Ritz 向量 |
| $r$ | Ritz residual vector | Ritz 残差 |
| $\widehat\rho$ | Maximum absolute Ritz value | 谱半径估计 |
| $s,\gamma$ | Inflation multiplier, safety constant | 曲率膨胀系数、安全系数 |
| $h,\tau_a,\tau_r$ | Step, absolute/relative tolerance | 积分步长、绝对/相对容限 |
| $N_g,N_v$ | Gradient and HVP evaluation counts | 梯度和 HVP 次数 |

### Standard 3: Step-by-step derivation / 逐步数学推导

#### 3.1 From loss to dynamics and Taylor approximation

Using the multivariate chain rule,

$$
\begin{aligned}
\frac{dL}{dt}
&=\sum_{i=1}^d\frac{\partial L}{\partial\theta_i}\frac{d\theta_i}{dt}\\
&=\sum_{i=1}^d g_i(-g_i)\\
&=-\sum_{i=1}^d g_i^2=-\lVert g\rVert_2^2.
\end{aligned}
$$

Differentiation of the ODE gives

$$
\begin{aligned}
\frac{d^2\theta_i}{dt^2}
&=-\sum_j\frac{\partial g_i}{\partial\theta_j}\frac{d\theta_j}{dt}\\
&=\sum_j H_{ij}g_j=(Hg)_i.
\end{aligned}
$$

Under sufficient smoothness,

$$
\theta(t+h)=\theta(t)-hg+\frac{h^2}{2}Hg+O(h^3).
$$

This exhibits the curvature contribution to the local error of Euler's method. The gradient is a d-dimensional vector; the scalar loss is not the ODE state.

#### 3.2 Step doubling error estimator

A full Euler step is $\theta_F=\theta-hg$. Two half steps are

$$
\theta_M=\theta-\frac h2g,\qquad
\theta_D=\theta_M-\frac h2g(\theta_M).
$$

Taylor-expand the midpoint gradient:

$$
\begin{aligned}
g(\theta_M)&=g(\theta)+H(\theta_M-\theta)+O(h^2)\\
&=g-\frac h2 Hg+O(h^2),\\
\theta_D&=\theta-\frac h2g-\frac h2\left(g-\frac h2Hg+O(h^2)\right)\\
&=\theta-hg+\frac{h^2}{4}Hg+O(h^3),\\
\theta_D-\theta_F&=\frac{h^2}{4}Hg+O(h^3).
\end{aligned}
$$

Thus the accepted state $\theta_D$ has local error of order $h^2$, global order one, and the difference estimates its leading error magnitude. No Richardson extrapolation is used.

#### 3.3 Matrix-free Rayleigh–Ritz projection

Start with a normalized random vector $q_1=v_0/\lVert v_0\rVert_2$. If $B_j=[q_1,\ldots,q_j]$, compute one HVP and remove its basis projection:

$$
w_j=Hq_j,\qquad r_j=w_j-B_j(B_j^Tw_j).
$$

Reorthogonalize once more, and when $\lVert r_j\rVert_2>0$, set

$$
q_{j+1}=\frac{r_j}{\lVert r_j\rVert_2}.
$$

After at most $m$ HVPs, $B_m^TB_m=I$. In exact arithmetic this is the symmetric Lanczos Krylov space; full reorthogonalization is used for small-scale numerical robustness. Form the dense small projection $T_m=B_m^THB_m$, solve $T_my=\mu y$, and lift $u=B_my$. Then

$$
\begin{aligned}
B_m^T(Hu-\mu u)
&=B_m^THB_my-\mu B_m^TB_my\\
&=T_my-\mu y=0.
\end{aligned}
$$

The computed spectral scale is $\widehat\rho=\max_j|\mu_j|$. With stored $HB_m$, the selected Ritz residual $\lVert HB_my-\mu B_my\rVert_2$ costs no extra HVP. The implementation stores two d-by-m arrays; it never assembles d-by-d Hessians in the Krylov integration path for logistic regression or the neural model. The controlled quadratic stores its known matrix A to implement the HVP oracle; this is not a large-scale matrix-free memory benchmark.

### Standard 4: Intermediate calculations / 中间计算

#### 4.1 Logistic-regression HVP

Given design matrix $X\in\mathbb R^{n\times d}$, labels $y_i\in\{0,1\}$, $p_i=\sigma(x_i^T\theta)$ and L2 regularization $\alpha>0$,

$$
L=\frac1n\sum_i [\log(1+e^{x_i^T\theta})-y_ix_i^T\theta]+\frac\alpha2\lVert\theta\rVert_2^2.
$$

For a single sample, $dp_i/dz_i=p_i(1-p_i)$; applying the chain rule,

$$
g=\frac1n X^T(p-y)+\alpha\theta,
$$

$$
\begin{aligned}
D_v z&=Xv,\\
D_v p&=p\odot(1-p)\odot(Xv),\\
Hv=D_v g&=\frac1n X^T[p\odot(1-p)\odot(Xv)]+\alpha v.
\end{aligned}
$$

This requires matrix–vector products but no full Hessian. The equivalent dense Hessian is $X^T\mathrm{diag}(p\odot(1-p))X/n+\alpha I$.

#### 4.2 Neural-network HVP: signed curvature, not Gauss–Newton

For each sample define $z=XW+b$, $u=\tanh z$, $s=1-u^2$, $\ell=ua+c$, $p=\sigma(\ell)$, and $r=(p-y)/n$. Broadcasting the hidden bias and output weights over samples, $\theta=(\mathrm{vec}(W),b,a,c)$. The unregularized gradient blocks are

$$
D=r\odot s\odot a,\quad
g_W=X^TD,\quad g_b=D^T\mathbf1,\quad
g_a=u^Tr,\quad g_c=\mathbf1^Tr.
$$

For the direction $v=(\mathrm{vec}(V),v_b,v_a,v_c)$, the directional chain rule gives

$$
\begin{aligned}
\delta z&=XV+v_b,\\
\delta u&=s\odot\delta z,\\
\delta s&=-2u\odot\delta u,\\
\delta\ell&=\delta u\,a+u v_a+v_c,\\
\delta r&=p\odot(1-p)\odot\delta\ell/n,\\
\delta D&=\delta r\odot s\odot a+r\odot(\delta s\odot a+s\odot v_a).
\end{aligned}
$$

Therefore

$$
Hv=
\begin{pmatrix}
\mathrm{vec}(X^T\delta D)\\
\delta D^T\mathbf1\\
\delta u^Tr+u^T\delta r\\
\mathbf1^T\delta r
\end{pmatrix}
+\alpha v.
$$

The additional terms involving $r$ and $\delta s$ retain second derivatives of the neural model. Dropping them would generally change the Hessian into an approximation.中文：这里保留网络自身的二阶导数，而不只是输出层的 Gauss–Newton 正曲率项，因此可能出现负特征值。

### Standard 5: Mathematical proof / 数学证明

**Theorem A — frozen positive-definite quadratic stability.** Let $L=\theta^TA\theta/2$ with symmetric positive-definite $A=Q\Lambda Q^T$. In modal coordinates $z=Q^T\theta$, $\dot z_i=-\lambda_i z_i$ and the exact multiplier over $h$ is $e^{-h\lambda_i}$. Euler gives $z_i^+=(1-h\lambda_i)z_i$. Strict contraction is equivalent to

$$
|1-h\lambda_i|<1
\iff -1<1-h\lambda_i<1
\iff 0<h\lambda_i<2.
$$

For every mode this holds when $0<h<2/\rho(A)$. For two half steps, the multiplier is $(1-h\lambda_i/2)^2$, so contraction alone permits $h\lambda_i<4$; using the smaller full-step interval also protects the embedded estimator. With $h\leq\gamma/(s\widehat\rho)$ and $\gamma=1.8$, sufficient strict contraction of both formulas follows if $s\widehat\rho>\gamma\rho(A)/2$. Equality permits the full-step multiplier -1. A true upper bound trivially suffices, but the estimated denominator generally is not one. For a nonlinear Hessian this is only a frozen local argument; negative eigenvalues produce true continuous-time expansion.

**Theorem B — Ritz values are not an upper spectral bound.** For any unit vector $u=B_my$, expansion in the true orthonormal eigenbasis gives

$$
u^THu=\sum_i\lambda_i c_i^2,\qquad \sum_i c_i^2=1.
$$

A convex combination of eigenvalues lies between the minimum and maximum eigenvalues. Since each Ritz vector has unit norm, $|\mu|\leq\rho(H)$ and therefore $\widehat\rho\leq\rho(H)$. Equality is not guaranteed.

**Theorem C — residual certifies proximity to some eigenvalue, not the extreme.** For a normalized Ritz vector $u=\sum_i c_i q_i$,

$$
\begin{aligned}
r&=(H-\mu I)u=\sum_i c_i(\lambda_i-\mu)q_i,\\
\lVert r\rVert_2^2&=\sum_i c_i^2(\lambda_i-\mu)^2\\
&\geq \min_i|\lambda_i-\mu|^2\sum_i c_i^2\\
&=\min_i|\lambda_i-\mu|^2.
\end{aligned}
$$

Taking square roots proves the bound on distance to the spectrum. It does not prove that the nearby eigenvalue is the largest absolute eigenvalue. For $H=\mathrm{diag}(1,100)$ and $u=(1,0)^T$, $\mu=1$ and $r=0$, but $\rho(H)=100$. A residual of zero is therefore not a global safety certificate. A 20% inflation is a heuristic, not a certified correction. This counterexample is tested in code.

### Standard 6: Worked numerical examples / 经典数值例题

**Example 1 — ill-conditioned quadratic / least-squares optimization.** Let $H=\mathrm{diag}(1,100)$ and $q=(1,1)^T/\sqrt2$. Compute $Hq=(1,100)^T/\sqrt2$, $\mu=q^THq=50.5$, $r=(-49.5,49.5)^T/\sqrt2$, $\lVert r\rVert=49.5$. One-vector estimate gives $h_{cap}=1.8/50.5=0.03564$ and full-step fast-mode multiplier $1-100h=-2.564$, which is unstable. Two vectors span the entire two-dimensional space, recover $\rho=100$, and give $h_{cap}=0.018$, multiplier -0.8 and two-half-step multiplier 0.01. The exact fast multiplier is $e^{-1.8}=0.16530$: stable is not the same as accurate.

**Example 2 — logistic regression.** One sample $x=(1,3)^T$ with $\theta=0$, $p=0.5$, $\alpha=0.05$. Then

$$
H=\frac14\begin{pmatrix}1&3\\3&9\end{pmatrix}+0.05I
=\begin{pmatrix}0.30&0.75\\0.75&2.30\end{pmatrix}.
$$

For $v=(1,0)^T$, $x^Tv=1$. Compute $Hv=0.25x(1)+0.05v=(0.30,0.75)^T$. The eigenvalues are $0.05,2.55$ (rank-one term has eigenvalue $\lVert x\rVert^2/4=2.5$), so the exact frozen cap is $1.8/2.55\approx0.70588$.

**Example 3 — neural tanh classifier.** One input $x=2$, label $y=1$, scalar $w=b=c=0$, $a=1$, $\alpha=0.01$. Then $u=0,s=1,p=0.5,r=-0.5$. Choose parameter direction $v=(1,0,0,0)^T$ (order $w,b,a,c$). The directional calculations give $\delta z=2$, $\delta u=2$, $\delta s=0$, $\delta\ell=2$, $\delta r=0.25\times2=0.5$, $\delta D=0.5$. Substitution yields

$$
Hv=(2(0.5),\;0.5,\;2(-0.5)+0(0.5),\;0.5)^T+0.01v
=(1.01,0.5,-1,0.5)^T.
$$

The nonzero cross-parameter derivatives illustrate why a true neural Hessian cannot be replaced by only its diagonal.

## 4. Methodology / 算法设计

The original step-doubling integrator is retained; only the spectral estimator and refresh rule vary. At a refreshed state compute the projected or dense spectral scale, then

$$
h=\min\left(h_{\rm proposed},\frac{1.8}{\max(s\widehat\rho,10^{-12})},0.5,T-t\right).
$$

For the error-only baseline omit the spectral term. Compute $\theta_F$, $\theta_D$ and

$$
E=\sqrt{\frac1d\sum_i
\left[\frac{(\theta_D-\theta_F)_i}{\tau_a+\tau_r\max(|\theta_i|,|\theta_{D,i}|)}\right]^2}.
$$

Accept only when $E\leq1$ and the loss is finite and non-increasing up to $10^{-12}$. Update proposal by the factor $\mathrm{clip}(0.9\max(E,10^{-16})^{-1/2},0.2,2)$. On rejection retry with a factor at most 0.5. Refresh on accepted-step indices divisible by the designated period, including zero, never recomputing on rejection at an unchanged state. The accepted loss check detects energy increases but is not a proof of accurate integration or a substitute for spectral certification.

| Method | Spectral estimate | Refresh interval | Inflation |
|---|---|---:|---:|
| error-only | none | — | — |
| dense-r5 | exact dense assembled from d HVPs | 5 | 1 |
| krylov4-r5 | up to 4 HVPs | 5 | 1 |
| krylov8-r5 | up to 8 HVPs | 5 | 1 |
| krylov8-inflated-r5 | up to 8 HVPs | 5 | 1.2 |
| krylov8-inflated-r20 | up to 8 HVPs | 20 | 1.2 |

The dense comparator deliberately uses HVP columns; analytic/vectorized Hessian assembly can have a different runtime and cost. Krylov stores $O(dm+m^2)$ entries and reorthogonalization takes $O(dm^2)$ arithmetic, apart from the HVP oracle; dense storage is $O(d^2)$ with a standard $O(d^3)$ dense eigenvalue solve. These asymptotic comparisons do not establish a practical speedup at the tested small dimensions.

## 5. Experimental setup / 实验设置

| Benchmark | Parameters | Data | Horizon T |
|---|---:|---|---:|
| Quadratic-100 | 32 | QR-rotated eigenbasis, eigenvalues geometrically spaced from 1 to 100 | 2 |
| Quadratic-1000 | 32 | Same construction, spectrum from 1 to 1000 | 2 |
| Logistic | 12 | 192 simulated Bernoulli observations, anisotropic features, L2 0.05 | 3 |
| Tanh-net | 49 | 256 simulated nonlinear Bernoulli observations, 6 inputs and 6 hidden units, L2 0.01 | 5 |

Five seeds 0–4, relative tolerances 0.01, 0.001, 0.0001, absolute tolerance relative/1000; same initial states and objective within each seed. Each combination of 4 tasks × 5 seeds × 3 tolerances × 6 methods = 360 runs. The quadratic initialization has equal components in the true eigenbasis, while rotation changes arithmetic and random-probe alignment rather than the underlying condition number. Logistic starts from zero and neural parameters are Gaussian with standard deviation 0.25. Each Krylov run uses reproducible probes with seed + 973.

Quadratic references are analytic. Logistic and neural references use DOP853 at relative/absolute tolerances 1e-12/1e-14 and maximum step 0.01; independent loosened solver runs agree within 3.61e-15 Euclidean norm at tested endpoints. This is a numerical check, not a mathematical error bound.

Primary metric: $\lVert\theta_{num}(T)-\theta_{ref}(T)\rVert_2$. Report completion, accepted/rejected trials, gradient/HVP/loss calls, cap-binding trials, wall time and descriptive sample SD over five seeds. Report illustrative work $W_1=N_g+N_v$ and $W_2=N_g+2N_v$, not purported measured speed. The weights are assumptions, do not include loss calls or orthogonalization, and are not hardware calibrated. Wall times are single CPU runs, not robust timings.

The **offline audit** constructs the exact Hessian at every refreshed state on a separate pass. It is not involved in selecting steps or included in solver timing or HVP counts. It measures underestimation $1-\widehat\rho/\rho$, maximum relative Ritz residual, and the fraction of refreshes at which the *unclipped* proposed cap would exceed the conservative frozen full-step spectral threshold, namely $1.8\rho/(s\widehat\rho)>2$. This flag is **not** an observed unstable accepted step and need not imply positive-mode amplification for indefinite Hessians. Stale between-refresh states are not audited.

### Standards 7–8: Implementation and independent verification

- [experiment.py](experiment.py): analytic NumPy loss, gradient and HVP; fully reorthogonalized Krylov basis; dense baseline; integrator, reference and plotting.
- [test_experiment.py](test_experiment.py): central finite-difference directional gradient/HVP, Hessian symmetry, full-space Ritz accuracy, residual counterexample, and integration checks. All four test groups executed successfully.
- [verify_torch.py](verify_torch.py): independent float64 PyTorch autograd checks of loss, gradient, HVP and full Hessian. Script syntax checked; **execution pending** because PyTorch is unavailable in the current CPU environment. Do not interpret this as executed autodiff validation.

Reproduce from this folder:

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiment.py
python -m unittest -v test_experiment.py
python -m pip install -r requirements-torch.txt
python verify_torch.py
```

## 6. Results / 实验结果 (Standard 9)

All 360 runs completed. See [raw metrics](results/metrics.csv), [summary at all tolerances](results/summary.csv), [spectral audit](results/spectral_audit.csv) and [environment](results/environment.json).

Mean over five seeds at nominal relative tolerance 0.001. All rows completed 5/5; HVP counts include dense assembly as d calls per refresh. Endpoint errors are norms, not losses.

| Problem | Method | Grad. | HVP | Reject | Mean endpoint error | SD error | W2 |
|---|---|---:|---:|---:|---:|---:|---:|
| quadratic-100 | error-only | 424.0 | 0.0 | 18.2 | 6.0311e-04 | 1.880e-05 | 424.0 |
| quadratic-100 | dense-r5 | 477.2 | 1433.6 | 16.0 | 3.7482e-04 | 9.975e-06 | 3344.4 |
| quadratic-100 | krylov4-r5 | 469.2 | 175.2 | 16.4 | 3.9609e-04 | 1.005e-05 | 819.6 |
| quadratic-100 | krylov8-r5 | 476.8 | 356.8 | 16.0 | 3.7581e-04 | 1.006e-05 | 1190.4 |
| quadratic-100 | krylov8-inflated-r5 | 511.6 | 387.2 | 16.8 | 3.2348e-04 | 5.541e-06 | 1286.0 |
| quadratic-100 | krylov8-inflated-r20 | 511.6 | 100.8 | 16.8 | 3.2294e-04 | 5.913e-06 | 713.2 |
| quadratic-1000 | error-only | 1411.6 | 0.0 | 173.4 | 1.2400e-04 | 3.558e-06 | 1411.6 |
| quadratic-1000 | dense-r5 | 2454.8 | 7763.2 | 16.4 | 3.6784e-05 | 5.243e-08 | 17981.2 |
| quadratic-1000 | krylov4-r5 | 2325.2 | 917.6 | 16.6 | 3.9348e-05 | 2.321e-07 | 4160.4 |
| quadratic-1000 | krylov8-r5 | 2453.6 | 1940.8 | 16.4 | 3.6809e-05 | 7.340e-08 | 6335.2 |
| quadratic-1000 | krylov8-inflated-r5 | 2888.0 | 2286.4 | 16.4 | 3.0736e-05 | 5.748e-08 | 7460.8 |
| quadratic-1000 | krylov8-inflated-r20 | 2888.4 | 574.4 | 16.4 | 3.0740e-05 | 7.471e-08 | 4037.2 |
| logistic | error-only | 171.2 | 0.0 | 5.2 | 1.2068e-03 | 6.629e-04 | 171.2 |
| logistic | dense-r5 | 187.6 | 220.8 | 4.0 | 7.9631e-04 | 4.088e-04 | 629.2 |
| logistic | krylov4-r5 | 187.6 | 73.6 | 4.0 | 8.0496e-04 | 4.214e-04 | 334.8 |
| logistic | krylov8-r5 | 187.6 | 147.2 | 4.0 | 7.9631e-04 | 4.088e-04 | 482.0 |
| logistic | krylov8-inflated-r5 | 198.4 | 155.2 | 4.0 | 6.9482e-04 | 3.547e-04 | 508.8 |
| logistic | krylov8-inflated-r20 | 199.2 | 41.6 | 4.0 | 6.7908e-04 | 3.382e-04 | 282.4 |
| tanh-net | error-only | 90.0 | 0.0 | 6.8 | 3.4424e-03 | 1.529e-03 | 90.0 |
| tanh-net | dense-r5 | 90.0 | 392.0 | 6.8 | 3.4424e-03 | 1.529e-03 | 874.0 |
| tanh-net | krylov4-r5 | 90.0 | 32.0 | 6.8 | 3.4424e-03 | 1.529e-03 | 154.0 |
| tanh-net | krylov8-r5 | 90.0 | 64.0 | 6.8 | 3.4424e-03 | 1.529e-03 | 218.0 |
| tanh-net | krylov8-inflated-r5 | 90.0 | 64.0 | 6.8 | 3.4424e-03 | 1.529e-03 | 218.0 |
| tanh-net | krylov8-inflated-r20 | 90.0 | 19.2 | 6.8 | 3.4424e-03 | 1.529e-03 | 128.4 |

![Work–accuracy trade-offs at three tolerances](results/work_accuracy.svg)

**Figure 1.** Mean endpoint error versus illustrative gradient-plus-two-HVP work. Each line corresponds to three nominal tolerances; lower and further left is preferable. This is not a direct timing comparison.

![Accepted step size trajectories](results/step_sizes.svg)

**Figure 2.** Step size at accepted flow times (seed 0, relative tolerance 0.001). Clipping and changes in local error produce variable steps; the cap is nonbinding on the tanh task at this tolerance.

At condition number 1000, dense refresh reduces mean rejected trials from 173.4 to 16.4; mean endpoint error decreases from 1.2400e-4 to 3.6784e-5. The eight-vector uninflated controller yields 3.6809e-5, within approximately 0.07% of the dense mean, with 75.0% fewer HVPs (1940.8 vs 7763.2). The four-vector method is cheaper but gives larger error (3.9348e-5). The 20-step inflated controller has 574.4 HVPs, about 74.9% fewer than its five-step inflated counterpart (2286.4), but its illustrative W2 = 4037.2 remains above error-only W2 = 1411.6. It gives lower endpoint error, so this is not a matched-accuracy speed comparison.

On the tanh model all six controllers have 90 mean gradient calls, 6.8 rejected trials and 0.0034424 mean endpoint error at the default tolerance. Curvature caps never bind there; spectral evaluations add overhead without measured accuracy benefit.

中文：最刚性的模型中，矩阵无关估计可以明显降低谱诊断成本，同时保持接近全 Hessian 方法的数值精度。可是与误差控制基线相比，它仍然需要更多梯度与 HVP 工作量。神经网络任务默认容限下曲率上限没有生效，因此没有实际改善。

## 7. Ablation study / 消融实验

### Spectral probe size and inflation

Maximum observed relative underestimation over all five seeds and three tolerances, at audited refresh states, expressed as percent. “Unsafe cap” is the maximum *per-run* fraction of refreshes flagged by the conservative frozen full-step threshold, not actual instability.

| Problem | Krylov method | Audited refreshes | Worst underestimate | Max per-run unsafe-cap fraction |
|---|---|---:|---:|---:|
| quadratic-100 | krylov4-r5 | 946 | 27.155% | 42.308% |
| quadratic-100 | krylov8-r5 | 957 | 13.955% | 7.407% |
| quadratic-100 | krylov8-inflated-r5 | 995 | 13.955% | 0.000% |
| quadratic-100 | krylov8-inflated-r20 | 255 | 13.955% | 0.000% |
| quadratic-1000 | krylov4-r5 | 3669 | 43.847% | 21.596% |
| quadratic-1000 | krylov8-r5 | 3860 | 19.978% | 1.322% |
| quadratic-1000 | krylov8-inflated-r5 | 4500 | 19.978% | 0.000% |
| quadratic-1000 | krylov8-inflated-r20 | 1130 | 19.978% | 0.000% |
| logistic | krylov4-r5 | 390 | 36.625% | 18.182% |
| logistic | krylov8-r5 | 390 | 0.000% | 0.000% |
| logistic | krylov8-inflated-r5 | 402 | 0.000% | 0.000% |
| logistic | krylov8-inflated-r20 | 106 | 0.000% | 0.000% |
| tanh-net | krylov4-r5 | 173 | 21.531% | 10.526% |
| tanh-net | krylov8-r5 | 173 | 0.006% | 0.000% |
| tanh-net | krylov8-inflated-r5 | 173 | 0.006% | 0.000% |
| tanh-net | krylov8-inflated-r20 | 48 | 0.001% | 0.000% |

On the stiffest problem a four-vector estimate can miss over 43% of the true spectral scale. The eight-vector inflated variants have no flagged refreshes in this experiment, but this is not a theorem and does not audit stale estimates at later states. For the four-vector tanh diagnostic, the unsafe-cap flag can appear without the actual cap binding. The residual counterexample above demonstrates why inflation and low residual are not certificates.

### Refresh period and tolerance

The r5 versus r20 comparison holds the projection size and inflation fixed. For the constant-Hessian quadratic, continued refreshes simply draw new random starts; the estimates can still change, so exact trajectory equality is not predicted. In the nonlinear tasks stale estimates add a second risk: curvature itself changes. The complete tolerance sweep in Figure 1 and summary CSV shows that work and endpoint error change with tolerance. It is invalid to infer faster integration from fewer rejected trials alone. A more costly solver may be more accurate at the same nominal tolerance, and error-only may dominate at a different tolerance. No statistical superiority claim is made from five seeds.

## 8. Discussion and research limitations / 讨论与研究局限 (Standard 10)

1. **Conditional stability only.** Frozen quadratic stability assumes constant positive curvature; nonlinear and negative-curvature dynamics need separate analysis. A Ritz estimate is generally a lower bound, not an upper bound; a small residual cannot exclude an unobserved extreme eigenvalue.
2. **No unconditional safety claim.** The 1.2 inflation factor and refresh intervals are exploratory hyperparameters. The audit checks refresh states only, not trial segments or all subsequent steps. Energy acceptance is a safeguard, not a curve-fidelity certificate.
3. **Cost model limitations.** Dense assembly by HVP is intentionally simple. Full-batch HVP cost, dense vectorization, memory traffic, and GPU kernels differ. The work proxies omit orthogonalization and objective costs. Single-run wall-clock data is hardware-dependent.
4. **Limited neural scale.** A 49-parameter synthetic classifier is not a Transformer or a realistic deep-learning benchmark. No validation generalization results are claimed; the analysis targets an ODE at a fixed horizon, not maximum training accuracy or global minimizers.
5. **No implicit solver in this ablation.** RK45/Radau comparisons belong to the separate earlier extension. This experiment isolates spectral approximation at a fixed formula; future work should compare matrix-free implicit integrators under matched achieved error.
6. **Statistical limitations.** Five seeds and the specific spectral distributions are descriptive. New distributions, initialization, probe strategies, training tasks and paired confidence intervals are needed.
7. **Verification limitation.** The NumPy finite-difference checks ran successfully; the independent PyTorch script has not yet been run.
8. **Scalability.** Reorthogonalization increases Krylov storage and cost, while full-batch deterministic gradients differ from stochastic minibatch dynamics. HVP-based estimates under sampling noise and large-scale memory constraints remain open.

Suggested next experiment: test selective refresh based on local-error rejection rate, compare adaptive Krylov dimension and multiple random starts, add a proven independent model-specific spectral upper bound where available, benchmark full/minibatch PyTorch HVPs on a small Transformer, and report matched-error runtime, peak memory, and paired uncertainty intervals. These are future proposals, not completed results.

## 9. Conclusion / 研究结论

Matrix-free Krylov estimation substantially reduces diagnostic HVP counts compared with explicit Hessian assembly while closely approximating the dense-controller result at eight vectors on the stiff tested quadratic. Truncated estimates sometimes underestimate curvature materially. The diagnostic is not universally useful: at the tested tanh default tolerance the curvature cap is inactive, and the error-only baseline remains cheaper on the stiff model under the illustrative work proxy. The evidence motivates adaptive selection of when and how accurately to estimate curvature, rather than universal reliance on a spectral cap.

## 10. Research-standard checklist / 科研验收标准

| Standard | Evidence |
|---|---|
| 1. Mathematical Definition | Section 3.1, gradient flow, HVP, spectral radius and Krylov space |
| 2. Symbol Explanation | Section 3 notation table |
| 3. Step-by-Step Derivation | Energy identity, Taylor/step doubling, Krylov projection |
| 4. Intermediate Calculations | Logistic and tanh analytic HVP chain rule |
| 5. Mathematical Proof | Frozen stability, Ritz spectral inequality, residual bound and counterexample |
| 6. Worked Numerical Examples | Three fully calculated ML/DL examples |
| 7. NumPy Implementation | Executed experiment and four passing numerical test groups |
| 8. PyTorch Verification | Independent autograd check supplied; execution pending |
| 9. Experimental Analysis | 360 executed integrations, raw/summary data, two figures, probe/refresh/tolerance ablations |
| 10. Research Limitations | Discussion and defined future tests |

## References / 参考文献

1. Hairer, E., Nørsett, S. P., Wanner, G. (1993). *Solving Ordinary Differential Equations I: Nonstiff Problems*. Springer. [DOI](https://doi.org/10.1007/978-3-540-78862-1).
2. Dormand, J. R., Prince, P. J. (1980). A family of embedded Runge–Kutta formulae. *Journal of Computational and Applied Mathematics*, 6(1), 19–26. [DOI](https://doi.org/10.1016/0771-050X(80)90013-3).
3. Chen, R. T. Q., Rubanova, Y., Bettencourt, J., Duvenaud, D. (2018). Neural Ordinary Differential Equations. *NeurIPS*. [Paper](https://proceedings.neurips.cc/paper/2018/hash/69386f6bb1dfed68692a24c8686939b9-Abstract.html).
4. Pearlmutter, B. A. (1994). Fast exact multiplication by the Hessian. *Neural Computation*, 6(1), 147–160. [DOI](https://doi.org/10.1162/neco.1994.6.1.147).
5. Cohen, J. M., Kaur, S., Li, Y., Kolter, J. Z., Talwalkar, A. (2021). Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability. *ICLR*. [Paper](https://arxiv.org/abs/2103.00065).
6. Ghorbani, B., Krishnan, S., Xiao, Y. (2019). An Investigation into Neural Net Optimization via Hessian Eigenvalue Density. *ICML*, PMLR 97, 2232–2241. [Proceedings](https://proceedings.mlr.press/v97/ghorbani19b.html).
