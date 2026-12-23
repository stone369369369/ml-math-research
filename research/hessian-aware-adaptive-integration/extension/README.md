# Hessian-Aware Adaptive Integration for Continuous-Time Neural Optimization

## 基于 Hessian 曲率感知的连续时间神经网络自适应优化

**Expanded research manuscript — controlled CPU study.** This extension retains the [original synthetic pilot](../README.md) and its [full mathematical appendix](../MATHEMATICS.md). The following eleven sections report additional *executed* experiments rather than replacing the earlier evidence. This is a reproducible research-training project, not a claim of peer-reviewed publication or algorithmic novelty.

## 1. Abstract / 研究摘要

We study whether local Hessian spectral information can improve the stability, accuracy, and cost of numerical integration of full-batch neural-network gradient flow. Building on the original Euler step-doubling controller, we evaluate a hard curvature cap and a five-step refresh variant against fixed Euler, curvature-only Euler, error-only Euler, RK45 and implicit Radau. We extend the original two-dimensional and synthetic neural-network pilots to ten-dimensional quadratics with condition numbers 10, 100 and 1000 and a 61-parameter tanh classifier on real handwritten digits. Across 221 additional runs, 220 reached the prescribed terminal time. At condition number 1000 and relative tolerance 0.001, the hybrid reduced rejected trials from 67 to 2 and endpoint error from 7.2824e-4 to 1.3122e-4, but increased gradient calls from 1094 to 2504 and added 1250 dense Hessian calls. Refreshing every five steps preserved the endpoint and reduced Hessian calls to 250. Radau achieved 6.2923e-8 error with 392 gradient calls, 2 Hessian calls and 56 LU decompositions. In both digit conditions the default-tolerance hybrid matched the error-only endpoint to reported precision; test accuracy was 94.22% and 94.00%, respectively. The experiments demonstrate conditional stability benefits, not a universal efficiency or predictive-performance improvement.

中文：本研究比较固定 Euler、仅局部误差控制、Hessian 曲率约束、低频曲率更新、RK45 和隐式 Radau，新增刚性条件数扫描及真实手写数字分类实验。221 次新增运行中 220 次完成；在高刚性二次系统中，曲率约束大幅减少拒绝次数与终点误差，但增加梯度和 Hessian 计算量；真实数据中未观察到默认误差容限下的积分精度改善。因此不能宣称普遍加速。

**Keywords:** gradient flow; Hessian spectral norm; absolute stability; stiffness; adaptive Euler; implicit integration; neural optimization.

## 2. Introduction / 研究背景与问题

Continuous gradient flow offers a clean separation between an optimization objective and a numerical approximation to the dynamics. Explicit discretization can be unstable even for a stable underlying flow. In large neural models, a rapidly decaying high-curvature component may constrain the numerical step size while slower components still need to evolve. The main research question is whether a separate curvature diagnostic improves the work–accuracy trade-off beyond local-error control alone.

- H1: a local spectral cap reduces trial rejections in stiff positive-definite quadratic systems.
- H2: at matched nominal error tolerances, the cap may improve endpoint accuracy. It is not a guarantee of globally matched accuracy.
- H3: curvature refresh reduces diagnostic work, but savings must outweigh extra steps and spectral calculations.
- H4: a curvature advantage may disappear for nonlinear neural training; implicit methods may be more suitable for strongly stiff flow.

Objectives are deterministic full-batch losses, not minibatch updates. The state is the trainable parameter vector, not a Neural ODE hidden state. The comparison is integration at a common flow horizon, not a contest to find a global minimum.

中文：必须区分稳定性（不出现数值放大）、准确性（与精确梯度流尽可能接近）和计算效率（达到目标精度所需工作量）。比较统一连续时间终点，不能只比较损失下降速度。

## 3. Related Work / 相关论文与方法

- Hairer, Nørsett and Wanner [1,2] provide the classical analysis of absolute stability and stiff integration; this motivates both a spectral step-size cap and implicit baselines.
- Dormand and Prince [3] derive embedded Runge–Kutta pairs. RK45 is a higher-order adaptive explicit baseline.
- Chen et al. [4] use adaptive ODE solvers to evolve neural hidden states; here we instead integrate parameter-space gradient dynamics.
- Pearlmutter [5] develops efficient Hessian-vector products. This motivates future matrix-free spectral diagnostics, but the experiments here compute exact small dense Hessians.
- Cohen et al. [6] observe neural full-batch gradient descent near the edge of stability. Their results motivate measuring signed curvature and do not establish superiority of a monotonically decreasing flow integrator.

中文：本文将经典数值积分、神经网络曲率诊断与控制实验结合。隐式 Radau 作为刚性积分对照组是扩展研究的关键；没有通过文献证明本文方法具有原创性。

## 4. Mathematical Foundation / 完整数学推导

### 4.1 Definitions, notation and energy identity

Let $\theta\in\mathbb R^d$ be a column vector, $L(\theta)$ a smooth loss, $g=\nabla L\in\mathbb R^d$ and $H=\nabla^2 L\in\mathbb R^{d\times d}$. Let $h$ denote an integration step and $T$ the common terminal time. The gradient-flow ODE and its chain-rule identity are

$$
\dot\theta(t)=-g(\theta(t)),\qquad\theta(0)=\theta_0,
$$

$$
\begin{aligned}
\frac{dL(\theta(t))}{dt}
&=\sum_{j=1}^{d}\frac{\partial L}{\partial\theta_j}\frac{d\theta_j}{dt}\\
&=-\sum_{j=1}^{d}\left(\frac{\partial L}{\partial\theta_j}\right)^2\\
&=-g^Tg=-\lVert g\rVert_2^2\leq0.
\end{aligned}
$$

Energy decreases along exact flow, but nonconvex global convergence does not follow. By differentiating once more,

$$
\ddot\theta_i=-\sum_j\frac{\partial g_i}{\partial\theta_j}\dot\theta_j
=\sum_j H_{ij}g_j,
$$

$$
\theta(t+h)=\theta(t)-hg+\frac{h^2}{2}Hg+O(h^3).
$$

Dropping the second-order term produces forward Euler, the full-batch gradient-descent update.

### 4.2 Stiff quadratic: exact solution and stability proof

For $L(\theta)=\frac12\theta^TA\theta$ with $A=A^T\succ0$, $g=A\theta$ and $H=A$. Orthogonally diagonalize $A=Q\Lambda Q^T$ and put $z=Q^T\theta$. Then

$$
\dot z=-\Lambda z,\qquad z_i(t)=z_i(0)e^{-\lambda_i t}.
$$

Euler produces $z_{i,k+1}=(1-h\lambda_i)z_{i,k}$. Since $\lambda_i>0$,

$$
|1-h\lambda_i|<1
\iff -1<1-h\lambda_i<1
\iff 0<h\lambda_i<2.
$$

Thus every positive mode contracts if and only if $0<h<2/\lambda_{\max}$. Condition number $\kappa=\lambda_{\max}/\lambda_{\min}$ is a stiffness indicator for this linear problem, not a valid positive-definite condition number for an indefinite neural Hessian.

The accepted two-half-Euler update instead has amplification $(1-h\lambda_i/2)^2$, whose strict contraction interval is $0<h\lambda_i<4$. The proposed cap protects the more restrictive full-step estimator also. For a nonlinear loss, the current Hessian only describes a frozen linearization. It is not a bound on the entire trial path and cannot stop true negative-curvature expansion.

**Worked calculation:** With $\lambda=1000$ and $h=0.01$, the full-step multiplier is $1-10=-9$; the exact multiplier is $e^{-10}\approx0.0000454$. Using the cap $h=1.8/1000=0.0018$, the full-step multiplier is $-0.8$, and the accepted two-half multiplier is $(1-0.9)^2=0.01$. Both decay in magnitude, but their values differ from $e^{-1.8}\approx0.1653$; stability does not prove accuracy.

### 4.3 Local error estimator and conditional descent

Define one full step and two half steps:

$$
\theta_F=\theta-hg,\quad
\theta_M=\theta-\frac h2g,\quad
\theta_D=\theta_M-\frac h2g(\theta_M).
$$

For sufficiently smooth $L$,

$$
g(\theta_M)=g-\frac h2Hg+O(h^2),
$$

$$
\theta_D=\theta-hg+\frac{h^2}{4}Hg+O(h^3),
$$

$$
\theta_D-\theta_F=\frac{h^2}{4}Hg+O(h^3),\qquad
\theta(t+h)-\theta_D=\frac{h^2}{4}Hg+O(h^3).
$$

Hence the full-vs-half difference estimates the leading local state defect of the accepted first-order method. It does not guarantee that accumulated error is small.

If $\lVert H(\theta-shg)\rVert_2\leq M$ for the entire segment $0\leq s\leq1$, Taylor's integral remainder yields

$$
L(\theta-hg)\le L(\theta)-h\lVert g\rVert^2+\frac{Mh^2}{2}\lVert g\rVert^2.
$$

The loss decreases for nonzero $g$ and $0<h<2/M$. This bound requires path-wise curvature: a cap based on $H(\theta)$ alone is insufficient. The implemented objective test checks accepted losses to numerical tolerance.

### 4.4 Exact neural-network Hessian: all terms

For input vector $x_i\in\mathbb R^9$ (8 PCA components and one bias coordinate), hidden unit $j=1,\ldots,6$ has weights $w_j\in\mathbb R^9$ and output weight $a_j\in\mathbb R$. The scalar output bias is $b$.

$$
u_{ij}=\tanh(w_j^Tx_i),\quad q_{ij}=1-u_{ij}^2,\quad
f_i=b+\sum_{j=1}^6 a_j u_{ij},\quad s_i=\sigma(f_i).
$$

There are $d=6(9+1)+1=61$ parameters. Binary labels $y_i$ equal 0 for digit 3 and 1 for digit 8. The regularized full-batch BCE loss is

$$
L(\theta)=\frac1n\sum_{i=1}^n[\log(1+e^{f_i})-y_i f_i]+\frac\beta2\theta^T\theta,\qquad\beta=0.01.
$$

The derivative of the sample loss with respect to its logit is $r_i=s_i-y_i$, and $\partial r_i/\partial f_i=s_i(1-s_i)$. Let $J_i=\nabla f_i^T$ be a row Jacobian and $B_i=\nabla^2 f_i$. Component derivatives are

$$
\frac{\partial f_i}{\partial w_j}=a_j q_{ij} x_i,
\quad
\frac{\partial f_i}{\partial a_j}=u_{ij},
\quad
\frac{\partial f_i}{\partial b}=1.
$$

As $\nabla_{w_j} q_{ij}=-2u_{ij}q_{ij}x_i$, the nonzero second-derivative blocks of $B_i$ are

$$
\frac{\partial^2 f_i}{\partial w_j\partial w_j^T}
=-2a_j u_{ij}q_{ij}x_i x_i^T,
$$

$$
\frac{\partial^2 f_i}{\partial w_j\partial a_j}=q_{ij}x_i,
\qquad
\frac{\partial^2 f_i}{\partial a_j\partial w_j^T}=q_{ij}x_i^T.
$$

Cross-unit blocks and output-bias second derivatives vanish. The chain and product rules give

$$
g_m=\frac1n\sum_i r_i (J_i)_m+\beta\theta_m,
$$

$$
\begin{aligned}
H_{m\ell}
&=\frac1n\sum_i
\left[\frac{\partial r_i}{\partial\theta_\ell}(J_i)_m
+r_i\frac{\partial (J_i)_m}{\partial\theta_\ell}\right]+\beta\delta_{m\ell}\\
&=\frac1n\sum_i
\left[s_i(1-s_i)(J_i)_\ell(J_i)_m+r_i(B_i)_{m\ell}\right]
+\beta\delta_{m\ell}.
\end{aligned}
$$

$$
\boxed{H=\frac1n\sum_i[s_i(1-s_i)J_i^TJ_i+r_iB_i]+\beta I.}
$$

The first term is positive semidefinite while the second is generally indefinite. Omitting the residual-weighted term would change the experiment to a generalized Gauss–Newton approximation; it is included here.

**Example:** One scalar input $x=2$, one hidden weight $w=0$, output weight $a=1$, output bias $b=0$, label $y=1$. Then $u=0,q=1,s=0.5,r=-0.5,J=(2,0,1)$. For ordered parameters $(w,a,b)$, $B_{wa}=B_{aw}=2$ and all other Hessian entries of the logit are zero. With $\beta=.01$,

$$
H=0.25\begin{bmatrix}4&0&2\\0&0&0\\2&0&1\end{bmatrix}
-0.5\begin{bmatrix}0&2&0\\2&0&0\\0&0&0\end{bmatrix}+.01I
=\begin{bmatrix}1.01&-1&.5\\-1&.01&0\\.5&0&.26\end{bmatrix}.
$$

This exhibits the mixed residual curvature even though the activation is locally linear at zero.

中文：首先从 BCE 的 logit 求导得到残差，再使用链式法则计算输出 Jacobian，最后采用乘积法则生成 Hessian 的两项。第一项为半正定的 Gauss–Newton 型矩阵，第二项可能引入负曲率。上述解析 Hessian 已通过中心有限差分检查。

The [complete original mathematics appendix](../MATHEMATICS.md) supplies further proofs, numerical examples, derivations with intermediate calculations, symbol explanations and HVP formulas.

## 5. Methodology / 算法设计

At the current parameter state, obtain the exact spectral norm of the symmetric Hessian:

$$
\rho(H)=\max_i |\lambda_i(H)|,\qquad
h_{cap}=\frac{1.8}{\max(\rho(H),10^{-12})}.
$$

The hybrid trial step is $h=\min(h_{proposal},h_{cap},0.5,T-t)$. Form $\theta_F$ and $\theta_D$ as above; define the normalized RMS indicator

$$
E=\sqrt{\frac1d\sum_i\left(
\frac{(\theta_D-\theta_F)_i}{\tau_a+\tau_r\max(|\theta_i|,|(\theta_D)_i|)}
\right)^2}.
$$

Accept the two-half state only if $E\le1$ and its loss is finite and nonincreasing up to $10^{-12}$. Propose the next step via $h\cdot\mathrm{clip}(0.9\max(E,10^{-16})^{-1/2},0.2,2)$, with additional shrinkage on rejection. The controller exponent derives from the $O(h^2)$ local defect. The initial proposal is 0.2. The five-step refresh variant holds the most recent cap for five accepted steps; it is a heuristic rather than a current-state stability certificate.

| Method | Integration formula | Error controller | Curvature |
|---|---|---|---|
| Fixed Euler 0.01 | Euler | No | No |
| Curvature only | Euler | No | Exact every accepted step |
| Error only | Two half Euler steps | Yes | No |
| Hybrid | Two half Euler steps | Yes | Exact every accepted step |
| Refresh 5 | Two half Euler steps | Yes | Refresh every 5 accepted steps |
| RK45 | Embedded Runge–Kutta | Yes | No |
| Radau | Implicit Radau IIA | Yes | Analytic ODE Jacobian $-H$ |

The first five use the exact original implementation [study.py](../study.py). Radau solves the stiff ODE with a supplied dense Jacobian; it is not the proposed hybrid algorithm. SciPy's implementation additionally reports LU factorizations, which are recorded separately from Hessian calls.

## 6. Experimental Setup / 数据、超参数和随机种子

| Setting | Quadratic sweep | Real neural classification |
|---|---|---|
| Dataset | 10 eigenvalues geometrically spaced from 1 to $\kappa$ | scikit-learn digits, 3 vs 8, 357 images |
| Parameters | 10 | 61 (6 tanh hidden units) |
| Repetitions | Deterministic, one each $\kappa=10,100,1000$ | Five stratified split/initialization seeds 0–4 per condition |
| Train/test | Not applicable | 267 train / 90 holdout per seed |
| Preprocessing | Identity coordinates | Train-only 8-component PCA whitening; first component multiplied by 1 or 10 |
| Initialization | All ones | Normal std 0.3, output bias zero; inverse first-weight scaling matches initial logits |
| Objective | Half quadratic | BCE + L2, coefficient 0.01 on all parameters |
| Terminal time | 2 | 4 |

Changing feature scaling changes parameterization and the effective regularization on the reparameterized function; it is a controlled curvature **stress test**, not a pure condition-number intervention keeping the entire objective invariant. Within each condition and seed, every solver shares data and initialization. The digits holdout is internal to the bundled dataset, not a new external test corpus. No holdout data are used for fitting PCA or the objective.

Default relative tolerance $10^{-3}$ with absolute tolerance $10^{-6}$; sweep relative tolerance $10^{-2},10^{-3},10^{-4}$ and set absolute tolerance to 0.001 times relative. Fixed and curvature-only Euler appear only at default tolerance because they do not use it. In all adaptive methods maximum step is 0.5. Reference: analytic quadratic solution; nonlinear DOP853 with rtol $10^{-12}$, atol $10^{-14}$ and max step 0.0125, cross-checked against rtol $10^{-11}$, atol $10^{-13}$, max step 0.025 at 101 times. Largest observed norm difference: 2.146e-12, not a formal error certificate.

**Metrics.** Endpoint error is $\lVert\theta_{num}(T)-\theta_{ref}(T)\rVert_2$ and reported only for completed integrations. Report completion, accepted/rejected steps, gradient calls $N_g$, dense Hessian calls $N_H$, loss calls (candidate checks), LU factorizations for Radau, elapsed time and test BCE/accuracy. Rejection counts are unavailable for SciPy solvers. The illustrative work proxy $W_c=N_g+cN_H$ excludes LU, eigensolvers and differing gradient/Hessian costs; $c=4$ is a sensitivity convention, not a hardware cost measurement. Wall time excludes setup, reference integration and some postprocessing; it is descriptive, not a rigorous benchmark.

**Reproduction:** Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, Matplotlib 3.10.8. CPU only, float64. From this extension directory:

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v test_experiment.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiment.py
```

All three extension test groups passed, including central finite-difference gradients and Hessians for the two neural conditions, Hessian symmetry, quadratic convergence, preprocessing consistency and reference verification. The earlier optional PyTorch verification script is available in the parent project; PyTorch is not installed in the execution environment and was not run.

## 7. Results / 实际运行产生的实验结果

**221 additional runs, 220 complete; one fixed Euler run failed at $\kappa=1000$.** Results below come from the saved [per-run metrics](results/metrics.csv) and [machine-readable summary](results/summary.json). For neural tasks, means span all five matched seeds; failed runs have no terminal error. The previous pilot ran 121 trials, 120 completed; it is retained separately rather than pooled with these different conditions.

Default tolerance comparison (mean counts and errors; — means unavailable or inapplicable).

| Task | Method | Completed | Endpoint error | Gradient | Hessian | Rejected | LU | Test acc. |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Quadratic κ=10 | Euler .01 | 1/1 | 2.208e-03 | 200.0 | 0.0 | 0.0 | — | — |
| Quadratic κ=10 | Curvature only | 1/1 | 7.884e-02 | 12.0 | 12.0 | 0.0 | — | — |
| Quadratic κ=10 | Error only | 1/1 | 1.888e-03 | 286.0 | 0.0 | 2.0 | — | — |
| Quadratic κ=10 | Hybrid | 1/1 | 1.888e-03 | 286.0 | 141.0 | 2.0 | — | — |
| Quadratic κ=10 | Refresh 5 | 1/1 | 1.888e-03 | 286.0 | 29.0 | 2.0 | — | — |
| Quadratic κ=10 | RK45 | 1/1 | 8.962e-07 | 92.0 | 0.0 | — | — | — |
| Quadratic κ=10 | Radau | 1/1 | 5.461e-08 | 135.0 | 1.0 | — | 14.0 | — |
| Quadratic κ=100 | Euler .01 | 1/1 | 1.702e-03 | 200.0 | 0.0 | 0.0 | — | — |
| Quadratic κ=100 | Curvature only | 1/1 | 3.059e-03 | 112.0 | 112.0 | 0.0 | — | — |
| Quadratic κ=100 | Error only | 1/1 | 1.601e-03 | 502.0 | 0.0 | 4.0 | — | — |
| Quadratic κ=100 | Hybrid | 1/1 | 1.161e-03 | 536.0 | 266.0 | 2.0 | — | — |
| Quadratic κ=100 | Refresh 5 | 1/1 | 1.161e-03 | 536.0 | 54.0 | 2.0 | — | — |
| Quadratic κ=100 | RK45 | 1/1 | 3.071e-07 | 482.0 | 0.0 | — | — | — |
| Quadratic κ=100 | Radau | 1/1 | 6.588e-08 | 260.0 | 2.0 | — | 32.0 | — |
| Quadratic κ=1000 | Euler .01 | 0/1 | — | 7.0 | 0.0 | 0.0 | — | — |
| Quadratic κ=1000 | Curvature only | 1/1 | 2.683e-04 | 1112.0 | 1112.0 | 0.0 | — | — |
| Quadratic κ=1000 | Error only | 1/1 | 7.282e-04 | 1094.0 | 0.0 | 67.0 | — | — |
| Quadratic κ=1000 | Hybrid | 1/1 | 1.312e-04 | 2504.0 | 1250.0 | 2.0 | — | — |
| Quadratic κ=1000 | Refresh 5 | 1/1 | 1.312e-04 | 2504.0 | 250.0 | 2.0 | — | — |
| Quadratic κ=1000 | RK45 | 1/1 | 2.418e-06 | 4118.0 | 0.0 | — | — | — |
| Quadratic κ=1000 | Radau | 1/1 | 6.292e-08 | 392.0 | 2.0 | — | 56.0 | — |
| Digits ×1 | Euler .01 | 5/5 | 9.083e-04 | 400.0 | 0.0 | 0.0 | — | 94.22% |
| Digits ×1 | Curvature only | 5/5 | 4.605e-02 | 8.0 | 8.0 | 0.0 | — | 93.78% |
| Digits ×1 | Error only | 5/5 | 6.950e-03 | 69.2 | 0.0 | 5.8 | — | 94.22% |
| Digits ×1 | Hybrid | 5/5 | 6.950e-03 | 69.2 | 28.8 | 5.8 | — | 94.22% |
| Digits ×1 | Refresh 5 | 5/5 | 6.950e-03 | 69.2 | 6.2 | 5.8 | — | 94.22% |
| Digits ×1 | RK45 | 5/5 | 5.992e-08 | 56.0 | 0.0 | — | — | 94.22% |
| Digits ×1 | Radau | 5/5 | 3.115e-07 | 69.2 | 1.0 | — | 19.2 | 94.22% |
| Digits ×10 | Euler .01 | 5/5 | 1.657e-03 | 400.0 | 0.0 | 0.0 | — | 94.00% |
| Digits ×10 | Curvature only | 5/5 | 1.630e-01 | 9.0 | 9.0 | 0.0 | — | 93.78% |
| Digits ×10 | Error only | 5/5 | 7.962e-03 | 93.2 | 0.0 | 4.2 | — | 94.00% |
| Digits ×10 | Hybrid | 5/5 | 7.962e-03 | 93.2 | 42.4 | 4.2 | — | 94.00% |
| Digits ×10 | Refresh 5 | 5/5 | 7.962e-03 | 93.2 | 9.0 | 4.2 | — | 94.00% |
| Digits ×10 | RK45 | 5/5 | 3.792e-04 | 69.2 | 0.0 | — | — | 94.00% |
| Digits ×10 | Radau | 5/5 | 7.633e-05 | 110.4 | 4.0 | — | 28.4 | 94.00% |

![Executed work and accuracy curves](results/work_accuracy.png)

**Figure 1.** Actual work–accuracy curves across three tolerances; left: stiff quadratic, middle: ordinary digits, right: rescaled digits. Axes use logarithmic scales and different vertical ranges across tasks. Lower-left is better within a panel. The x-axis is an illustrative proxy, not elapsed time; LU work is omitted.

**Quadratic κ=1000:** The hybrid reduces rejection count by $(67-2)/67=97.01\%$ and endpoint error by $(7.2824-1.3122)/7.2824=81.98\%$. However, it uses about 2.29 times as many gradients. The fixed Euler step of .01 exceeds the full-step stability bound .002 and failed after six accepted steps. Radau has substantially better endpoint error at this tolerance. The strong result is a trade-off between fewer rejections and more accepted steps, not a wall-clock speedup.

**Neural data:** Mean maximum initial Hessian eigenvalues rise from 0.489 to 7.045 under feature rescaling; mean minimum eigenvalues are -0.362 and -4.303 respectively, confirming indefinite curvature. At default tolerance, the hybrid and error-only methods have identical mean endpoint errors and gradient counts. Error standard deviations are 0.001347 (scale 1) and 0.001270 (scale 10) across five seeds for both. Hybrid mean holdout accuracies rise from a matched initial 54.22% to 94.22% and 94.00%; they match the reference and error-only values, and thus do **not** establish a gain from curvature. The score is reported as a descriptive diagnostic, not evidence of a better classifier architecture.

中文：刚性条件越强，谱约束能够减少试探失败，但保守限制可能产生更多接受步。真实手写数字实验中，曲率增加并不代表控制器会触发曲率上限；默认容限下未发现额外优势。

## 8. Ablation Study / 消融实验

### 8.1 Remove the cap, remove accuracy control, reduce refresh frequency

Error-only and hybrid use the same update and acceptance criteria, allowing isolation of the curvature cap. Curvature-only changes the accepted formula to single Euler; it is a diagnostic baseline, not a matched one-component removal. At κ=1000, the no-error-control method reached the endpoint but had 2.683e-4 error compared to 1.312e-4 for hybrid. Refresh every fifth accepted step uses 250 vs 1250 Hessian evaluations, an 80% reduction with identical endpoint for constant Hessian. In nonlinear conditions, stale curvature can change the path; matching endpoint values do not certify stability.

### 8.2 Tolerance ablation

| Task | rtol | Error-only endpoint | Hybrid endpoint | Error-only gradients | Hybrid gradients | Hybrid Hessians |
|---|---:|---:|---:|---:|---:|---:|
| quadratic 1000 | 1e-02 | 7.111e-04 | 1.332e-04 | 1054.0 | 2282.0 | 1139.0 |
| quadratic 1000 | 1e-03 | 7.282e-04 | 1.312e-04 | 1094.0 | 2504.0 | 1250.0 |
| quadratic 1000 | 1e-04 | 4.998e-04 | 1.251e-04 | 2132.0 | 3446.0 | 1720.0 |
| digits 1 | 1e-02 | 1.899e-02 | 1.899e-02 | 21.2 | 21.2 | 10.2 |
| digits 1 | 1e-03 | 6.950e-03 | 6.950e-03 | 69.2 | 69.2 | 28.8 |
| digits 1 | 1e-04 | 2.198e-03 | 2.198e-03 | 206.8 | 206.8 | 91.6 |
| digits 10 | 1e-02 | 1.633e-02 | 1.633e-02 | 38.8 | 38.8 | 17.0 |
| digits 10 | 1e-03 | 7.962e-03 | 7.962e-03 | 93.2 | 93.2 | 42.4 |
| digits 10 | 1e-04 | 2.660e-03 | 2.660e-03 | 275.6 | 275.6 | 129.0 |

The three tolerance points are shown in Figure 1 alongside RK45 and Radau. In the strongly stiff quadratic, the hybrid error plateaus near 1.3e-4 over this tolerance range because the curvature cap dominates the step size across much of the interval. In digits, tightening local error tolerance improves endpoint error in these runs, but is not guaranteed to do so monotonically in general.

### 8.3 Cost sensitivity

At κ=1000 and rtol 0.001,

$$
W_c(\mathrm{error\ only})=1094,
\quad W_c(\mathrm{hybrid})=2504+1250c,
\quad W_c(\mathrm{refresh\ 5})=2504+250c.
$$

At $c=4$, these proxies are 1094, 7504 and 3504, respectively; the hybrid has higher work for every nonnegative $c$ at this nominal tolerance. This does not compare methods at matched endpoint accuracy. The full curves provide more information; Radau has $392+2c$ plus separate work for 56 LU factorizations. We cannot conclude hardware superiority based on this proxy. In digits the cap adds work without endpoint-error improvement at the default tolerance.

## 9. Discussion / 实验解释与局限性

- The frozen-Hessian argument is exact for positive-definite quadratics, but local nonlinear spectra do not guarantee segment-wise descent or global flow accuracy. Negative curvature is a property of the underlying nonlinear dynamics, not necessarily a discretization fault.
- The accepted two-half-step method is only first-order accurate globally. Its conservative full-step stability cap can unnecessarily constrain stiff modes that have decayed. In strongly stiff problems, an implicit solver is a defensible baseline and performed strongly here.
- The real-data network is deliberately tiny, only 61 parameters; it is not MNIST, a Transformer, a Neural ODE or a large deep model. The controlled feature-rescaling stress test changes both parametrization and effective regularization.
- Five matched seeds are useful descriptive repetitions, not a powered significance test. Same nominal tolerance does not ensure same global error. Test accuracy is coarse at 90 examples per split; paired intervals, larger datasets and external evaluation would be required for predictive-performance claims.
- Dense Hessian evaluation and eigendecomposition do not scale well. Work-proxy weights are arbitrary and leave out important operations. Recorded wall times are single-run descriptive measurements, affected by caching and scheduling. Peak memory and GPU performance were not measured.
- A stronger future study should compare a matrix-free Lanczos/HVP cap, multiple refresh policies, verified spectral bounds, higher-order adaptive integrators and calibrated matched-error budgets. A power or Ritz estimate is generally not a certified bound on the spectral norm. Evaluate against exact spectra on small tasks before studying MNIST or Transformer objectives. These are proposed, not executed.

中文：本文证据支持条件性稳定收益，而非普遍加速；当前点谱估计和有限测试数据都限制了研究结论。下一步应以 HVP/Lanczos 替换稠密 Hessian，并进行匹配积分精度、内存和计算时间的对照试验。

## 10. Conclusion / 研究结论

The mathematical analysis motivates a conservative Hessian cap for explicit Euler integration. The additional experiments confirm a large reduction in rejected trials for strongly stiff quadratics, with lower endpoint error but higher work at the default tolerance. Five-step refresh removes much redundant diagnostic work where curvature is constant. In the tested real neural classification problem, the cap provides no measured default-tolerance trajectory advantage, while RK45 and Radau offer different accuracy–cost trade-offs. The evidence justifies further investigation of selective, matrix-free curvature diagnostics; it does not show a general-purpose training-speed or generalization benefit.

中文：Hessian 曲率信息可以作为稳定性诊断，但必须同时报告误差与计算代价。真实数据实验未证明该方法具有普遍优势；完整记录负面结果也是科研训练的重要部分。

## 11. References / 学术参考文献

1. Hairer, E., Nørsett, S. P., and Wanner, G. (1993). *Solving Ordinary Differential Equations I: Nonstiff Problems*. Springer. https://doi.org/10.1007/978-3-540-78862-1
2. Hairer, E., and Wanner, G. (1996). *Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems*. 2nd ed. Springer. https://doi.org/10.1007/978-3-642-05221-7
3. Dormand, J. R., and Prince, P. J. (1980). A family of embedded Runge–Kutta formulae. *J. Comput. Appl. Math.*, 6(1), 19–26. https://doi.org/10.1016/0771-050X(80)90013-3
4. Chen, R. T. Q., Rubanova, Y., Bettencourt, J., and Duvenaud, D. K. (2018). Neural Ordinary Differential Equations. *NeurIPS*. https://arxiv.org/abs/1806.07366
5. Pearlmutter, B. A. (1994). Fast exact multiplication by the Hessian. *Neural Computation*, 6(1), 147–160. https://doi.org/10.1162/neco.1994.6.1.147
6. Cohen, J. M., Kaur, S., Li, Y., Kolter, J. Z., and Talwalkar, A. (2021). Gradient descent on neural networks typically occurs at the edge of stability. *ICLR*. https://arxiv.org/abs/2103.00065
7. SciPy documentation. `solve_ivp`, including RK45, DOP853 and Radau. https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html
8. scikit-learn documentation. `load_digits` (UCI Optical Recognition of Handwritten Digits subset). https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html

**Supporting files:** [original mathematical appendix](../MATHEMATICS.md), [experiment code](experiment.py), [tests](test_experiment.py), [pinned environment](requirements.txt), [per-run results](results/metrics.csv), [summary](results/summary.json), and [work–accuracy plot](results/work_accuracy.png).
