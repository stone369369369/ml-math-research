# Hessian-Aware Adaptive Integration for Continuous-Time Neural Optimization

## 基于 Hessian 曲率感知的连续时间神经网络自适应优化

**Research question:** Can local Hessian spectral information improve the numerical stability and accuracy–cost trade-off of integrating deterministic neural-network gradient flow?

**研究问题：** 局部 Hessian 谱信息能否改善神经网络确定性梯度流的数值稳定性，以及计算成本与积分精度之间的关系？


> **Expanded research manuscript (11 requested sections):** [Real-data neural classifier, stiff quadratic sweep, Radau baseline, mathematics, results and ablation study](extension/README.md). The extension reports 221 additional executed runs (220 completed), including five-seed handwritten-digit classification and three tolerance levels. The original pilot below is retained as a separate experiment; its findings are not pooled with the extension.

> **Matrix-free Krylov extension (360 executed runs):** [HVP spectral estimation, mathematical proofs, three worked examples, cost–accuracy analysis, and underestimation audit](matrix-free-extension/README.md). This is a separate stage; prior results remain unchanged.

**Status:** Reproducible exploratory research pilot, not a peer-reviewed paper or a claim of a new state-of-the-art optimizer. Executed NumPy experiments and finite-difference tests are distinguished from the optional PyTorch and proposed large-model experiments.

## Abstract

Gradient descent can be viewed as an explicit Euler discretization of a continuous gradient-flow ODE. In a sharply curved direction, an excessively large Euler step may amplify perturbations rather than attenuate them. We investigate a hybrid integrator that combines a Hessian spectral step-size cap, Euler step doubling for local-error estimation, and an objective-decrease check. We derive its frozen-quadratic stability condition, local truncation error, and a conditional descent guarantee based on segment-wise smoothness. A controlled CPU pilot compares fixed Euler, curvature-only Euler, error-only adaptive integration, the hybrid integrator, a five-step curvature-refresh ablation, and RK45 on a stiff quadratic, synthetic logistic regression, and a four-parameter tanh network. Of 121 runs, 120 reached the prescribed final time. On the quadratic, the hybrid reduced rejected trials from 36 to 2 and terminal parameter error from 0.001615 to 0.000644 relative to error-only integration, but increased gradient evaluations from 454 to 570 and required 283 Hessian evaluations. In the neural example, the curvature cap did not change the accepted trajectory. RK45 delivered lower terminal error at the nominal tolerance on all three tasks. These results support a conditional stability benefit, but not a general computational-efficiency advantage.

**摘要：** 梯度下降可以视为连续梯度流常微分方程的显式 Euler 离散化。在高曲率方向，过大的积分步长可能放大扰动而非使其衰减。本研究结合 Hessian 谱步长上限、Euler 步长二分局部误差估计，以及损失下降检查，推导定常二次系统的稳定条件、局部截断误差和基于路径光滑性的条件下降保证。CPU 实验使用刚性二次函数、合成逻辑回归和四参数 tanh 网络，对比六类积分策略。121 次运行中有 120 次到达指定终止时间。刚性二次模型中，混合方法将拒绝次数由 36 次降为 2 次，终点参数误差由 0.001615 降为 0.000644，但梯度计算增加，并需要额外 Hessian 计算。在 tanh 网络中，曲率限制没有改变结果；RK45 在三个任务中均获得更小的终点误差。因此，本研究支持有条件的稳定性收益，尚不支持普遍计算加速的结论。

**Keywords / 关键词:** gradient flow, Hessian spectrum, stiff ODE, adaptive Euler, local truncation error, neural optimization, curvature diagnostics.

## Introduction

Training a smooth model involves a parameter vector $\theta\in\mathbb{R}^d$ and an empirical objective $L(\theta)$. Full-batch gradient descent repeatedly moves against its gradient. In continuous time, that motion is described by an autonomous differential equation. This formulation separates the ideal optimization dynamics from their numerical approximation. A numerical method may fail because its steps are unstable even when the exact flow is stable.

本研究把训练参数的连续优化过程与数值离散方法区分开。积分器需要同时满足稳定性、精度和计算成本要求。仅仅快速降低损失，并不意味着能够准确逼近给定时间内的梯度流。

Research hypotheses / 研究假设:

- **H1 (stability):** A curvature cap should prevent amplification in positive-curvature eigenmodes of a frozen quadratic and may reduce rejected trials in stiff problems.
- **H2 (accuracy):** Combining spectral information with local-error estimation may reduce terminal trajectory error at a matched nominal tolerance.
- **H3 (efficiency):** Any reduction in rejected steps must compensate for Hessian computation; the hybrid need not be more efficient than error-only or higher-order integration.
- **H4 (refresh):** Reusing curvature estimates for several accepted steps may reduce diagnostic evaluations, but stale values are not certificates of current curvature.

本项目与 Neural ODE 的连续时间思想相关，但这里的状态是训练参数而非隐藏层激活；不训练 Neural ODE 模型，也不声称得到 Transformer 实验结果。

## Related Work

1. Numerical ODE theory formalizes absolute stability, stiffness, local error control and adaptive explicit/implicit integration (Hairer, Nørsett and Wanner, 1993). The present work applies these classical principles to parameter gradient flow.
2. Dormand and Prince (1980) developed embedded Runge–Kutta formulas; the RK45 implementation in SciPy provides an established error-controlled baseline.
3. Chen et al. (2018) introduced neural ODE models using continuous hidden-state dynamics and adaptive ODE solvers. Our state equation instead describes the dynamics of optimization parameters.
4. Pearlmutter (1994) showed how to evaluate Hessian-vector products without materializing a dense Hessian, motivating a possible matrix-free extension.
5. Cohen et al. (2021) empirically observed an edge-of-stability regime for full-batch gradient descent. Their evidence highlights the relationship between largest positive curvature and step size, but does not establish that a strict monotone-flow integrator improves generalization.

相关研究包括经典常微分方程绝对稳定性、嵌入式 Runge–Kutta 求解器、Neural ODE、Hessian-vector product 和神经网络梯度下降的 Edge of Stability。本文实验为基础性复现与受控探索，组合这些思路不等于证明全新算法。

## Mathematical Foundation

The full ten-standard mathematical treatment is in [MATHEMATICS.md](MATHEMATICS.md), including step-by-step derivations, intermediate calculations, proofs, three worked ML/DL examples and code correspondence.

### Definitions and symbols / 数学定义与符号

| Symbol | English | 中文 |
|---|---|---|
| $\theta(t)$ | Parameter state at flow time $t$ | 连续时间参数向量 |
| $L(\theta)$ | Differentiable empirical objective | 可微损失函数 |
| $g(\theta)=\nabla L(\theta)$ | Column gradient | 梯度列向量 |
| $H(\theta)=\nabla^2L(\theta)$ | Hessian matrix | Hessian 二阶导数矩阵 |
| $\lambda_i$ | Eigenvalues of the symmetric Hessian | Hessian 特征值 |
| $\rho(H)=\max_i\lvert\lambda_i\rvert$ | Spectral norm for symmetric $H$ | Hessian 谱范数 |
| $h$ | Trial integration step | 积分试探步长 |
| $\gamma$ | Curvature safety constant | 曲率安全系数 |
| $T$ | Common final flow time | 统一终止时间 |
| $\tau_a,\tau_r$ | Absolute and relative error tolerances | 绝对与相对误差容限 |
| $E$ | Scaled local-error indicator | 归一化局部误差指标 |

The exact gradient-flow equation is

$$
\frac{d\theta}{dt}=-g(\theta),\qquad \theta(0)=\theta_0.
$$

Its energy identity is

$$
\frac{dL(\theta(t))}{dt}
=g(\theta(t))^T\frac{d\theta}{dt}
=-\lVert g(\theta(t))\rVert_2^2\leq 0.
$$

For a positive-definite quadratic $L(\theta)=\frac12\theta^TA\theta$, the mode-wise Euler amplification factors are $1-h\lambda_i$. Contractivity holds when

$$
0<h<\frac{2}{\lambda_{\max}(A)}.
$$

This is a strict statement for fixed positive-definite quadratics (and a frozen linearized model), not a global stability guarantee for nonlinear neural objectives. Negative-curvature modes can grow in the exact flow as well.

## Methodology

### Hessian-aware step selection / 曲率感知步长选择

At a current state, compute the symmetric Hessian spectrum exactly for small problems and use

$$
h_{\mathrm{cap}}=\frac{\gamma}{\max(\rho(H),10^{-12})},\qquad \gamma=1.8.
$$

The trial is $h=\min(h_{\mathrm{proposed}},h_{\mathrm{cap}},0.5,T-t)$. The cap includes the magnitude of negative eigenvalues as a conservative local curvature scale. This does **not** make negative directions contractive. The optional stale variant refreshes after every five accepted steps.

### Local error estimate / 局部误差估计

For a trial step, share the start gradient and compare one full Euler step with two half steps:

$$
\theta_F=\theta-hg(\theta)
$$

$$
\theta_M=\theta-\frac h2g(\theta),\qquad
\theta_D=\theta_M-\frac h2g(\theta_M).
$$

$$
E=\sqrt{\frac1d\sum_{i=1}^d\left(
\frac{(\theta_D-\theta_F)_i}{\tau_a+\tau_r\max(|\theta_i|,|\theta_{D,i}|)}
\right)^2}.
$$

Accept the two-half-step state only when the error indicator is at most 1, its loss is finite, and $L(\theta_D)\leq L(\theta)+10^{-12}$. Otherwise retry with a smaller step. Because the difference is of order $h^2$, use a controller with exponent $-1/2$:

$$
r=\min(2,\max(0.2,0.9\max(E,10^{-16})^{-1/2})).
$$

Accepted trials propose $h_{\mathrm{next}}=rh$; rejected trials propose $h_{\mathrm{next}}=h\min(0.5,r)$. No Richardson extrapolation is applied. The accepted method remains first order globally.

中文：每次试探共享起始梯度，计算一个全步和两个半步。通过二者差异估计误差，满足误差与损失下降条件才接受。谱上限是局部预测，而误差估计与目标检查用于发现预测失败。

### Algorithm / 算法

1. Initialize $t=0$, $\theta=\theta_0$, proposed step 0.2; compute starting objective.
2. If scheduled, evaluate $H$, compute its spectrum and form the curvature cap.
3. Clip the trial step to the cap, maximum step, and remaining time.
4. Evaluate the start and midpoint gradients, form the full-step and two-half-step states.
5. Compute scaled error and candidate loss; accept or reject; update the step proposal.
6. Repeat until $T$ or the failure guard fires. Record all gradient, Hessian and trial-loss calls.

### Baselines / 对照组

| Method | Step rule | Objective check |
|---|---|---|
| Euler 0.01 | Fixed, clipped at end | No |
| Euler 0.1 | Fixed, clipped at end | No |
| Curvature only | Single Euler step capped by Hessian, max 0.5 | No |
| Error only | Euler step doubling, no Hessian cap | Yes |
| Hybrid | Error control plus curvature cap refreshed each accepted state | Yes |
| Hybrid refresh 5 | Same hybrid, cap refreshed after five accepted steps | Yes |
| RK45 | SciPy Dormand–Prince error control, max step 0.5 | No |

The error-only and hybrid comparisons hold the acceptance check and integration formula fixed, isolating the cap. RK45 is a higher-order reference baseline, not a matched-formula ablation.

## Experimental Setup

**Hardware:** CPU pilot; no GPU, external dataset, or internet download is required. Numerical environment is recorded in [summary.json](results/summary.json).

| Problem | Dataset / objective | Repetitions | Time horizon |
|---|---|---:|---:|
| Stiff quadratic | $A=\mathrm{diag}(1,100)$, initial vector $(1,1)^T$ | 1 deterministic | 3 |
| Logistic regression | 128 synthetic Bernoulli observations, feature scales 1 and 12, L2 coefficient 0.05 | Seeds 0–4 | 3 |
| Tanh regression | 128 evenly spaced inputs in [-2,2], noisy tanh targets, four trainable parameters, L2 coefficient 0.01 | Seeds 0–4 | 6 |

All methods use the same initialization, data and final time within each seed. The nominal default tolerances are relative $10^{-3}$ and absolute $10^{-6}$; the tolerance ablation uses relative $10^{-2}$ and $10^{-4}$ with absolute tolerance one thousandth of relative. The quadratic reference is analytic. The nonlinear reference uses DOP853 with relative tolerance $10^{-12}$, absolute tolerance $10^{-14}$ and maximum step 0.01; a second reference with looser tolerance and maximum step 0.02 agrees within $10^{-8}$ on a shared 101-point grid. This is a numerical cross-check, not a rigorous error certificate.

Metrics / 评价指标:

- Completion at the prescribed $T$; incomplete runs are not assigned misleading terminal errors.
- Terminal Euclidean parameter error $\lVert\theta_{\mathrm{num}}(T)-\theta_{\mathrm{ref}}(T)\rVert_2$.
- Maximum error on each solver's accepted grid (descriptive; the grids differ).
- Accepted and rejected trials, loss increases and total gradient calls $N_g$, dense Hessian calls $N_H$ and candidate-loss calls.
- Illustrative cost proxy $W_4=N_g+4N_H$. A dense Hessian evaluation is not intrinsically four gradient evaluations: the weight 4 is a sensitivity example, not a measured hardware ratio; objective calls and eigendecomposition overhead are not included. Wall time is logged but not treated as a robust benchmark.

### Reproduce / 如何复现

From this directory:

```bash
python -m pip install -r requirements.txt
python study.py
python -m unittest -v test_study.py
# Independent autograd check (optional):
python -m pip install -r requirements-torch.txt
python verify_torch.py
```

The NumPy implementation uses analytic derivatives, stable logistic loss, exact small-matrix eigenvalues and a separate numerical reference. Four numerical test groups passed during the pilot. The PyTorch script independently differentiates the objective and verifies loss, gradient, full Hessian and HVP; it was syntax-checked but not executed in this environment because PyTorch is unavailable.

## Results

Executed results: 121 runs, including tolerance ablations; 120 completed. At default tolerances the table gives completion count, mean gradient and Hessian calls, mean rejected trials and mean terminal error among complete runs. RK45 rejection counts are not exposed by the SciPy interface and are shown as —. Full per-run data is in [metrics.csv](results/metrics.csv). The values are from executed experiments, not hypothetical predictions.

| Problem | Method | Complete | Grad. | Hess. | Reject | Terminal error |
|---|---|---:|---:|---:|---:|---:|
| Quadratic | Euler .01 | 1/1 | 300 | 0 | 0 | 7.462e-4 |
| | Euler .1 | 0/1 | 8 | 0 | 0 | — |
| | Curvature only | 1/1 | 167 | 167 | 0 | 1.340e-3 |
| | Error only | 1/1 | 454 | 0 | 36 | 1.615e-3 |
| | Hybrid | 1/1 | 570 | 283 | 2 | 6.444e-4 |
| | Hybrid refresh 5 | 1/1 | 570 | 57 | 2 | 6.444e-4 |
| | RK45 | 1/1 | 704 | 0 | — | 1.076e-6 |
| Logistic | Euler .01 | 5/5 | 300 | 0 | 0 | 4.325e-5 |
| | Euler .1 | 5/5 | 30 | 0 | 0 | 2.780e-2 |
| | Curvature only | 5/5 | 6.6 | 6.6 | 0 | 1.499 |
| | Error only | 5/5 | 130 | 0 | 13.4 | 1.217e-3 |
| | Hybrid | 5/5 | 153.2 | 66 | 10.6 | 3.314e-4 |
| | Hybrid refresh 5 | 5/5 | 152.8 | 13.6 | 10.6 | 3.328e-4 |
| | RK45 | 5/5 | 150.8 | 0 | — | 3.368e-5 |
| Tanh | Euler .01 | 5/5 | 600 | 0 | 0 | 9.555e-4 |
| | Euler .1 | 5/5 | 60 | 0 | 0 | 1.017e-2 |
| | Curvature only | 5/5 | 12.2 | 12.2 | 0 | 8.468e-2 |
| | Error only | 5/5 | 95.6 | 0 | 2.6 | 4.438e-3 |
| | Hybrid | 5/5 | 95.6 | 45.2 | 2.6 | 4.438e-3 |
| | Hybrid refresh 5 | 5/5 | 95.6 | 9.6 | 2.6 | 4.438e-3 |
| | RK45 | 5/5 | 87.2 | 0 | — | 1.794e-4 |

![Loss and accepted time-step trajectories, seed 0](results/trajectories.png)

**Figure 1.** Numerical flow trajectories and accepted step sizes. The vertical range in the quadratic loss panel is limited to show completed methods; divergent Euler 0.1 is marked as failed. Step-size variation is observable in the lower row.

![Work versus terminal parameter error](results/work_accuracy.png)

**Figure 2.** Work proxy versus mean terminal parameter error, default tolerances (lower left is preferable); incomplete runs omitted. The trade-off is not universally favorable to the hybrid.

The quadratic hybrid reduces rejected trials by 94.44% and endpoint error by approximately 60.1% relative to error-only, but its $W_4$ proxy is 1702 vs 454. It takes more gradient calls even though fewer trials are rejected. Logistic regression mean error falls by about 72.8%, but gradient and Hessian work increases. In the tanh problem both error-controlled methods follow the same steps, so the exact curvature calculations add overhead with no measured benefit.

For logistic regression, the hybrid terminal-error sample standard deviation is 2.174e-4 (error-only 5.511e-4). In the tanh network it is 6.486e-4 for both methods. These are descriptive statistics across five matched seeds; no population-level significance claim is made.

中文结果：刚性二次模型拒绝次数显著下降，但并没有节省总计算工作。逻辑回归中，曲率上限有助于终点精度，但需付出计算代价。tanh 小网络中误差控制器已经限制了步长，因而谱上限没有生效。三个任务的 RK45 终点误差都更小；相同名义容限并不代表相同实际积分误差，因此应结合工作–精度图判断。

## Ablation Study

### Refresh interval / 曲率刷新频率

| Problem | H calls (every step) | H calls (every fifth step) | Error (every step) | Error (every fifth step) |
|---|---:|---:|---:|---:|
| Quadratic | 283 | 57 | 6.444e-4 | 6.444e-4 |
| Logistic | 66.0 | 13.6 | 3.314e-4 | 3.328e-4 |
| Tanh | 45.2 | 9.6 | 4.438e-3 | 4.438e-3 |

The five-step refresh saved about 79.9% of Hessian calls on the constant-Hessian quadratic. In this special case, reuse leaves the numerical trajectory unchanged. Reuse in nonlinear problems is not guaranteed safe because curvature may change between refreshes.

### Tolerance / 误差容限

| Task | Relative tolerance | Error-only error | Hybrid error | Error-only grad. | Hybrid grad. |
|---|---:|---:|---:|---:|---:|
| Quadratic | 1e-2 | 2.009e-3 | 6.517e-4 | 250 | 404 |
| | 1e-3 | 1.615e-3 | 6.444e-4 | 454 | 570 |
| | 1e-4 | 7.609e-4 | 6.389e-4 | 1056 | 1102 |
| Logistic | 1e-2 | 1.009e-3 | 2.127e-4 | 57.6 | 84.8 |
| | 1e-3 | 1.217e-3 | 3.314e-4 | 130 | 153.2 |
| | 1e-4 | 7.275e-4 | 3.865e-4 | 272.4 | 292.0 |
| Tanh | 1e-2 | 9.255e-3 | 9.255e-3 | 44.8 | 44.8 |
| | 1e-3 | 4.438e-3 | 4.438e-3 | 95.6 | 95.6 |
| | 1e-4 | 1.591e-3 | 1.591e-3 | 272.4 | 272.4 |

The error generally decreases under refinement on the tanh network, but is nonmonotone in some logistic runs/averages; local indicators do not guarantee monotone global endpoint error and different step trajectories may cancel errors differently. Curvature-only Euler can also miss the target trajectory badly: logistic error is 1.499, with a mean 3.2 accepted objective increases. This is direct evidence against treating current-point curvature alone as a global descent certificate.

中文：消融实验分别去除谱约束、局部误差控制，以及降低谱计算频率；同时研究三种容限。严格区分局部误差与全局误差，不能因误差容限变小就简单断言终点误差必然单调下降。

## Discussion

### Interpretations and limitations / 解释与研究局限

1. **Local versus global curvature.** The frozen-mode argument is exact only for constant symmetric Hessians. At a changing state, a spectral estimate does not bound all curvature along a proposed step. In nonconvex regions the underlying flow can expand along negative curvature.
2. **Stiffness versus accuracy.** A stable step need not be accurate. An explicit integrator remains restricted by stiff decaying modes even when those modes are nearly zero; the conservative cap can over-constrain the slow modes.
3. **Unmatched actual error.** Solvers at the same nominal tolerances can deliver very different global errors. A serious efficiency comparison requires work–precision curves across calibrated tolerances, measured wall time and memory, and implicit Radau/BDF baselines for stiff tasks.
4. **Costs are scale dependent.** Dense Hessian storage is quadratic in parameter dimension and dense eigendecomposition is cubic. Our small analytic Hessians are not representative of deep-model cost. The 4x cost proxy is illustrative only.
5. **Statistical scope.** Five seeds and two synthetic regression datasets do not establish generalization, statistical significance or large-network training benefits. Objectives are full batch, deterministic and smooth. Dropout, minibatch noise and nonsmooth activations are outside this theory.
6. **Research scope.** The pilot is about fidelity to gradient flow, not beating AdamW, optimizing validation accuracy, or estimating Bayesian uncertainty. No actual Transformer, MNIST, or Neural ODE training was performed.
7. **Verification scope.** NumPy finite-difference derivative and integration tests were executed. PyTorch checks are supplied but remain pending execution where the dependency is installed.

### PhD research extension / 博士研究扩展

A scalable extension should replace full Hessians by HVP-based Lanczos estimates with residual diagnostics. A Ritz value alone generally underestimates the largest-magnitude eigenvalue; the estimate needs an independently justified upper bound or conservative heuristic plus step rejection. Compare exact small-problem spectra, different probe counts and refresh intervals, and include signed eigenvalue diagnostics.

A next experimental phase should train smooth MLPs on MNIST/Fashion-MNIST and a small Transformer on a controlled sequence task, use fixed full-batch objectives first, establish matched flow-error or training-loss targets, and report gradient/HVP counts, wall time, peak memory, validation loss, failures, and paired seed intervals. For large models, a monitored comparison with RK45, implicit methods on tractable subsets, and standard optimization methods should clearly distinguish trajectory accuracy from learning performance. These are proposed studies, not executed experiments.

## Conclusion

A Hessian-spectrum cap is mathematically motivated by the absolute-stability interval of explicit Euler. It reduced rejected trials and terminal error in the stiff quadratic pilot, but increased measured gradient evaluations and Hessian overhead. Reusing curvature dramatically reduced Hessian calls where its value was constant. The curvature cap did not improve the tested tanh trajectories; RK45 achieved lower terminal errors on all three benchmarks. The most defensible conclusion is that curvature diagnostics can improve particular stability and accuracy outcomes, but a scalable, cost-effective integrator remains an open research question.

**结论：** Hessian 谱信息可以指导稳定步长选择，但稳定性、积分精度、计算效率是三个不同问题。应以可验证、可重复的方式报告正面与负面结果，并在未来研究中明确矩阵无关谱估计、隐式方法和真实深度学习模型的对比实验。

## References

1. Hairer, E., Nørsett, S. P., and Wanner, G. (1993). *Solving Ordinary Differential Equations I: Nonstiff Problems*, 2nd ed. Springer. [DOI](https://doi.org/10.1007/978-3-540-78862-1).
2. Dormand, J. R., and Prince, P. J. (1980). A family of embedded Runge–Kutta formulae. *Journal of Computational and Applied Mathematics*, 6(1), 19–26. [DOI](https://doi.org/10.1016/0771-050X(80)90013-3).
3. Chen, R. T. Q., Rubanova, Y., Bettencourt, J., and Duvenaud, D. K. (2018). Neural Ordinary Differential Equations. *NeurIPS*. [Proceedings](https://papers.neurips.cc/paper/2018/hash/69386f6bb1dfed68692a24c8686939b9-Abstract.html).
4. Pearlmutter, B. A. (1994). Fast exact multiplication by the Hessian. *Neural Computation*, 6(1), 147–160. [DOI](https://doi.org/10.1162/neco.1994.6.1.147).
5. Cohen, J. M., Kaur, S., Li, Y., Kolter, J. Z., and Talwalkar, A. (2021). Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability. *ICLR*. [arXiv:2103.00065](https://arxiv.org/abs/2103.00065).
6. SciPy, `solve_ivp` and `RK45` documentation. [Solver reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html).

## Ten academic research standards / 十项科研验收标准

| Standard | Evidence |
|---|---|
| 1. Mathematical Definition | This manuscript and [mathematical foundation](MATHEMATICS.md) |
| 2. Symbol Explanation | Bilingual symbol table above, notation in appendix |
| 3. Step-by-Step Derivation | [Gradient flow, spectral stability, step doubling](MATHEMATICS.md) |
| 4. Intermediate Calculations | [Eigenmode and numerical calculations](MATHEMATICS.md) |
| 5. Mathematical Proof | [Four conditional mathematical proofs](MATHEMATICS.md) |
| 6. Worked Numerical Examples | [Quadratic/linear, logistic and tanh examples](MATHEMATICS.md) |
| 7. NumPy Implementation | [study.py](study.py), [test_study.py](test_study.py), executed |
| 8. PyTorch Verification | [verify_torch.py](verify_torch.py), provided; execution pending |
| 9. Experimental Analysis | Results, ablations, [raw data](results/metrics.csv), [summary](results/summary.json) and figures |
| 10. Research Limitations | Discussion and proposed extensions |
