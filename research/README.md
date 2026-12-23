# Research extension / 科研进阶训练

先读 [逐行数学讲解](code_math_zh.md)，再独立实现，不要只背公式。运行 `python research/experiments.py`（从仓库根目录），查看 `research/results.json` 与图表。

| 项目 | 基线 | 改进与对照 | 论文阅读 / 复现目标 |
|---|---|---|---|
| Partial derivatives | GD least squares | 特征标准化 vs 原始尺度 | Boyd & Vandenberghe, Convex Optimization, ch. 9：二次优化 |
| Gradient | Adam | bias correction on/off；同一梯度序列 | Kingma & Ba, [Adam](https://arxiv.org/abs/1412.6980), Algorithm 1 |
| Chain rule | scalar reverse AD | 与中心差分、解析式比较 | Baydin et al., [AD survey](https://jmlr.org/papers/v18/17-468.html)：反向累积 |
| Jacobian | plain tanh | skip/no skip × residual scale 有无 | He et al., [ResNet](https://arxiv.org/abs/1512.03385)：恒等捷径概念 |
| Hessian | GD | damping + backtracking Newton | Boyd & Vandenberghe, ch. 9：Newton decrement and line search |

这些是算法级复现与小型机制实验，不是论文完整数据集或原始指标复现。下一步可使用 MNIST/CIFAR-10 进行独立实验；严格记录原论文超参数、数据划分和计算预算。提出假设、预先定义指标、保持控制变量，报告所有种子和失败案例。独立解释与扩展每项结果。

[Joint Jacobian–Hessian training stability](stability/README.md): factorial experiment and complete singular/eigenvalue spectra.

[Jacobian-Aware Normalizing Flows for Accurate and Efficient Variational Posterior Inference](jacobian-flow-posterior/README.md): change of variables, RealNVP, 54 executed Gaussian/banana/mixture benchmark runs, numerical verification and accuracy–cost analysis.

[Uncertainty-Aware Neural ODEs with Bayesian Parameter Inference](uncertainty-aware-neural-odes/README.md): Laplace posterior, sensitivity equations, full/diagonal curvature and nonlinear uncertainty propagation; 400 executed seed-method-region evaluations and six numerical tests.

[Budget-Aware Adaptive Probability-Flow ODE Sampling for Diffusion Models](budget-aware-probability-flow-ode/README.md): exact-score diffusion benchmark, 210 primary evaluations, 60 exploratory ablations, strict-NFE controller and conditional uncertainty analysis.
