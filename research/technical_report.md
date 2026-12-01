# Controlled Experiments in Mathematical Foundations of ML

## Abstract

We extend five synthetic baseline studies with paired-seed comparisons, a bias-correction ablation, derivative error analysis, a factorial residual-network experiment, and damped Newton optimization. The results support specific mathematical mechanisms under controlled conditions. They do not constitute novel research or a full reproduction of published benchmarks.

## Method and results

Each stochastic comparison uses ten paired seeds (0–9). The numerical differentiation experiment uses 100 seeded input pairs. Curves use medians; shaded intervals are interquartile ranges, not confidence intervals. Full per-seed endpoints are provided in `results.json`. Execute `python research/experiments.py`.

![Controlled comparisons](comparison.png)

| Study | Control | Intervention | Observed median endpoint |
|---|---|---|---|
| Feature scaling | Raw feature scales | Divide each column by its sample SD | Objective gap 1.027 vs at numerical floor 1e-16 |
| Adam | No moment bias correction | Standard bias correction | Loss 2.02e-4 vs 3.22e-5 |
| Reverse AD | Central differences with varying epsilon | Exact reverse accumulation | Best median FD error 1.54e-11; max AD error 8.88e-16 (different aggregation) |
| Jacobian | Plain tanh (unscaled) | Scaled residual tanh | At depth 80, spectral norm 8.64e-14 vs 1.94 |
| Newton | GD with Armijo line search | Damped Newton with identical line search | Loss 3.46e-8 vs numerical floor 1e-16 |

### 1. Conditioning and gradient descent
The Hessian of the linear objective is H=XᵀX/n. With update rate 1/λmax(H), the deterministic error obeys e(t+1)=(I−H/λmax)e(t). The measured median condition number decreases from 909.35 to 1.11 after scaling. This improves convergence for the chosen data and rate rule. This is SD scaling without mean centering; it preserves the linear column space. The learning rate is chosen separately by the same spectral rule.

### 2. Adam algorithm-level reproduction
We reimplement the first- and second-moment recurrences and their bias corrections from Kingma and Ba's Algorithm 1. On 100 externally prescribed two-dimensional gradients, the maximum parameter discrepancy from float64 PyTorch Adam is 2.50e-16. This verifies the update algorithm independently of model training. In the separate noisy-quadratic ablation, both variants use the same seeded noise draws and learning rate, but their gradients differ as iterates diverge. Correction improves the median endpoint for this setup; it need not do so everywhere. No original paper benchmark is reproduced.

### 3. Differentiation error
For f(x,y)=tanh(xy+x)+(x−y)², the analytic derivative with respect to x is (1−tanh²(xy+x))(y+1)+2(x−y). Reverse AD agrees to floating-point precision. Central differences show a U-shaped error curve due to truncation and cancellation; the optimal epsilon depends on scale and precision. The plot shows median finite-difference error versus maximum AD error, so it is not a matched quantile comparison.

### 4. Residual factorial ablation
The layer h'=skip·h+c·tanh(Wh) has Jacobian skip·I+c·diag(1−tanh²(Wh))W. We independently vary skip in {0,1} and c in {1,1/√depth}. At depth 80, the four median norms are 8.64e-14 (plain), 7.88e-90 (scaled plain), 76.55 (unscaled skip), and 1.94 (scaled skip). The original comparison confounded skips and scaling; this factorial design separates their effects in a toy initialization experiment. It measures maximal amplification, not the entire singular spectrum or classification accuracy. He et al.'s residual architecture motivates the study but the experiment is not a ResNet training reproduction.

### 5. Curvature-aware optimization
For the nonlinear two-parameter objective, solve (H+λI)p=−g with λ=max(0,0.01−λmin(H)). The shifted Hessian is positive definite, making p a descent direction when g≠0. Both methods use Armijo backtracking, accepting L(θ+αp)≤L(θ)+10⁻⁴αgᵀp. Results compare objective evaluations per update budget, not wall time or equal compute; exact small Hessians are cheap here, unlike large networks. Early termination pads the remaining display curve with its last recorded value.

## Limitations and next research steps
Use real held-out datasets, pre-register hypotheses, tune on validation only, record wall time and gradient evaluations, increase seeds, and report confidence intervals and negative results. Reproduce Adam on a fixed MNIST MLP with the original optimizer settings and a contemporary control. Reproduce a small ResNet on CIFAR-10 with matched parameter counts and training budgets. Compare paper-reported results only when architecture and protocol actually match. Do not label the toy studies as full paper reproductions.

## References
- Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. https://arxiv.org/abs/1412.6980
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. https://arxiv.org/abs/1512.03385
- Baydin, A. G. et al. (2018). Automatic Differentiation in Machine Learning: A Survey. https://jmlr.org/papers/v18/17-468.html
- Boyd, S., & Vandenberghe, L. (2004). Convex Optimization, chapter 9.
