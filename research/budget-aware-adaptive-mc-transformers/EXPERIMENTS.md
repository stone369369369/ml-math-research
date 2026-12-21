# Experimental analysis and research limitations

## 9. Experimental Analysis

### 9.1 Design and hypotheses

**H1:** greater variation in query-level predictive covariance trace creates potential for lower average integration error at a fixed budget. **H2:** noisy pilots and their cost can erase this benefit. **H3:** a simple deterministic softmax delta-method proxy can reduce pilot overhead, but does not necessarily improve uncertainty or calibration.

Experiments hold the fitted posterior fixed across methods. Each draw produces one class-probability vector; all methods have exactly the same count of such probability draws, including pilot draws. This is a sampling-budget comparison, **not an end-to-end latency or FLOP comparison**. The high-budget reference and oracle information are evaluation-only and excluded from operational methods. Accuracy is not the primary optimization target.

| Method | Allocation and cost accounting |
|---|---|
| Uniform | All B draws used for estimation, as evenly distributed as possible |
| Split-uniform | m pilot draws discarded per query, remaining budget uniformly allocated |
| Adaptive | m pilot draws estimate covariance trace; 10% shrinkage; greedy allocation; fresh estimation draws |
| Entropy | Same pilot overhead; squared entropy of pilot mean as allocation score; fresh estimation draws |
| Delta | No pilot; first-order logit-to-softmax covariance proxy, 10% shrinkage; all B draws allocated |
| Oracle | No pilot; high-budget reference variance allocated using greedy rule; unattainable diagnostic, not a deployable baseline |

### 9.2 Experiment A — controlled two-class probability model

For six queries, probability vectors are $(T_i,1-T_i)$, with $T_i=0.5\pm a_i$ with equal probability and amplitudes $a=(0.01,0.02,0.05,0.10,0.18,0.22)$. Thus the exact mean is $(0.5,0.5)$ and $v_i=2a_i^2$. Over 200 independently seeded repetitions; pilot size is 4 per query. Both the average squared error to the exact mean and the predicted conditional risk $Q^{-1}\sum_i v_i/n_i$ are recorded. The same estimator implementation concept is used, with the exact discrete two-point distribution rather than sampled Gaussian logits.

| Draws per query including pilot | Method | Observed MSE | Allocation-implied risk |
|---:|---|---:|---:|
| 24 | Uniform | 0.00126732 | 0.00130278 |
| 24 | Adaptive | 0.00129399 | 0.00125408 |
| 24 | Oracle | 0.00075873 | 0.00077932 |
| 64 | Uniform | 0.00041515 | 0.00048854 |
| 64 | Adaptive | 0.00037401 | 0.00041758 |
| 64 | Oracle | 0.00028668 | 0.00029203 |

At budget 64, adaptive allocation reduces the estimated conditional risk by 14.52% relative to uniform; the realized error reduction is approximately 9.91%. At budget 24 the average realized MSE actually increases by approximately 2.10%, although the allocation-implied risk is slightly lower. These differences illustrate stochastic variation and the cost of a small pilot; neither number should be interpreted as a universal improvement. The exact-risk oracle can benefit considerably from heterogeneity.

### 9.3 Experiment B — held-out handwritten digit images with attention

- Dataset: built-in scikit-learn Digits, 1,797 grayscale 8-by-8 images, ten classes. No download is required. This is not MNIST.
- Stratified training split: 1,347 images; split seed 42. A prespecified stratified subset of 180 held-out images (seed 43) is used for all queries.
- Architecture: 2-by-2 nonoverlapping patches, 16 tokens, width 12, two self-attention heads of width 6, residual MLP of width 24, fixed layer normalization, flattened readout of dimension 193 including bias. Encoder seed 4. Encoder weights are frozen random weights; only the 193-by-10 head is trained.
- Posterior: MAP head optimized with L-BFGS-B (prior precision 1), then diagonal Laplace precision. Fit reported success in 80 iterations, maximum absolute gradient 0.000209; convergence is numerical, not symbolic.
- Independent reference: 32,768 Gaussian logit draws per query (seed 999). The reference is an accurate approximation to the chosen posterior integral, not exact ground truth or a full Bayesian posterior. The reference expected squared Monte Carlo error is about 0.00000175 averaged over queries.
- 30 independent repeat seeds for each method and budget. Pilot size 4. Budget 16, 32 and 64 draws per query on average (2,880, 5,760 and 11,520 total draws, respectively). Oracle variance comes from the high-budget reference. Repeated trials measure integration randomness on the same data and fit, not uncertainty across retrained models.

#### Metrics

Let $p_i^{\mathrm{ref}}$ approximate the target probability and $y_i$ be one-hot. The primary metric is

$$
\mathrm{MC\ MSE}=\frac1Q\sum_{i=1}^{Q}\|\widehat\mu_i-p_i^{\mathrm{ref}}\|_2^2.
$$

Also compare the conditional-risk approximation $Q^{-1}\sum_i v_i^{\mathrm{ref}}/n_i$, and mutual information absolute error in nats, $Q^{-1}\sum_i|\widehat I_i-I_i^{\mathrm{ref}}|$. Classification metrics diagnose prediction quality independently of integration precision:

$$
\begin{aligned}
\mathrm{NLL}&=-\frac1Q\sum_i\sum_k y_{ik}\log\widehat\mu_{ik},\\
\mathrm{Brier}&=\frac1Q\sum_i\sum_k(\widehat\mu_{ik}-y_{ik})^2,\\
\mathrm{ECE}&=\sum_{b=1}^{10}\frac{|S_b|}{Q}|\mathrm{acc}(S_b)-\mathrm{conf}(S_b)|.
\end{aligned}
$$

ECE uses ten equal-width bins of maximum predicted class probability; it is a finite-sample binned statistic, not a population calibration guarantee. The multiclass Brier score here is summed across classes (not divided by number of classes).

#### Results: error at equal total draw budget

| Method | 16 draws: MSE | 32 draws: MSE | 64 draws: MSE |
|---|---:|---:|---:|
| Uniform | 0.00358409 | 0.00180844 | 0.00091034 |
| Split-uniform | 0.00474286 | 0.00206297 | 0.00095810 |
| Adaptive | 0.00509162 | 0.00216610 | 0.00100010 |
| Entropy | 0.00491848 | 0.00209387 | 0.00097695 |
| Delta | 0.00356077 | 0.00178595 | 0.00089866 |
| Oracle | 0.00356929 | 0.00178449 | 0.00088654 |

![Empirical error curves](results/budget_tradeoff.svg)

- At 64 total draws per query, adaptive is 9.86% worse than uniform, while delta shows a modest 1.28% observed MSE reduction and the oracle 2.61% reduction. At 16 draws, adaptive is 42.06% worse. Pilot discard cost and noisy variance estimation are the principal supported explanations: split-uniform incurs overhead alone, while adaptive has additional excess conditional risk versus split-uniform.
- At 64 draws, approximate conditional risks for uniform/adaptive/delta/oracle are 0.00089817 / 0.00101234 / 0.00089303 / 0.00089137. The oracle provides little headroom in this query batch, consistent with the variance-trace quantiles (minimum/10th/median/90th/maximum: 0.01868 / 0.04339 / 0.05979 / 0.06716 / 0.07390).
- Delta versus uniform at 64 draws has paired mean MSE difference −0.00001168 with Monte Carlo standard error 0.00001168; a simple normal approximation covers zero. Do not interpret the modest observed improvement as statistically conclusive. Paired differences and standard errors are preserved for every comparison in `digits_summary.csv`. Seeds form the units for this standard error; it does not measure dataset/model variation or high-budget reference error.

#### Predictive uncertainty accuracy and calibration at 64 draws

| Method | MI MAE (nats) | Accuracy | NLL | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Uniform | 0.012431 | 0.9089 | 0.8455 | 0.3675 | 0.4368 |
| Adaptive | 0.013098 | 0.9085 | 0.8455 | 0.3679 | 0.4367 |
| Delta | 0.012395 | 0.9074 | 0.8458 | 0.3678 | 0.4355 |
| Oracle | 0.012393 | 0.9085 | 0.8462 | 0.3679 | 0.4366 |
| High-budget reference | — | 0.9111 | 0.8436 | 0.3665 | 0.4400 |

The model is substantially miscalibrated despite relatively high classification accuracy. There is no demonstrated calibration improvement attributable to increased Monte Carlo precision. MI errors do decrease with larger sampling budgets, but probability-trace allocation was not designed to directly optimize MI error. The high reference ECE is not evidence of a precise estimate of real-world uncertainty.

### 9.4 Pilot size sensitivity at budget 32

| Pilot m per query | Remaining average draws | MSE | Conditional risk | MI MAE (nats) |
|---:|---:|---:|---:|---:|
| 2 | 30 | 0.00222307 | 0.00222238 | 0.01956 |
| 4 | 28 | 0.00216610 | 0.00216937 | 0.01933 |
| 8 | 24 | 0.00249387 | 0.00244078 | 0.02096 |
| No pilot / uniform | 32 | 0.00180844 | 0.00179635 | 0.01769 |

Small pilots give noisy allocations; large pilots consume more of the budget. Pilot size 4 is the best of these three tested sizes on this batch, but the experiment does not justify tuning on a test batch for future data. In a subsequent study, pick pilot hyperparameters on a disjoint validation set, then report a held-out test result.

### 9.5 Scientific conclusion

The main finding is conditional: adaptive resource allocation can improve mathematical integration risk when heterogeneity is strong, but oracle gains and pilot overhead must be considered together. The controlled model demonstrates the potential. The small image pilot provides a counterexample to indiscriminate adaptive Monte Carlo sampling. A deterministic variance proxy avoids consuming predictive draws but yields only a small and statistically uncertain empirical advantage here. A reasonable research hypothesis for later evaluation is a validation-trained gate that selects uniform or adaptive allocation according to predicted heterogeneity and cost. This gate was **not** implemented or evaluated in the present experiments.

## 10. Research Limitations

1. **Approximate posterior:** diagonal Laplace ignores parameter correlation and multimodality, and random frozen encoder weights do not represent a fully Bayesian Transformer. Inversion of the Hessian diagonal is not a full posterior covariance.
2. **External validity:** a single small digits split, one encoder seed, one prior precision, and one held-out query batch cannot establish general performance. Repeated posterior draws quantify numerical randomness, not robustness to training seeds, data shifts or other architectures.
3. **Budget proxy:** the experiment counts probability-vector draws rather than real wall-clock latency, memory or FLOPs. Caching encoder features and Gaussian logit projection change operational costs; the heap allocator and delta proxy incur additional work. A practical inference scheduler needs timing and memory measurements on hardware, including batching effects.
4. **Reference fidelity:** 32,768 draws do not yield the exact predictive integral. Reference covariance is also estimated. Repeat with independent reference seeds and a larger budget to assess reference sensitivity.
5. **Entropy and MI:** plug-in entropy is biased, and allocation based on covariance trace targets mean-probability MSE rather than MI or calibration. Future research can derive a joint influence-function variance for entropy/MI and assess finite-sample coverage.
6. **Dependence:** methods assume independent posterior draws and a fixed approximate marginal posterior per query. MCMC autocorrelation would require effective sample sizes and dependence-aware variance estimates. Independent logit draws do not preserve joint cross-query epistemic correlations.
7. **Untested extensions:** future work should train a real ViT on MNIST/Fashion-MNIST and CIFAR-10, compare full/diagonal/low-rank Laplace and deep ensembles, profile batching and cost-aware allocations, use multiple training seeds and corrupted/OOD images, and pre-register confidence intervals and a held-out test set. Sequential confidence sequences and adaptive stopping require separate proofs; no claims of stopping-time validity are made here.
8. **Verification:** five NumPy tests passed. PyTorch autograd verification code is supplied and syntax-checked but numerical execution remains pending because PyTorch is unavailable locally.

### 中文科研总结

研究的核心目标不是简单增加 Monte Carlo 样本数量，而是在固定预算下，根据不同输入的预测概率协方差分配计算资源。数学部分推导了贝叶斯预测积分、对角 Laplace 近似、Softmax Jacobian、Monte Carlo 方差、最优采样分配，并证明了独立 pilot 与正式采样条件下预测概率估计的无偏性。实验中，方差高度异质的可控模型在较大预算下呈现自适应分配的优势；手写数字实验则显示 pilot 的成本可能抵消收益。保留这种负面结果对科研训练非常重要。真实 ViT 的端到端训练、完整贝叶斯后验、GPU 性能测试及 PyTorch 数值验证是后续工作，不应将其描述为已经完成的实验。
