# Research report: budgeted spectral diagnostics and curvature-aware line search

## Abstract

The previous residual-spread learning-rate cap was overly conservative under short training budgets. This extension studies adaptive Krylov allocation and same-minibatch Armijo acceptance for AdamW-style directions. It compares a fixed spectral budget, an adaptive allocation rule, line search without spectral estimates, and two fixed-rate AdamW controls. A small exact preconditioned Hessian verifies computation-versus-error tradeoffs; MNIST and Fashion-MNIST experiments compare one- and three-block Transformers. The work is exploratory and distinguishes exact local statements from empirical optimizer behavior.

## Methods

Two public 28×28 image datasets, each with 60,000 training images and the complete official 10,000-image test set. For each seed, reserve 6,000 training images (2,000 used for validation reporting), sample batches of 64 from the remaining 54,000, and use a fixed 32-image training probe subset. Compare 1 and 3 Transformer blocks with 4 heads per block, patch size 7, hidden width 16, position-preserving readout (5,850 and 10,298 parameters). For seeds 81–83, share initialization, shuffled split and batch draw between methods at each depth. Each run attempts 80 updates (5,120 training draws, less than a full epoch). No hyperparameter sweep, early stopping or test-set fitting. Curvature is computed at steps 0 and 40 with the current Adam second-moment preconditioner. Count every HVP including residual products and recomputations. A maximum budget of 54 HVPs/checkpoint applies to both spectral methods. Fixed Krylov uses three depth-16 probes (51 products), adaptive starts with two depth-four probes. Armijo checks are deterministic on the sampled training batch and backtrack up to eight times. Report test metrics, actual HVP and extra forward evaluations, failures, fallback counts and local elapsed time excluding test-set inference. All runs execute single-thread CPU; time is descriptive and environment dependent.

Compare standard AdamW at lr .003, a post-hoc added fixed lr .012 control (same batch sequences), Armijo-only starting at .012, fixed Krylov + Armijo, and adaptive Krylov + Armijo. All use the same AdamW-style moment update and decay except fallbacks explicitly replace the direction with the loss gradient. The extra high-lr control is exploratory and was added after observing line-search improvement; no confirmatory significance claim is made.

## Exact preconditioned Hessian experiment

Use the previous 161-parameter model, fixed 16 synthetic samples and deterministic positive diagonal metric. Across 12 probe seeds, the exact maximum eigenvalue of $P^{1/2}HP^{1/2}$ is 1.53803212. Fixed-depth estimates use 51 HVPs and have mean absolute max-eigenvalue error 2.22e-16. Adaptive allocation uses 25 HVPs on average (51% fewer), with mean error 1.3461e-4. All 12 runs meet the empirical residual/spread termination thresholds; final mean Krylov depth 7.33, two probes. H1 is supported as a speed/accuracy tradeoff on this particular matrix, not as a universal complexity or coverage guarantee.

## Results: predictive performance and cost

Means across three paired seeds for each setting (60 runs total). Wall time includes training, diagnostics and validation but excludes official test inference. The high-rate control was run separately on the same host and protocol, so timings are not tightly controlled hardware benchmarks.

| Dataset | Blocks | Method | Accuracy | NLL | ECE | HVPs | Seconds |
|---|---:|---|---:|---:|---:|---:|---:|
| MNIST | 1 | AdamW .003 | .8789 | .4297 | .0750 | 0 | .540 |
| MNIST | 1 | AdamW .012 | .9090 | .3081 | .0200 | 0 | .565 |
| MNIST | 1 | Armijo only | .9101 | .3025 | .0153 | 0 | .780 |
| MNIST | 1 | Fixed Krylov | .8161 | .6808 | .1552 | 102 | 1.273 |
| MNIST | 1 | Adaptive Krylov | .8337 | .6071 | .1311 | 99.3 | 1.221 |
| MNIST | 3 | AdamW .003 | .8866 | .3972 | .0742 | 0 | 1.425 |
| MNIST | 3 | AdamW .012 | .9053 | .3163 | .0174 | 0 | 1.355 |
| MNIST | 3 | Armijo only | .9110 | .2972 | .0203 | 0 | 1.874 |
| MNIST | 3 | Fixed Krylov | .7981 | .7918 | .2027 | 102 | 3.299 |
| MNIST | 3 | Adaptive Krylov | .7977 | .7945 | .2037 | 90.7 | 3.180 |
| Fashion | 1 | AdamW .003 | .7766 | .6215 | .0353 | 0 | .523 |
| Fashion | 1 | AdamW .012 | .7876 | .5865 | .0142 | 0 | .559 |
| Fashion | 1 | Armijo only | .7889 | .5895 | .0162 | 0 | .717 |
| Fashion | 1 | Fixed Krylov | .7034 | .8242 | .0579 | 102 | 1.248 |
| Fashion | 1 | Adaptive Krylov | .7032 | .8258 | .0591 | 67.3 | 1.120 |
| Fashion | 3 | AdamW .003 | .7826 | .6180 | .0373 | 0 | 1.464 |
| Fashion | 3 | AdamW .012 | .7694 | .6275 | .0229 | 0 | 1.426 |
| Fashion | 3 | Armijo only | .7756 | .6199 | .0196 | 0 | 1.901 |
| Fashion | 3 | Fixed Krylov | .7124 | .8236 | .0859 | 102 | 3.228 |
| Fashion | 3 | Adaptive Krylov | .7121 | .8247 | .0865 | 90.7 | 3.142 |

Adaptive allocation reduces HVPs on average in all four real-data configurations but not by the same amount. In some runs it consumes the full 108 products across two checkpoints, exceeding the fixed comparator's actual 102 while staying under the shared maximum ceiling. It reaches the diagnostic tolerance at 21 of 24 checkpoints, versus 22 of 24 for fixed Krylov; these are empirical diagnostics, not ground truth. On three-block MNIST and both Fashion configurations the adaptive and fixed spectrum-guided models have nearly identical accuracy/NLL, while adaptive uses fewer average products. One-block MNIST shows higher accuracy for adaptive Krylov, but the remaining methods perform better. Because fallback rates and spectral approximations differ, this is not an isolated effect of compute savings.

Armijo-only generally outperforms the low-rate control, but the high-rate control closes most of the gap. On three-block Fashion, fixed .003 has the highest mean test accuracy. Thus H3 is not supported: the spectral trial rule remains too conservative, with mean accepted rates about .00083–.00179. All spectral trials are accepted on their first attempt, whereas Armijo-only uses on average 81–87 forward trials for 80 proposed steps. No line-search run rejects an entire step; the occasional non-descent AdamW direction uses the documented gradient fallback. The same-batch loss condition is enforced by code and unit tests, but we do not infer population-loss monotonicity. Deepening increases wall time and does not produce a consistent accuracy advantage across methods. These are update-budget-matched comparisons with a common spectral ceiling, not equal elapsed-time experiments; actual cost is explicitly recorded.

## Limitations and next experiments

The model width, sampling scheme, two curvature checkpoints, single minibatch acceptance function, short schedule, and three seeds limit generalization. The conservative step rule again appears to waste useful step size, even with line search; a better follow-up separates curvature **diagnostics** from step rejection by starting at a validated base rate and using estimates to set backtracking or probing frequency instead of imposing a hard maximum. Compare at fixed wall time and full epochs, include independent acceptance batches, stronger SGD/AdamW schedules and paired uncertainty intervals. Test matrix families with clustered spectra and weak top-eigenspace projection before claiming a generally efficient adaptive estimator. The theoretical proof gives conditional deterministic stationarity, not convergence of the stochastic implementation. All 31 repository tests passed, including four new tests for budget and exact eigenvalues, reference AdamW parity, Armijo acceptance/rollback, descent fallback and deeper model shape.

## Background and replication scope

- Vaswani et al., [Painless Stochastic Gradient: Interpolation, Line-Search, and Convergence Rates](https://proceedings.neurips.cc/paper_files/paper/2019/hash/2557911c1bf75c2b643afb4ecbfc8ec2-Abstract.html), NeurIPS 2019: reference for stochastic Armijo under specified assumptions. We reproduce the acceptance idea, not the exact published experiments or their theoretical results for AdamW.
- Loshchilov and Hutter, [Decoupled Weight Decay Regularization](https://openreview.net/forum?id=Bkg6RiCqY7), ICLR 2019.
- Ghorbani et al., [An Investigation into Neural Net Optimization via Hessian Eigenvalue Density](https://proceedings.mlr.press/v97/ghorbani19b.html), ICML 2019.
- [MNIST](https://github.com/cvdfoundation/mnist), [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist).
