# Shared-Krylov Matrix-Free Bayesian Optimization with Galerkin Predictive Uncertainty Certificates

## Abstract
This preliminary numerical study evaluates residual-based stopping certificates for local Gaussian posterior predictive variances and gradient-seeded Krylov warm starts. Across ten seeds, quadratic certificates reduce operator applications by approximately 44%. Shared warm starts provide additional savings for strongly aligned queries but incur overhead for unaligned queries. These are synthetic linear-system results, not evidence of improved neural-network training or Bayesian acquisition optimization.

## Theory
Assume A is symmetric positive definite, A >= alpha I, alpha > 0. For b, define v=b^T A^{-1}b, approximate solution s, and true residual r=b-As.
Then v-b^T s = s^T r + r^T A^{-1}r. Consequently:
- Linear bound: |v-b^T s| <= ||b|| ||r|| / alpha.
- Under Galerkin orthogonality s^T r=0: 0 <= v-b^T s <= ||r||^2 / alpha.
- Without orthogonality: |v-b^T s| <= |s^T r| + ||r||^2 / alpha.
- Corrected estimator u=2b^T s-s^T As=b^T s+s^T r satisfies v-u=r^T A^{-1}r, giving the interval [u,u+||r||^2/alpha] in exact arithmetic for any s. Also the linear bound applies to this corrected estimator whenever ||r|| <= ||b||; more generally the experiment's linear stopping criterion is conservative at its chosen threshold.
These identities are classical quadratic-energy identities, not claimed as novel. Computed floating-point intervals are not rigorous interval-arithmetic certificates.

## Shared subspace
Build a 24-dimensional orthonormal Krylov basis Q seeded by a gradient surrogate g using twice-reorthogonalized Arnoldi. Cache AQ. For eight queries B, initialize S=Q(Q^T AQ)^{-1}Q^T B, then perform independent CG corrections. This is a shared projection warm start, not block CG or recycling across changing matrices.

## Protocol
Use NumPy float64, a diagonal SPD operator with 256 logarithmically spaced eigenvalues from 1 to 1000, seeds 0–9, eight normalized query vectors per seed, and alignment mixing parameters 0, 0.9, 0.999. These parameters are mixture coefficients rather than measured Pearson correlations. Stop when the certificate is at most 1e-4 times ||b||^2/1000, a computable conservative relative variance scale. Count each application of A, including recomputed true residuals, initial residuals and 24 shared basis calls. Dense projected solves and orthogonalization are not included in this metric. Exact diagonal inverse is used only to check results. The assertion allows absolute slack 1e-12.

## Executed results
Mean ± sample standard deviation of total operator calls per eight queries (10 seeds):

| Alignment parameter | Linear | Quadratic | Shared quadratic |
|---|---:|---:|---:|
| 0 | 3468.4 ± 13.49 | 1926.4 ± 6.17 | 1945.0 ± 11.28 |
| 0.9 | 3460.0 ± 28.55 | 1917.0 ± 28.40 | 1814.0 ± 21.25 |
| 0.999 | 3462.8 ± 34.39 | 1918.8 ± 33.89 | 1648.4 ± 30.79 |

All 720 stopping-point assertions passed. Strong alignment yields 14.1% fewer calls than independent quadratic solves, while zero alignment increases calls by approximately 1%. No statistical significance or wall-clock speedup is claimed.

## Reproduction
Install NumPy and run:
```sh
python -m pip install numpy
python experiment.py
```
The script writes results.csv with all 90 seed/method/alignment rows and prints summary statistics.

## Limitations and next steps
The benchmark does not train a model, measure calibration, or evaluate an acquisition function. Full Bayesian optimization and posterior approximation quality remain untested. A positive spectral lower bound must be justified; damping alone is insufficient for an indefinite Hessian. Evaluate adaptive reuse based on projected residuals, block CG with deflation, recycling across changing SPD operators, PyTorch GGN/HVP implementations, Fashion-MNIST/CIFAR-10, and optimizer baselines with matched training objectives and compute budgets. Compare quadrature-based certificates and report wall time, memory, paired confidence intervals, calibration and held-out results. Investigate rigorous floating-point bounds separately.

## Related work
- Meurant and Tichy, On computing quadrature-based bounds for the A-norm of the error in conjugate gradients, https://doi.org/10.1007/S11075-012-9591-9
- Meurant and Tichy, Error Norm Estimates for the Block Conjugate Gradient Algorithms, https://doi.org/10.1137/25M1735408
- A survey of subspace recycling iterative methods, https://doi.org/10.1002/gamm.202000016
