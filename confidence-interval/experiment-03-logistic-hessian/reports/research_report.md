# Hessian Spectrum and Finite-Sample Parameter Uncertainty in Multivariate Logistic Regression

## Abstract

We investigate how sample size, parameter dimension and correlated predictors affect the local curvature and repeated-sampling reliability of logistic-regression uncertainty estimates. A fully rerun factorial experiment uses 8,100 simulated datasets and 16,200 attempted fits, comparing unpenalized maximum likelihood with Gaussian-prior MAP estimation. In the n=100,d=2 MLE setting, increasing predictor correlation from 0 to 0.95 reduces mean minimum Hessian eigenvalue from 13.2915 to 1.1512 and increases mean marginal interval width from 0.9933 to 2.6394. At n=100,d=50,rho=0, only 37 of 300 MLE fits pass numerical checks; counting failures as misses reduces marginal coverage from 93.03% conditionally to 11.47%. MAP passes all checks across the grid, but its Laplace intervals are not guaranteed frequentist confidence intervals. Independent float64 PyTorch checks validate the analytical gradient, Hessian and HVP on selected inputs. Results establish a reproducible controlled pilot rather than a novel estimator.

## 1. Research questions and hypotheses

RQ1: Does increasing sample size improve absolute curvature and reduce uncertainty for fixed dimension and design distribution?
RQ2: How does predictor correlation affect ill-conditioning and confidence-interval width?
RQ3: How do numerical fitting failures distort conditional coverage in high-dimensional finite samples?
RQ4: How does Gaussian regularization change curvature and coverage, and why must posterior and sampling uncertainty be distinguished?

Hypotheses: under regular fixed-dimensional conditions, curvature grows approximately linearly with n and standard errors decrease at rate n^(-1/2); strongly correlated designs contain weakly identified directions; high d/n raises numerical fitting difficulty; Gaussian regularization improves local numerical conditioning but may alter statistical coverage. These are hypotheses evaluated descriptively, not claims of causal isolation or universal guarantees.

## 2. Mathematical foundations

The complete definitions, symbol table, intermediate calculations, mathematical proofs, worked examples, code-to-formula mapping and derivative checks are provided in [theory/detailed_derivation.md](../theory/detailed_derivation.md).

For predictors X, coefficients theta and probabilities q=sigmoid(X theta), the summed negative log-likelihood is

$$
J(\theta)=\sum_i[\log(1+e^{x_i^T\theta})-y_ix_i^T\theta].
$$

The chain rule gives

$$
g=X^T(q-y),\qquad H=X^T\operatorname{diag}(q_i(1-q_i))X.
$$

Under correct model specification, the conditional Fisher information equals H at the true parameter. Under regular, fixed-dimensional asymptotics and a finite identifiable MLE,

$$
\operatorname{Cov}(\hat\theta)\approx H(\hat\theta)^{-1}.
$$

With positive definite H, eigenvalue decomposition gives

$$
H=Q\Lambda Q^T,\qquad H^{-1}=Q\Lambda^{-1}Q^T.
$$

Thus inverse curvature in unit eigendirection j is 1/lambda_j; coordinate uncertainty uses the diagonal of the inverse, not the reciprocal of the Hessian diagonal.

The penalized objective is $F(\theta)=J(\theta)+\alpha\|\theta\|^2/2$, with gradient $g+\alpha\theta$ and Hessian $H+\alpha I$. The local Laplace covariance is $(H+\alpha I)^{-1}$. In contrast, linearized sampling covariance under correct specification is approximately $(H+\alpha I)^{-1}H(H+\alpha I)^{-1}$; the penalized estimator is also biased. The experiment evaluates the posterior-curvature intervals against fixed truth, rather than assuming nominal frequentist validity.

## 3. Experimental design and implementation

| Factor | Setting |
|---|---|
| Sample sizes n | 100, 300, 1000 |
| Dimensions d | 2, 10, 50 |
| Equicorrelation rho | 0, 0.5, 0.95 |
| Truth | beta=(0.7,-0.7,0,...), no intercept |
| Responses | Independent Bernoulli conditional on predictors |
| Methods | MLE (alpha=0), MAP (alpha=1) |
| Replicates | 300 per cell, 27 cells |
| Seed | 20261207 |
| Optimizer | Newton with Armijo backtracking |
| Maximum iterations | 60 |
| Final numerical checks | gradient infinity norm <=1e-6; minimum curvature eigenvalue >=1e-8; coefficient norm threshold 100 during updates |
| Confidence level | 95% marginal; chi-square joint ellipsoid |

The same dataset is supplied to both methods. The published run.py was reproduced without changing the factorial design. The numerical result file was missing from the repository before this revision; the restored CSV contains all 54 aggregate rows rounded to seven decimal places. Running run.py regenerates full-precision rows. Local execution used NumPy 2.3.5, SciPy 1.17.0 and PyTorch 2.10.0+cpu for verification.

The Gaussian design is generated as $x_{ij}=\sqrt{\rho}u_i+\sqrt{1-\rho}e_{ij}$. Its covariance is $(1-\rho)I+\rho\mathbf1\mathbf1^T$. Since the fixed true coefficients sum to zero, the logit signal variance is $0.98(1-\rho)$. Correlation therefore changes signal strength as well as predictor geometry; this design does not isolate a pure correlation effect.

## 4. Evaluation metrics

For successful dataset r define $c_r=d^{-1}\sum_j\mathbf1\{|\hat\theta_{rj}-\beta_j|\le z_{.975}SE_{rj}\}$. Let S be the successful fit count out of R=300 attempts. Then

$$
C_{\rm conditional}=\frac1S\sum_{r:\mathrm{success}}c_r,\qquad
C_{\rm failure-as-miss}=\frac SR C_{\rm conditional}.
$$

The latter is an operational reliability score, not a conventional confidence interval coverage definition for failed estimators. The reported Monte Carlo SE is the sample standard deviation of dataset-level c_r divided by sqrt(S), not a binomial approximation over dependent coefficient indicators. Other metrics: mean marginal width, first-coefficient coverage, joint ellipsoid coverage, mean coefficient MSE, mean minimum eigenvalue, and mean condition number. For MAP the curvature includes the prior precision. Joint coverage is conditional on success.

## 5. Results

[Full reproduced aggregate data](../results.csv)

| n | d | rho | Method | Success / 300 | Conditional coverage | Failures as misses | Width | Mean min eigenvalue | Mean condition |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 100 | 2 | 0 | MLE | 300 | 0.9517 | 0.9517 | 0.9933 | 13.292 | 1.5886 |
| 100 | 2 | 0 | MAP | 300 | 0.9550 | 0.9550 | 0.9383 | 15.059 | 1.4867 |
| 100 | 2 | 0.5 | MLE | 300 | 0.9683 | 0.9683 | 1.0724 | 8.7055 | 3.8806 |
| 100 | 2 | 0.5 | MAP | 300 | 0.9633 | 0.9633 | 0.9969 | 10.208 | 3.4369 |
| 100 | 2 | 0.95 | MLE | 300 | 0.9717 | 0.9717 | 2.6394 | 1.1512 | 41.001 |
| 100 | 2 | 0.95 | MAP | 300 | 0.9867 | 0.9867 | 1.9122 | 2.2080 | 21.846 |
| 100 | 10 | 0 | MLE | 300 | 0.9390 | 0.9390 | 1.0071 | 8.1144 | 3.7595 |
| 100 | 10 | 0 | MAP | 300 | 0.9540 | 0.9540 | 0.9461 | 9.8501 | 3.2383 |
| 100 | 10 | 0.5 | MLE | 300 | 0.9427 | 0.9427 | 1.2822 | 5.0030 | 22.278 |
| 100 | 10 | 0.5 | MAP | 300 | 0.9583 | 0.9583 | 1.1762 | 6.4173 | 17.953 |
| 100 | 10 | 0.95 | MLE | 300 | 0.9487 | 0.9487 | 3.7631 | 0.58593 | 362.18 |
| 100 | 10 | 0.95 | MAP | 300 | 0.9930 | 0.9930 | 2.5480 | 1.6596 | 136.02 |
| 100 | 50 | 0 | MLE | 37 | 0.9303 | 0.1147 | 5.6927 | 0.14663 | 14630 |
| 100 | 50 | 0 | MAP | 300 | 0.9333 | 0.9333 | 1.5953 | 1.6399 | 25.704 |
| 100 | 50 | 0.5 | MLE | 67 | 0.9161 | 0.2046 | 6.1078 | 0.091531 | 65488 |
| 100 | 50 | 0.5 | MAP | 300 | 0.9532 | 0.9532 | 1.7908 | 1.5293 | 246.20 |
| 100 | 50 | 0.95 | MLE | 141 | 0.8870 | 0.4169 | 11.8249 | 0.016544 | 1.1217e+5 |
| 100 | 50 | 0.95 | MAP | 300 | 0.9974 | 0.9974 | 2.8729 | 1.1085 | 925.84 |
| 300 | 2 | 0 | MLE | 300 | 0.9400 | 0.9400 | 0.5518 | 43.259 | 1.4620 |
| 300 | 2 | 0 | MAP | 300 | 0.9483 | 0.9483 | 0.5422 | 45.065 | 1.4331 |
| 300 | 2 | 0.5 | MLE | 300 | 0.9633 | 0.9633 | 0.6045 | 26.944 | 3.7481 |
| 300 | 2 | 0.5 | MAP | 300 | 0.9600 | 0.9600 | 0.5901 | 28.464 | 3.6021 |
| 300 | 2 | 0.95 | MLE | 300 | 0.9300 | 0.9300 | 1.4929 | 3.5562 | 40.486 |
| 300 | 2 | 0.95 | MAP | 300 | 0.9283 | 0.9283 | 1.3131 | 4.6142 | 31.487 |
| 300 | 10 | 0 | MLE | 300 | 0.9397 | 0.9397 | 0.5303 | 36.024 | 2.2115 |
| 300 | 10 | 0 | MAP | 300 | 0.9457 | 0.9457 | 0.5223 | 37.809 | 2.1467 |
| 300 | 10 | 0.5 | MLE | 300 | 0.9450 | 0.9450 | 0.6752 | 22.226 | 16.351 |
| 300 | 10 | 0.5 | MAP | 300 | 0.9500 | 0.9500 | 0.6607 | 23.608 | 15.541 |
| 300 | 10 | 0.95 | MLE | 300 | 0.9440 | 0.9440 | 2.0126 | 2.5725 | 264.93 |
| 300 | 10 | 0.95 | MAP | 300 | 0.9667 | 0.9667 | 1.7506 | 3.6361 | 190.57 |
| 300 | 50 | 0 | MLE | 300 | 0.9205 | 0.9205 | 0.6229 | 15.457 | 6.7417 |
| 300 | 50 | 0 | MAP | 300 | 0.9300 | 0.9300 | 0.6049 | 17.294 | 6.1386 |
| 300 | 50 | 0.5 | MLE | 300 | 0.9281 | 0.9281 | 0.8210 | 9.3892 | 152.80 |
| 300 | 50 | 0.5 | MAP | 300 | 0.9393 | 0.9393 | 0.7874 | 10.899 | 134.63 |
| 300 | 50 | 0.95 | MLE | 300 | 0.9289 | 0.9289 | 2.4489 | 1.0938 | 2674.3 |
| 300 | 50 | 0.95 | MAP | 300 | 0.9739 | 0.9739 | 1.9587 | 2.2414 | 1420.1 |
| 1000 | 2 | 0 | MLE | 300 | 0.9483 | 0.9483 | 0.3014 | 144.00 | 1.4404 |
| 1000 | 2 | 0 | MAP | 300 | 0.9517 | 0.9517 | 0.2999 | 145.84 | 1.4319 |
| 1000 | 2 | 0.5 | MLE | 300 | 0.9467 | 0.9467 | 0.3276 | 91.457 | 3.6713 |
| 1000 | 2 | 0.5 | MAP | 300 | 0.9500 | 0.9500 | 0.3253 | 92.990 | 3.6283 |
| 1000 | 2 | 0.95 | MLE | 300 | 0.9400 | 0.9400 | 0.8106 | 12.007 | 40.010 |
| 1000 | 2 | 0.95 | MAP | 300 | 0.9567 | 0.9567 | 0.7774 | 13.074 | 36.874 |
| 1000 | 10 | 0 | MLE | 300 | 0.9493 | 0.9493 | 0.2810 | 138.12 | 1.7407 |
| 1000 | 10 | 0 | MAP | 300 | 0.9497 | 0.9497 | 0.2799 | 139.94 | 1.7285 |
| 1000 | 10 | 0.5 | MLE | 300 | 0.9480 | 0.9480 | 0.3613 | 85.438 | 14.348 |
| 1000 | 10 | 0.5 | MAP | 300 | 0.9477 | 0.9477 | 0.3592 | 86.913 | 14.145 |
| 1000 | 10 | 0.95 | MLE | 300 | 0.9543 | 0.9543 | 1.0713 | 10.308 | 225.54 |
| 1000 | 10 | 0.95 | MAP | 300 | 0.9627 | 0.9627 | 1.0274 | 11.352 | 205.49 |
| 1000 | 50 | 0 | MLE | 300 | 0.9397 | 0.9397 | 0.2894 | 109.29 | 2.6760 |
| 1000 | 50 | 0 | MAP | 300 | 0.9407 | 0.9407 | 0.2881 | 111.06 | 2.6487 |
| 1000 | 50 | 0.5 | MLE | 300 | 0.9455 | 0.9455 | 0.3870 | 64.013 | 84.729 |
| 1000 | 50 | 0.5 | MAP | 300 | 0.9471 | 0.9471 | 0.3843 | 65.373 | 83.239 |
| 1000 | 50 | 0.95 | MLE | 300 | 0.9429 | 0.9429 | 1.1643 | 7.2445 | 1532.8 |
| 1000 | 50 | 0.95 | MAP | 300 | 0.9539 | 0.9539 | 1.1076 | 8.3294 | 1346.3 |

### 5.1 Curvature, sample size and predictor correlation

![Minimum eigenvalue](../figures/min_eigenvalue.svg)

![Condition number](../figures/condition.svg)

For d=2,rho=0, increasing n from 100 to 1000 raises MLE mean minimum eigenvalue from 13.2915 to 144.0034, approximately 10.83-fold. For n=100,d=2, increasing rho from 0 to .95 reduces mean minimum eigenvalue by approximately 91.3% while increasing mean condition number from 1.5886 to 41.0013. Because the report records averages, the reciprocal of the mean minimum eigenvalue is not the mean inverse eigenvalue.

![Interval widths](../figures/width.svg)

For n=100,d=2,rho=.95, mean MLE width is 2.6394 versus .9933 at rho=0, an approximately 2.66-fold increase. At rho=0 and n=1000 the width falls to .3014, near the expected inverse-square-root scaling. The full spectrum was not saved by the original run; minimum eigenvalue and condition number are spectral summaries, not a complete empirical eigenvalue density.

### 5.2 High-dimensional fitting reliability

![Success rate](../figures/success.svg)

MLE passes checks in 7,445/8,100 fits (91.91%), and MAP in 8,100/8,100. All 655 MLE numerical failures occur in n=100,d=50 cells. Within those cells MLE success counts at rho=0,.5,.95 are 37,67,141, compared with 300 for MAP. Numerical failure is not proof of complete or quasi-complete separation.

![Conditional coverage](../figures/marginal_coverage.svg)

![Failure-as-miss coverage](../figures/coverage_with_failures_as_misses.svg)

For n=100,d=50,rho=0, conditional MLE coverage is .9302703, yet failure-as-miss coverage is (37/300)*.9302703=.1147333. The MAP/Laplace interval has .9333333 coverage with no fit failures. Conditional mean widths (5.6927 MLE and 1.5953 MAP) and conditional MSE compare different subsets and cannot be read as paired effects. At rho=.95 MAP coverage reaches .9974: overcoverage is not evidence of nominal calibration.

### 5.3 Parameter heterogeneity and error

![First coefficient coverage](../figures/beta0_coverage.svg)

![Mean squared error](../figures/mse.svg)

At n=300,d=50,rho=0, MLE pooled marginal coverage is .92047 but the first nonzero coefficient coverage is .81667. At n=1000 the corresponding values are .93973 and .88333. Averaging across 48 zero coefficients can hide uncertainty failures for important nonzero coefficients. Joint ellipsoids overcover in selected cells: n=300,d=50,rho=0 gives 1.0 empirical conditional joint coverage for both methods. The full CSV records joint coverage and MCSE; the eight figures emphasize the distinct curvature, reliability and error metrics.

## 6. Numerical derivative validation

PyTorch float64 checks were actually executed using seed 7, 20 observations and four coefficients. Analytical gradient/Hessian were compared with automatic differentiation; automatic HVP and central-difference HVP were compared with matrix-vector multiplication.

| alpha | Max gradient error | Max Hessian error | Max autograd HVP error | Max central-difference HVP error |
|---:|---:|---:|---:|---:|
| 0 | 8.88e-16 | 8.88e-16 | 2.78e-16 | 1.66e-10 |
| 1 | 8.88e-16 | 8.88e-16 | 4.44e-16 | 6.08e-11 |

All assertions passed on the selected inputs. This is independent numerical verification of the derivative implementation, not a proof of coverage calibration or optimizer global convergence.

## 7. Discussion, limitations and future work

The controlled experiment supports the association between weak curvature and wider marginal uncertainty regions. Increasing sample size reduces absolute uncertainty for fixed low dimension, but coverage need not improve monotonically. MAP stabilizes this particular optimizer and design but changes the estimator and the uncertainty interpretation.

Limitations: a single simulation seed and 300 replicates per cell; only Gaussian predictors, no intercept and sparse fixed truth; signal-strength confounding with correlation; aggregate rather than replicate-level storage; conditional selection bias; mean condition numbers sensitive to extreme fits; no formal separation diagnosis; no bootstrap, sandwich comparison or actual neural-network experiment. The MAP Laplace interval is not a frequentist Wald interval. Neither full-spectrum empirical densities nor paired effect uncertainties can be recovered from these aggregate rows.

Proposed follow-up: matched-logit-variance design, dense and sparse truth, formal separation checks, several independent seeds, per-replicate full eigenvalue spectra, bootstrap/profile-likelihood baselines, and separate zero/nonzero coefficient coverage. For deep learning, begin with identifiable predictive functionals and positive-semidefinite generalized Gauss-Newton curvature before investigating HVP/Lanczos and predictive calibration. These are future experiments, not completed findings.

## 8. Reproducibility

Run the original simulation and the derivative verification from the experiment directory. The revised visualization utility generates PNG figures from the numerical CSV; eight SVG versions are also committed directly for browser viewing. The uploaded CSV is rounded to seven decimals, while run.py writes full-precision results. The figures represent the rerun data, not illustrative synthetic chart values.

## References

- McCullagh, P., and Nelder, J. A. (1989). Generalized Linear Models, second edition.
- van der Vaart, A. W. (1998). Asymptotic Statistics.
- Albert, A., and Anderson, J. A. (1984). On the existence of maximum likelihood estimates in logistic regression models. Biometrika 71, 1–10.
