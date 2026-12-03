# Posterior Uncertainty: Laplace Approximation, Hessian Geometry and Predictive Risk

A reproducible extension of the [MAP study](../map_estimation/README.md). The goal is to distinguish local Gaussian posterior geometry, numerical posterior accuracy, and predictive generalization. This is a controlled pilot, not a claim of novel research.

## Reproduce

```bash
python -m pip install -r requirements.txt
python statistics/posterior_uncertainty/study.py
python -m unittest discover -s statistics/posterior_uncertainty -v
python statistics/posterior_uncertainty/plot.py
```

No external data or GPU is required. The study regenerates the per-replicate CSV `raw.csv` and the published tables. [Mathematical derivations](derivations.md), [implementation](study.py), [tests](test_study.py), [summary](summary.csv), [coverage](calibration.csv).

## Research questions

1. How accurately does inverse MAP Hessian approximate posterior covariance when data are scarce or highly correlated?
2. Does posterior integration improve held-out NLL and Brier score relative to a MAP point predictor? Is improvement evidence of approximate posterior accuracy?
3. Do posterior variance estimates agree with curvature directions, and do nominal marginal 95% Laplace credible intervals achieve prior-predictive coverage?

## Protocol

Two-dimensional logistic teacher $w=(1.4,-1)$, no intercept, proper isotropic Gaussian prior with precision alpha. Generate correlated standard normal features with rho=0 or 0.98, training sample size 10, 40 or 200, and alpha=0.2, 2 or 10. Each of 18 conditions uses 24 seeds and an independent held-out set of 256 points per replicate. All three predictors receive identical data: sigmoid at MAP, Gaussian-integrated Laplace, and numerical posterior integration using adaptive tensor Gauss-Hermite quadrature. The reference is numerical, not analytically exact; orders 40 and 64 are compared. The covariance error uses Frobenius norm relative to reference covariance; predictive discrepancy is mean absolute probability difference against reference. NLL paired differences are Laplace minus MAP and SE is across replicate differences; no test-based tuning. Fixed-truth coverage averages marginal hits across both coordinates. A separate prior-predictive diagnostic draws truth from the very prior used in fitting, 300 replicates for each of four settings, and evaluates the first coordinate.

## Results

432 posterior comparisons and 1,200 prior-predictive fits completed. Four numerical tests passed under NumPy 2.3.5. The maximum relative covariance discrepancy between quadrature orders was 7.19e-6 across all comparisons. This is reassuring for the tested settings but is not a certified integration error bound.

### Posterior geometry

At weak prior precision alpha=0.2:

| rho | n | Relative covariance error | Mean-to-MAP distance | Laplace flat/steep directional variances | Reference variances |
|---:|---:|---:|---:|---|---|
| 0 | 10 | 0.14539 | 0.41234 | 1.346 / 0.663 | 1.521 / 0.788 |
| 0 | 200 | 0.02649 | 0.03774 | 0.066 / 0.031 | 0.068 / 0.031 |
| 0.98 | 10 | 0.02639 | 0.13825 | 4.268 / 0.333 | 4.333 / 0.416 |
| 0.98 | 200 | 0.01300 | 0.01958 | 0.895 / 0.012 | 0.907 / 0.012 |

The flat Hessian direction under high collinearity retains much greater posterior uncertainty than the steep direction even for larger n. The reference variances are projections onto the same MAP-Hessian eigenvectors, not the eigenvalues of reference covariance.

### Prediction and posterior fidelity

| rho | n | alpha | MAP NLL | Laplace NLL | Reference NLL |
|---:|---:|---:|---:|---:|---:|
| 0 | 10 | 0.2 | 0.572421 | 0.561831 | 0.564212 |
| 0.98 | 10 | 0.2 | 0.735488 | 0.712176 | 0.728379 |
| 0 | 200 | 0.2 | 0.503829 | 0.503614 | 0.503692 |
| 0.98 | 200 | 0.2 | 0.673727 | 0.673575 | 0.673704 |

For the small correlated setting, Laplace improves held-out NLL by 0.02331 ± 0.00793 (paired SE). Yet its mean absolute predictive discrepancy from reference is 0.01947 versus 0.01223 for MAP. The Laplace Gaussian centers on the mode and can miss posterior skewness; a favorable held-out score does not establish posterior fidelity. With n=10, rho=0 and alpha=2, Laplace increases NLL by 0.00906 ± 0.00102, showing posterior integration is not uniformly beneficial in this fixed-truth experiment.

### Prior-predictive coverage

| n | rho | alpha | Nominal coverage | Measured coverage ± MC SE |
|---:|---:|---:|---:|---:|
| 10 | 0 | 0.2 | 95% | 92.00% ± 1.57% |
| 10 | 0.98 | 0.2 | 95% | 94.33% ± 1.33% |
| 40 | 0.98 | 2 | 95% | 94.33% ± 1.33% |
| 200 | 0.98 | 2 | 95% | 95.00% ± 1.26% |

These are descriptive Monte Carlo estimates, not formal tests for calibration. Coverage can be imperfect for the Laplace approximation and depends on the model. Fixed-truth coverage is recorded separately; it is not equivalent to prior-predictive coverage.

![Posterior approximation and predictive results](comparison.svg)

## Limitations and next steps

The two-parameter, correctly specified synthetic model permits reliable numerical reference integration but cannot establish results for neural networks. The weak Gaussian prior need not match the fixed teacher. Strong prior precision changes both the posterior and the predictive estimand. Predictive metrics and numerical accuracy answer different questions. The finite replicate count and multiple settings mean these results are exploratory; no multiplicity-adjusted inference is claimed. Next, compare full/diagonal/low-rank Hessian covariance, add model misspecification and out-of-distribution covariates, use posterior sampling diagnostics in higher dimensions, and independently reproduce results before extending to Transformer uncertainty.
